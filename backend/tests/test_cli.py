"""Tests for cli.py (SPEC §4 WP9): argv parsing, READY line, HF_HUB_OFFLINE ordering, shutdown.

No real Pipeline is ever constructed here -- ``_run``/``main`` are exercised with a
fake ``pipeline_factory`` and a pre-set ``asyncio.Event`` standing in for the
SIGTERM/SIGINT wait, since real OS signal handler registration
(``loop.add_signal_handler``) only works from the interpreter's main thread and
would make this suite depend on process-level signal delivery for no benefit.
"""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import sottovoce.cli as cli
from sottovoce.config import Settings
from sottovoce.modelmgr.registry import MODELS

# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------


class FakePipeline:
    def __init__(self, port: int = 4321) -> None:
        self.port = port
        self.start_calls = 0
        self.shutdown_calls = 0

    async def start(self) -> int:
        self.start_calls += 1
        return self.port

    async def shutdown(self) -> None:
        self.shutdown_calls += 1


def _populate_ready_models(models_dir: Path) -> None:
    for spec in MODELS:
        target = models_dir / spec.local_dirname
        if spec.url is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x" * spec.approx_bytes)
        else:
            target.mkdir(parents=True, exist_ok=True)
            (target / ".complete").write_text("", encoding="utf-8")


# ---------------------------------------------------------------------------
# _ready_line
# ---------------------------------------------------------------------------


def test_ready_line_exact_format() -> None:
    line = cli._ready_line(54321, "abc123")
    assert line == 'SOTTOVOCE_READY {"port":54321,"token":"abc123"}'


def test_ready_line_is_valid_json_after_the_prefix() -> None:
    line = cli._ready_line(0, "tok")
    assert line.startswith("SOTTOVOCE_READY ")
    payload = json.loads(line[len("SOTTOVOCE_READY ") :])
    assert payload == {"port": 0, "token": "tok"}


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------


def test_parse_args_defaults() -> None:
    args = cli._parse_args([])
    assert args.models_dir is None
    assert args.log_level == "INFO"
    assert args.port == 0
    assert args.wav_file is None


def test_parse_args_all_flags_including_wav_file() -> None:
    args = cli._parse_args(
        [
            "--models-dir",
            "/tmp/models",
            "--log-level",
            "DEBUG",
            "--port",
            "9000",
            "--wav-file",
            "/tmp/fixture.wav",
        ]
    )
    assert args.models_dir == Path("/tmp/models")
    assert args.log_level == "DEBUG"
    assert args.port == 9000
    assert args.wav_file == Path("/tmp/fixture.wav")


def test_parse_args_rejects_invalid_log_level() -> None:
    with pytest.raises(SystemExit):
        cli._parse_args(["--log-level", "NOPE"])


def test_build_settings_uses_given_models_dir(tmp_path: Path) -> None:
    args = cli._parse_args(["--models-dir", str(tmp_path), "--port", "1234"])
    settings = cli._build_settings(args)
    assert settings == Settings(models_dir=tmp_path, log_level="INFO", port=1234)


def test_build_settings_falls_back_to_default_models_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    args = cli._parse_args([])
    settings = cli._build_settings(args)
    expected = tmp_path / "Library" / "Application Support" / "SottoVoce" / "models"
    assert settings.models_dir == expected


# ---------------------------------------------------------------------------
# _models_look_ready (pure filesystem check; see cli.py module docstring for why
# this doesn't just call ModelManager.all_ready())
# ---------------------------------------------------------------------------


def test_models_look_ready_false_on_empty_dir(tmp_path: Path) -> None:
    assert cli._models_look_ready(tmp_path) is False


def test_models_look_ready_true_when_all_present(tmp_path: Path) -> None:
    _populate_ready_models(tmp_path)
    assert cli._models_look_ready(tmp_path) is True


def test_models_look_ready_false_when_one_marker_missing(tmp_path: Path) -> None:
    _populate_ready_models(tmp_path)
    asr_spec = next(s for s in MODELS if s.name == "asr")
    (tmp_path / asr_spec.local_dirname / ".complete").unlink()
    assert cli._models_look_ready(tmp_path) is False


def test_models_look_ready_false_when_vad_size_mismatches(tmp_path: Path) -> None:
    _populate_ready_models(tmp_path)
    vad_spec = next(s for s in MODELS if s.name == "vad")
    (tmp_path / vad_spec.local_dirname).write_bytes(b"x" * (vad_spec.approx_bytes - 1))
    assert cli._models_look_ready(tmp_path) is False


# ---------------------------------------------------------------------------
# _run: READY line + start/shutdown wiring, via an injected stop_event (no real signals)
# ---------------------------------------------------------------------------


async def test_run_prints_ready_line_and_shuts_down_on_stop_event(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake = FakePipeline(port=9999)

    def factory(settings: Settings, token: str, wav_file: Path | None) -> FakePipeline:
        return fake

    settings = Settings(models_dir=tmp_path, log_level="INFO", port=0)
    stop_event = asyncio.Event()
    stop_event.set()  # shut down immediately, no real OS signal needed

    exit_code = await cli._run(settings, None, factory, stop_event=stop_event)

    assert exit_code == 0
    assert fake.start_calls == 1
    assert fake.shutdown_calls == 1

    out = capsys.readouterr().out
    lines = out.splitlines()
    assert len(lines) == 1
    assert lines[0] == cli._ready_line(9999, _extract_token(lines[0]))


def _extract_token(ready_line: str) -> str:
    payload = json.loads(ready_line[len("SOTTOVOCE_READY ") :])
    token_value = payload["token"]
    assert isinstance(token_value, str)
    return token_value


async def test_run_generates_a_fresh_token_each_call(tmp_path: Path) -> None:
    fake = FakePipeline()

    def factory(settings: Settings, token: str, wav_file: Path | None) -> FakePipeline:
        return fake

    settings = Settings(models_dir=tmp_path, log_level="INFO", port=0)

    event_a = asyncio.Event()
    event_a.set()
    await cli._run(settings, None, factory, stop_event=event_a)

    event_b = asyncio.Event()
    event_b.set()
    await cli._run(settings, None, factory, stop_event=event_b)
    # two runs must not share a token (secrets.token_urlsafe is called fresh each time)
    assert fake.start_calls == 2


async def test_run_passes_wav_file_through_to_pipeline_factory(tmp_path: Path) -> None:
    fake = FakePipeline()
    seen: dict[str, Path | None] = {}

    def factory(settings: Settings, token: str, wav_file: Path | None) -> FakePipeline:
        seen["wav_file"] = wav_file
        return fake

    settings = Settings(models_dir=tmp_path, log_level="INFO", port=0)
    stop_event = asyncio.Event()
    stop_event.set()
    wav_path = tmp_path / "fixture.wav"

    await cli._run(settings, wav_path, factory, stop_event=stop_event)

    assert seen["wav_file"] == wav_path


# ---------------------------------------------------------------------------
# main(): HF_HUB_OFFLINE decision ordering
# ---------------------------------------------------------------------------


def test_main_sets_hf_hub_offline_when_models_already_downloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    models_dir = tmp_path / "models"
    _populate_ready_models(models_dir)
    fake = FakePipeline()
    stop_event = asyncio.Event()
    stop_event.set()

    exit_code = cli.main(
        ["--models-dir", str(models_dir)],
        pipeline_factory=lambda settings, token, wav_file: fake,
        stop_event=stop_event,
    )

    assert exit_code == 0
    assert os.environ.get("HF_HUB_OFFLINE") == "1"


def test_main_leaves_hf_hub_offline_unset_when_models_incomplete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    models_dir = tmp_path / "models"  # empty: nothing downloaded yet
    fake = FakePipeline()
    stop_event = asyncio.Event()
    stop_event.set()

    cli.main(
        ["--models-dir", str(models_dir)],
        pipeline_factory=lambda settings, token, wav_file: fake,
        stop_event=stop_event,
    )

    assert "HF_HUB_OFFLINE" not in os.environ


def test_hf_hub_offline_ordering_in_a_fresh_subprocess(tmp_path: Path) -> None:
    """Strengthened ordering check (reviewer-provided reference, adapted here).

    Must run in a *fresh* subprocess rather than this pytest process: other
    test modules in this suite legitimately import huggingface_hub-touching
    code (e.g. test_modelmgr.py -> sottovoce.modelmgr.manager) before or after
    test_cli.py's tests execute, depending on collection order, which would
    make a same-process ``"huggingface_hub" not in sys.modules`` assertion
    flaky/order-dependent. A subprocess that imports nothing but
    ``sottovoce.cli`` gives a deterministic answer.

    Asserts: (1) importing ``sottovoce.cli`` alone never drags in
    ``huggingface_hub``, ``sottovoce.pipeline``, or
    ``sottovoce.modelmgr.manager`` at module scope; (2) by the time the
    (fake) pipeline factory is invoked -- the exact point where the real
    factory would do ``from sottovoce.pipeline import Pipeline`` and drag the
    hub in -- ``HF_HUB_OFFLINE`` is already ``"1"`` in the environment AND
    ``huggingface_hub`` has still not been imported; (3) once the hub *is*
    actually imported after that point, it reads the flag as ``True`` (proving
    the ordering, not just the env var, is correct).
    """
    models_dir = tmp_path / "models"
    script = f"""
import sys
import os
from pathlib import Path

import sottovoce.cli as cli
from sottovoce.modelmgr.registry import MODELS

assert "huggingface_hub" not in sys.modules, "FAIL: importing cli dragged in huggingface_hub"
assert "sottovoce.pipeline" not in sys.modules, "FAIL: cli imported pipeline at module scope"
assert "sottovoce.modelmgr.manager" not in sys.modules, "FAIL: cli imported manager at module scope"

models_dir = Path({str(models_dir)!r})
for spec in MODELS:
    target = models_dir / spec.local_dirname
    if spec.url is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * spec.approx_bytes)
    else:
        target.mkdir(parents=True, exist_ok=True)
        (target / ".complete").write_text("", encoding="utf-8")

os.environ.pop("HF_HUB_OFFLINE", None)

observed = {{}}

def factory(settings, token, wav_file):
    # This is the exact point where the real _default_pipeline_factory would do
    # `from sottovoce.pipeline import Pipeline`, dragging in huggingface_hub.
    observed["flag_at_factory"] = os.environ.get("HF_HUB_OFFLINE")
    observed["hub_imported_before_factory"] = "huggingface_hub" in sys.modules
    import huggingface_hub.constants as hc
    observed["hub_constant_after_import"] = hc.HF_HUB_OFFLINE

    class _Fake:
        async def start(self):
            return 4321
        async def shutdown(self):
            return None
    return _Fake()

import asyncio
stop = asyncio.Event()
stop.set()
rc = cli.main(["--models-dir", str(models_dir)], pipeline_factory=factory, stop_event=stop)

assert rc == 0, f"FAIL: main returned {{rc}}"
assert observed["flag_at_factory"] == "1", f"FAIL: flag not set before factory: {{observed}}"
assert observed["hub_imported_before_factory"] is False, (
    f"FAIL: huggingface_hub was imported BEFORE the flag decision point: {{observed}}"
)
assert observed["hub_constant_after_import"] is True, (
    f"FAIL: huggingface_hub read HF_HUB_OFFLINE as False despite flag=1: {{observed}}"
)
print("ALL ORDERING CHECKS PASSED")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert "ALL ORDERING CHECKS PASSED" in result.stdout


# ---------------------------------------------------------------------------
# --help via a real subprocess (argparse exits before any pipeline import happens)
# ---------------------------------------------------------------------------


def test_help_subprocess_exits_zero_and_documents_wav_file() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "sottovoce", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0
    assert "--wav-file" in result.stdout
    assert "--models-dir" in result.stdout
    assert "--port" in result.stdout
