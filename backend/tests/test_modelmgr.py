"""Tests for modelmgr/registry.py and modelmgr/manager.py (SPEC §4, §8) — no network."""

import hashlib
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from sottovoce.modelmgr import manager as manager_module
from sottovoce.modelmgr.manager import ModelDownloadError, ModelManager
from sottovoce.modelmgr.registry import MODELS, ModelSpec, is_spec_complete

# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def test_registry_names_are_unique() -> None:
    names = [spec.name for spec in MODELS]
    assert len(names) == len(set(names))
    assert set(names) == {"asr", "llm", "llm_fallback", "vad"}


def test_registry_total_bytes_within_5gb_cap() -> None:
    assert sum(spec.approx_bytes for spec in MODELS) <= 5_000_000_000


def test_registry_vad_is_direct_url_others_are_hf_repos() -> None:
    for spec in MODELS:
        if spec.name == "vad":
            assert spec.repo is None
            assert spec.revision is None
            assert spec.url is not None
            assert spec.sha256 is not None
            assert spec.approx_bytes == 2_327_524
        else:
            assert spec.repo is not None
            assert spec.revision is not None  # pinned commit SHA, never main
            assert spec.url is None
            assert spec.sha256 is None


def test_registry_vad_url_is_commit_pinned_not_master() -> None:
    spec = next(s for s in MODELS if s.name == "vad")
    assert spec.url is not None
    assert "/master/" not in spec.url  # a moving ref would brick fresh installs
    assert spec.sha256 is not None and len(spec.sha256) == 64  # hex SHA-256


def test_is_spec_complete_false_when_nothing_on_disk(tmp_path: Path) -> None:
    for spec in MODELS:
        assert is_spec_complete(tmp_path, spec) is False


def test_is_spec_complete_hf_model_true_only_after_complete_marker(tmp_path: Path) -> None:
    spec = next(s for s in MODELS if s.name == "asr")
    model_dir = tmp_path / spec.local_dirname
    model_dir.mkdir(parents=True)
    (model_dir / "model.safetensors").write_bytes(b"partial")
    assert is_spec_complete(tmp_path, spec) is False  # files present but no marker yet

    (model_dir / ".complete").write_text("", encoding="utf-8")
    assert is_spec_complete(tmp_path, spec) is True


def test_is_spec_complete_vad_true_only_at_exact_size(tmp_path: Path) -> None:
    spec = next(s for s in MODELS if s.name == "vad")
    vad_path = tmp_path / spec.local_dirname
    vad_path.write_bytes(b"x" * (spec.approx_bytes - 1))
    assert is_spec_complete(tmp_path, spec) is False

    vad_path.write_bytes(b"x" * spec.approx_bytes)
    assert is_spec_complete(tmp_path, spec) is True


# ---------------------------------------------------------------------------
# fakes for the network boundary
# ---------------------------------------------------------------------------


class _FakeResponse:
    """Mimics the subset of urlopen()'s return value manager.py uses."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def read(self, n: int = -1) -> bytes:
        if self._pos >= len(self._data):
            return b""
        end = len(self._data) if n < 0 else min(len(self._data), self._pos + n)
        chunk = self._data[self._pos : end]
        self._pos = end
        return chunk

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None


def _fake_snapshot_download_success(*, repo_id: str, local_dir: Path, **_: Any) -> str:
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "model.safetensors").write_bytes(b"fake-weights")
    return str(local_dir)


def _fake_snapshot_download_fails_for(failing_repo: str) -> Any:
    def _fake(*, repo_id: str, local_dir: Path, **_: Any) -> str:
        if repo_id == failing_repo:
            raise RuntimeError("simulated network failure")
        return _fake_snapshot_download_success(repo_id=repo_id, local_dir=local_dir)

    return _fake


def _vad_spec_bytes() -> int:
    return next(s.approx_bytes for s in MODELS if s.name == "vad")


def _fake_vad_bytes() -> bytes:
    return b"v" * _vad_spec_bytes()


def _patch_vad_sha256(monkeypatch: pytest.MonkeyPatch, content: bytes) -> None:
    """Point the registry's vad ``sha256`` at the fake content's digest.

    The download-time SHA-256 gate rejects any bytes that don't match the
    registry hash, so tests that serve fabricated vad bytes must pin the
    expected hash to those bytes.
    """
    digest = hashlib.sha256(content).hexdigest()
    patched = tuple(
        replace(spec, sha256=digest) if spec.name == "vad" else spec for spec in MODELS
    )
    monkeypatch.setattr(manager_module, "MODELS", patched)


# ---------------------------------------------------------------------------
# status() / marker semantics
# ---------------------------------------------------------------------------


def test_status_all_false_on_empty_dir(tmp_path: Path) -> None:
    mgr = ModelManager(tmp_path)
    assert mgr.status() == {"asr": False, "llm": False, "llm_fallback": False, "vad": False}
    assert not mgr.all_ready()


def test_status_delegates_to_is_spec_complete(tmp_path: Path) -> None:
    """Thin test: status()/_is_complete just call registry.is_spec_complete().

    The completeness semantics themselves (marker file vs. exact size) are
    covered by the is_spec_complete tests above, not duplicated here.
    """
    asr_spec = next(s for s in MODELS if s.name == "asr")
    (tmp_path / asr_spec.local_dirname).mkdir(parents=True)
    (tmp_path / asr_spec.local_dirname / ".complete").write_text("", encoding="utf-8")
    assert is_spec_complete(tmp_path, asr_spec) is True

    mgr = ModelManager(tmp_path)
    assert mgr.status()["asr"] is True
    assert mgr.status()["llm"] is False
    assert mgr.all_ready() is False


# ---------------------------------------------------------------------------
# ensure_all(): success path, progress, HF_HUB_OFFLINE, marker writing
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_hf_offline_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    yield
    manager_module.os.environ.pop("HF_HUB_OFFLINE", None)


def test_ensure_all_success_sets_markers_and_progress_without_offline_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_hf_offline_env: None
) -> None:
    monkeypatch.setattr(manager_module, "snapshot_download", _fake_snapshot_download_success)
    _patch_vad_sha256(monkeypatch, _fake_vad_bytes())

    def fake_urlopen(url: str, timeout: float = 30) -> _FakeResponse:
        return _FakeResponse(_fake_vad_bytes())

    monkeypatch.setattr(manager_module, "urlopen", fake_urlopen)

    calls: list[tuple[str, int, int]] = []

    def progress(name: str, done: int, total: int) -> None:
        calls.append((name, done, total))

    mgr = ModelManager(tmp_path)
    mgr.ensure_all(progress)

    assert mgr.all_ready()
    assert mgr.status() == {"asr": True, "llm": True, "llm_fallback": True, "vad": True}
    # This module must NOT set HF_HUB_OFFLINE (bound at hub-import time; the
    # one-time decision lives in cli.main). Setting it here would be a no-op.
    assert "HF_HUB_OFFLINE" not in manager_module.os.environ

    # progress is non-decreasing and reaches the model's total for every model
    by_model: dict[str, list[tuple[int, int]]] = {}
    for name, done, total in calls:
        by_model.setdefault(name, []).append((done, total))
    assert set(by_model) == {"asr", "llm", "llm_fallback", "vad"}
    for name, points in by_model.items():
        done_values = [d for d, _ in points]
        assert done_values == sorted(done_values), f"{name} progress went backwards: {done_values}"
        assert done_values[-1] == points[-1][1], f"{name} never reached its total"


def test_ensure_all_hf_progress_reflects_growing_bytes_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_hf_offline_env: None
) -> None:
    """The byte-poller must observe real on-disk growth, not a fabricated jump.

    Uses a tiny registry so the fake downloader can write real bytes (a
    multi-GB fake write would be impractical) and a fast poll interval so a
    handful of samples land inside the ~0.24 s fake download window.
    """
    tiny_spec = ModelSpec(
        name="asr",
        repo="org/tiny-repo",
        revision="0" * 40,
        url=None,
        sha256=None,
        local_dirname="tiny-model",
        approx_bytes=300,
        license="MIT",
    )
    monkeypatch.setattr(manager_module, "MODELS", (tiny_spec,))
    monkeypatch.setattr(manager_module, "_POLL_INTERVAL_SECONDS", 0.01)

    def fake_snapshot_download(*, repo_id: str, local_dir: Path, **_: Any) -> str:
        local_dir.mkdir(parents=True, exist_ok=True)
        target = local_dir / "weights.bin"
        with target.open("wb") as fh:
            for _ in range(3):
                fh.write(b"x" * 100)
                fh.flush()
                time.sleep(0.08)
        return str(local_dir)

    monkeypatch.setattr(manager_module, "snapshot_download", fake_snapshot_download)

    calls: list[tuple[str, int, int]] = []

    def progress(name: str, done: int, total: int) -> None:
        calls.append((name, done, total))

    mgr = ModelManager(tmp_path)
    mgr.ensure_all(progress)

    assert {name for name, _, _ in calls} == {"asr"}
    assert {total for _, _, total in calls} == {300}
    done_values = [done for _, done, _ in calls]
    assert done_values[-1] == 300  # the guaranteed final call always reaches the total

    deduped = [v for i, v in enumerate(done_values) if i == 0 or v != done_values[i - 1]]
    assert deduped == sorted(deduped), f"progress went backwards: {done_values}"
    assert any(0 < v < 300 for v in deduped), (
        f"expected at least one genuine intermediate byte-count sample, got {done_values}"
    )


def test_ensure_all_skips_already_complete_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_hf_offline_env: None
) -> None:
    # Pre-mark three of four as complete; only vad should be downloaded.
    for spec in MODELS:
        if spec.name == "vad":
            continue
        model_dir = tmp_path / spec.local_dirname
        model_dir.mkdir(parents=True)
        (model_dir / ".complete").write_text("", encoding="utf-8")

    def failing_snapshot_download(**_: Any) -> str:
        raise AssertionError("snapshot_download should not be called for already-complete models")

    monkeypatch.setattr(manager_module, "snapshot_download", failing_snapshot_download)
    _patch_vad_sha256(monkeypatch, _fake_vad_bytes())

    def fake_urlopen(url: str, timeout: float = 30) -> _FakeResponse:
        return _FakeResponse(_fake_vad_bytes())

    monkeypatch.setattr(manager_module, "urlopen", fake_urlopen)

    mgr = ModelManager(tmp_path)
    mgr.ensure_all(lambda *_: None)
    assert mgr.all_ready()


def test_ensure_all_hf_failure_raises_with_model_name_and_no_offline_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_hf_offline_env: None
) -> None:
    monkeypatch.setattr(
        manager_module,
        "snapshot_download",
        _fake_snapshot_download_fails_for("mlx-community/Qwen3-4B-Instruct-2507-4bit"),
    )

    def fake_urlopen(url: str, timeout: float = 30) -> _FakeResponse:
        return _FakeResponse(b"v" * _vad_spec_bytes())

    monkeypatch.setattr(manager_module, "urlopen", fake_urlopen)

    mgr = ModelManager(tmp_path)
    with pytest.raises(ModelDownloadError) as excinfo:
        mgr.ensure_all(lambda *_: None)

    assert excinfo.value.name == "llm"
    assert "HF_HUB_OFFLINE" not in manager_module.os.environ


def test_ensure_all_vad_size_mismatch_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_hf_offline_env: None
) -> None:
    monkeypatch.setattr(manager_module, "snapshot_download", _fake_snapshot_download_success)

    def fake_urlopen_wrong_size(url: str, timeout: float = 30) -> _FakeResponse:
        return _FakeResponse(b"v" * (_vad_spec_bytes() - 100))

    monkeypatch.setattr(manager_module, "urlopen", fake_urlopen_wrong_size)

    mgr = ModelManager(tmp_path)
    with pytest.raises(ModelDownloadError) as excinfo:
        mgr.ensure_all(lambda *_: None)

    assert excinfo.value.name == "vad"
    assert not (tmp_path / "silero_vad.onnx").exists()
    assert not (tmp_path / "silero_vad.onnx.tmp").exists()
    assert "HF_HUB_OFFLINE" not in manager_module.os.environ


def test_ensure_all_vad_sha256_mismatch_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_hf_offline_env: None
) -> None:
    # Correct byte count but wrong bytes: passes the cheap size pre-check, then
    # fails the SHA-256 integrity gate (the reason size alone is insufficient).
    monkeypatch.setattr(manager_module, "snapshot_download", _fake_snapshot_download_success)

    def fake_urlopen_right_size_wrong_bytes(url: str, timeout: float = 30) -> _FakeResponse:
        return _FakeResponse(b"v" * _vad_spec_bytes())

    monkeypatch.setattr(manager_module, "urlopen", fake_urlopen_right_size_wrong_bytes)

    mgr = ModelManager(tmp_path)
    with pytest.raises(ModelDownloadError) as excinfo:
        mgr.ensure_all(lambda *_: None)

    assert excinfo.value.name == "vad"
    assert "sha256" in str(excinfo.value)
    assert not (tmp_path / "silero_vad.onnx").exists()
    assert not (tmp_path / "silero_vad.onnx.tmp").exists()


def test_ensure_all_passes_pinned_revision_to_snapshot_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_hf_offline_env: None
) -> None:
    """Each HF repo must be fetched at its registry-pinned commit, never main."""
    captured: dict[str, str | None] = {}

    def fake_snapshot_download(
        *, repo_id: str, revision: str | None, local_dir: Path, **_: Any
    ) -> str:
        captured[repo_id] = revision
        return _fake_snapshot_download_success(repo_id=repo_id, local_dir=local_dir)

    monkeypatch.setattr(manager_module, "snapshot_download", fake_snapshot_download)
    _patch_vad_sha256(monkeypatch, _fake_vad_bytes())

    def fake_urlopen(url: str, timeout: float = 30) -> _FakeResponse:
        return _FakeResponse(_fake_vad_bytes())

    monkeypatch.setattr(manager_module, "urlopen", fake_urlopen)

    mgr = ModelManager(tmp_path)
    mgr.ensure_all(lambda *_: None)

    for spec in MODELS:
        if spec.repo is not None:
            assert captured[spec.repo] == spec.revision
            assert captured[spec.repo] is not None  # pinned, not main


# ---------------------------------------------------------------------------
# weights.safetensors alias (mlx-whisper 0.4.3 loader compatibility)
# ---------------------------------------------------------------------------


def test_normalize_asr_weights_creates_relative_symlink(tmp_path: Path) -> None:
    target_dir = tmp_path / "model-dir"
    target_dir.mkdir()
    (target_dir / "model.safetensors").write_bytes(b"weights")

    manager_module._normalize_asr_weights(target_dir)

    alias = target_dir / "weights.safetensors"
    assert alias.is_symlink()
    assert alias.readlink() == Path("model.safetensors")
    assert alias.resolve() == (target_dir / "model.safetensors").resolve()


def test_normalize_asr_weights_is_idempotent(tmp_path: Path) -> None:
    target_dir = tmp_path / "model-dir"
    target_dir.mkdir()
    (target_dir / "model.safetensors").write_bytes(b"weights")

    manager_module._normalize_asr_weights(target_dir)
    manager_module._normalize_asr_weights(target_dir)  # must not raise on a second pass

    alias = target_dir / "weights.safetensors"
    assert alias.is_symlink()
    assert alias.readlink() == Path("model.safetensors")


def test_normalize_asr_weights_leaves_existing_weights_file_untouched(tmp_path: Path) -> None:
    target_dir = tmp_path / "model-dir"
    target_dir.mkdir()
    (target_dir / "model.safetensors").write_bytes(b"weights")
    (target_dir / "weights.safetensors").write_bytes(b"already-correct-weights")

    manager_module._normalize_asr_weights(target_dir)

    weights_file = target_dir / "weights.safetensors"
    assert not weights_file.is_symlink()
    assert weights_file.read_bytes() == b"already-correct-weights"


def test_normalize_asr_weights_no_op_without_model_file(tmp_path: Path) -> None:
    target_dir = tmp_path / "model-dir"
    target_dir.mkdir()

    manager_module._normalize_asr_weights(target_dir)

    assert not (target_dir / "weights.safetensors").exists()


def test_manager_init_repairs_alias_for_preexisting_download(tmp_path: Path) -> None:
    asr_dir = tmp_path / "whisper-large-v3-turbo-8bit"
    asr_dir.mkdir(parents=True)
    (asr_dir / "model.safetensors").write_bytes(b"weights")

    ModelManager(tmp_path)  # construction alone must repair the alias

    alias = asr_dir / "weights.safetensors"
    assert alias.is_symlink()
    assert alias.readlink() == Path("model.safetensors")


def test_ensure_all_creates_weights_alias_for_every_hf_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_hf_offline_env: None
) -> None:
    def fake_snapshot_download(*, repo_id: str, local_dir: Path, **_: Any) -> str:
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "model.safetensors").write_bytes(b"fake-weights")
        return str(local_dir)

    monkeypatch.setattr(manager_module, "snapshot_download", fake_snapshot_download)
    _patch_vad_sha256(monkeypatch, _fake_vad_bytes())

    def fake_urlopen(url: str, timeout: float = 30) -> _FakeResponse:
        return _FakeResponse(_fake_vad_bytes())

    monkeypatch.setattr(manager_module, "urlopen", fake_urlopen)

    mgr = ModelManager(tmp_path)
    mgr.ensure_all(lambda *_: None)

    for spec in MODELS:
        if spec.repo is None:
            continue
        alias = tmp_path / spec.local_dirname / "weights.safetensors"
        assert alias.is_symlink(), f"{spec.name} missing weights.safetensors alias"
        assert alias.readlink() == Path("model.safetensors")


# ---------------------------------------------------------------------------
# local_path()
# ---------------------------------------------------------------------------


def test_local_path_returns_models_dir_join_local_dirname(tmp_path: Path) -> None:
    mgr = ModelManager(tmp_path)
    assert mgr.local_path("asr") == tmp_path / "whisper-large-v3-turbo-8bit"
    assert mgr.local_path("vad") == tmp_path / "silero_vad.onnx"


def test_local_path_unknown_name_raises_key_error(tmp_path: Path) -> None:
    mgr = ModelManager(tmp_path)
    with pytest.raises(KeyError):
        mgr.local_path("not_a_model")
