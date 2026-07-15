"""Tests for pipeline.py (SPEC §4 WP9, ADR-7, ADR-13): end-to-end in-process pipeline.

Every heavy dependency (WS server, capture, ASR/LLM engines, VAD, model manager)
is a fake injected via Pipeline's constructor factories -- no Metal, no models, no
network, no real ffmpeg (SPEC §7, §8 WP9 acceptance).

Two testing styles are used depending on what's being verified:
  * White-box direct calls (``pipeline._run_raw``/``_run_refine``/``_enqueue_*``) for
    ADR-7 queue semantics and force-cut dedup continuity, where exact call
    ordering matters and real segmenter/VAD timing would be incidental noise.
  * Full command-driven flow (``await pipeline._on_command(...)``) through the real
    frame-pump + inference threads for the end-to-end wiring itself.
"""

import asyncio
import json
import queue
import threading
import time
import wave
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import sottovoce.pipeline as pipeline_module
from sottovoce.asr.engine import ASRResult
from sottovoce.config import (
    CONTEXT_SEGMENTS_DEGRADED,
    FRAME_SAMPLES,
    REFINE_MAX_WAIT_SECONDS,
    SAMPLE_RATE,
    Settings,
)
from sottovoce.events import AudioDevice, SpeechSegment
from sottovoce.glossary import Glossary
from sottovoce.llm.contract import TranslationPair
from sottovoce.modelmgr.manager import ProgressCb
from sottovoce.pipeline import (
    ASREngineProtocol,
    CaptureProtocol,
    LLMEngineProtocol,
    ModelManagerProtocol,
    Pipeline,
    ServerProtocol,
    VADProtocol,
    _Job,
    _JobKind,
)
from sottovoce.server.protocol import (
    DownloadModelsCmd,
    ListDevicesCmd,
    ReloadGlossaryCmd,
    StartCmd,
    StopCmd,
)

pytestmark = pytest.mark.asyncio

# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------


class FakeServer:
    def __init__(self, port: int = 54_321) -> None:
        self._port = port
        self.broadcasts: list[str] = []
        self.snapshots: list[tuple[str, bool, bool]] = []
        self.started = False
        self.stopped = False

    async def start(self) -> int:
        self.started = True
        return self._port

    async def stop(self) -> None:
        self.stopped = True

    async def broadcast_json(self, payload: str) -> None:
        self.broadcasts.append(payload)

    def set_snapshot(self, state: str, models_ready: bool, system_audio: bool) -> None:
        self.snapshots.append((state, models_ready, system_audio))

    def events(self) -> list[dict[str, Any]]:
        return [json.loads(p) for p in self.broadcasts]

    def events_of_type(self, type_name: str) -> list[dict[str, Any]]:
        return [e for e in self.events() if e.get("type") == type_name]


class FakeModelManager:
    def __init__(self, *, ready: bool = True) -> None:
        self._ready = ready
        self.ensure_all_calls = 0
        self.progress_script: list[tuple[str, int, int]] = []
        self.raise_on_ensure_all: Exception | None = None

    def status(self) -> dict[str, bool]:
        return {
            "asr": self._ready,
            "llm": self._ready,
            "llm_fallback": self._ready,
            "vad": self._ready,
        }

    def all_ready(self) -> bool:
        return self._ready

    def ensure_all(self, progress: ProgressCb) -> None:
        self.ensure_all_calls += 1
        if self.raise_on_ensure_all is not None:
            raise self.raise_on_ensure_all
        for name, done, total in self.progress_script:
            progress(name, done, total)
        self._ready = True

    def local_path(self, name: str) -> Path:
        return Path(f"/fake/models/{name}")


class FakeVAD:
    def __init__(self) -> None:
        self._probs: list[float] = []
        self.reset_calls = 0

    def script(self, probs: list[float]) -> None:
        self._probs = list(probs)

    def __call__(self, frame: NDArray[np.float32]) -> float:
        if self._probs:
            return self._probs.pop(0)
        return 0.0

    def reset(self) -> None:
        self.reset_calls += 1


class _FakeClock:
    """A monotonic-like clock the test fully controls (no real sleeps needed).

    Injected as Pipeline's ``clock_fn`` for the ADR-7 aging tests: fake engine
    calls ``advance()`` it by a fixed "virtual" duration per job instead of
    actually sleeping, so a scenario like "jobs take 0.4s, RAW arrives every
    0.5s continuously" is exercised deterministically and fast.
    """

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeASREngine:
    def __init__(self) -> None:
        self.calls: list[tuple[NDArray[np.float32], str | None]] = []
        self.warmup_calls = 0
        self.default = ASRResult(text="default-it", avg_logprob=-0.1, no_speech_prob=0.05)
        self._script: list[ASRResult] = []
        self._by_marker: dict[float, ASRResult] = {}
        self.gate: threading.Event | None = None
        self.started_event: threading.Event | None = None
        self.on_call: Callable[[], None] | None = None

    def script(self, *results: ASRResult) -> None:
        self._script.extend(results)

    def set_result_for_marker(self, marker: float, result: ASRResult) -> None:
        self._by_marker[marker] = result

    def warmup(self) -> None:
        self.warmup_calls += 1

    def transcribe(
        self, audio: NDArray[np.float32], *, prev_text: str | None = None
    ) -> ASRResult:
        self.calls.append((audio, prev_text))
        if self.started_event is not None:
            self.started_event.set()
        if self.gate is not None:
            self.gate.wait(timeout=5.0)
        if self.on_call is not None:
            self.on_call()
        if self._script:
            return self._script.pop(0)
        marker = float(audio[0]) if audio.size else 0.0
        return self._by_marker.get(marker, self.default)

    def is_reliable(self, r: ASRResult) -> bool:
        return bool(r.text) and r.text != "UNRELIABLE"


class FakeLLMEngine:
    def __init__(self) -> None:
        self.warmup_calls = 0
        self.translate_fast_calls: list[str] = []
        self.refine_calls: list[str] = []
        self.push_context_calls: list[TranslationPair] = []
        self.set_context_limit_calls: list[int] = []
        self.switch_to_fallback_calls = 0
        self.switch_to_fallback_thread_name: str | None = None
        self._fast_by_it: dict[str, str] = {}
        self._refine_by_it: dict[str, TranslationPair] = {}
        self._active = "primary"
        self.clock: Callable[[], float] | None = None
        self.refine_call_clock_times: list[float] = []
        # ADR-7 preemption controls: refine_steps yields ``refine_token_count``
        # times (default 1 = too short to hit a preemption check, so tests that
        # don't exercise preemption behave exactly as the old blocking refine).
        # A gate/started-event pair lets a test suspend a refine mid-stream and
        # deterministically queue a job behind it. ``refine_abandoned`` counts
        # generator closes (SHUTDOWN/CONTROL preemption).
        self.refine_token_count = 1
        self.refine_gate: threading.Event | None = None
        self.refine_started_event: threading.Event | None = None
        self.refine_abandoned = 0
        self.raise_on_switch: Exception | None = None

    def set_fast(self, it_text: str, en_text: str) -> None:
        self._fast_by_it[it_text] = en_text

    def set_refine(self, it_text: str, pair: TranslationPair) -> None:
        self._refine_by_it[it_text] = pair

    def warmup(self) -> None:
        self.warmup_calls += 1

    def translate_fast(self, it_text: str, glossary: Glossary) -> str:
        self.translate_fast_calls.append(it_text)
        return self._fast_by_it.get(it_text, f"EN:{it_text}")

    def refine_steps(
        self, it_text: str, glossary: Glossary
    ) -> Generator[None, None, TranslationPair]:
        self.refine_calls.append(it_text)
        if self.clock is not None:
            self.refine_call_clock_times.append(self.clock())
        if self.refine_started_event is not None:
            self.refine_started_event.set()
        if self.refine_gate is not None:
            self.refine_gate.wait(timeout=5.0)
        try:
            for _ in range(self.refine_token_count):
                yield
        except GeneratorExit:
            self.refine_abandoned += 1
            raise
        return self._refine_by_it.get(it_text, TranslationPair(it=it_text, en=f"EN:{it_text}"))

    def refine(self, it_text: str, glossary: Glossary) -> TranslationPair:
        gen = self.refine_steps(it_text, glossary)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            pair: TranslationPair = stop.value
            return pair

    def push_context(self, pair: TranslationPair) -> None:
        self.push_context_calls.append(pair)

    def set_context_limit(self, n: int) -> None:
        self.set_context_limit_calls.append(n)

    def switch_to_fallback(self) -> None:
        self.switch_to_fallback_calls += 1
        self.switch_to_fallback_thread_name = threading.current_thread().name
        if self.raise_on_switch is not None:
            raise self.raise_on_switch
        self._active = "fallback"

    @property
    def active_model(self) -> str:
        return self._active


class FakeCapture:
    def __init__(self, *, start_error: str | None = None) -> None:
        self._queue: queue.Queue[NDArray[np.float32] | None] = queue.Queue()
        self.error = start_error
        self.start_calls = 0
        self._running = False

    def push(self, frame: NDArray[np.float32]) -> None:
        self._queue.put(frame)

    def end(self) -> None:
        self._queue.put(None)

    def start(self) -> None:
        self.start_calls += 1
        if self.error is None:
            self._running = True

    def frames(self) -> Iterator[NDArray[np.float32]]:
        while True:
            frame = self._queue.get()
            if frame is None:
                return
            yield frame

    def stop(self) -> None:
        self._running = False
        self._queue.put(None)

    @property
    def running(self) -> bool:
        return self._running


@dataclass
class Harness:
    pipeline: Pipeline
    server: FakeServer
    manager: FakeModelManager
    asr: FakeASREngine
    llm: FakeLLMEngine
    vad: FakeVAD
    captures: list[FakeCapture] = field(default_factory=list)
    system_capture_helpers: list[str] = field(default_factory=list)


def make_harness(
    tmp_path: Path,
    *,
    manager_ready: bool = True,
    find_ffmpeg_fn: Callable[[], str | None] | None = None,
    find_audiotap_fn: Callable[[], str | None] | None = None,
    system_audio_supported_fn: Callable[[], bool] | None = None,
    system_capture_factory: Callable[[str], CaptureProtocol] | None = None,
    list_audio_devices_fn: Callable[[str], list[AudioDevice]] | None = None,
    rss_mb_fn: Callable[[], int] | None = None,
    wav_file: Path | None = None,
    wav_file_paced: bool = True,
    capture_start_error: str | None = None,
    clock_fn: Callable[[], float] | None = None,
) -> Harness:
    server = FakeServer()
    manager = FakeModelManager(ready=manager_ready)
    asr = FakeASREngine()
    llm = FakeLLMEngine()
    vad = FakeVAD()
    captures: list[FakeCapture] = []
    system_capture_helpers: list[str] = []

    def server_factory(
        token: str, on_command: Callable[..., Any], port: int
    ) -> ServerProtocol:
        return server

    def manager_factory(models_dir: Path) -> ModelManagerProtocol:
        return manager

    def asr_factory(path: str) -> ASREngineProtocol:
        return asr

    def llm_factory(primary: str, fallback: str) -> LLMEngineProtocol:
        return llm

    def vad_factory(path: Path) -> VADProtocol:
        return vad

    def capture_factory(ffmpeg: str, device_index: int) -> CaptureProtocol:
        capture = FakeCapture(start_error=capture_start_error)
        captures.append(capture)
        return capture

    def default_system_capture_factory(helper: str) -> CaptureProtocol:
        capture = FakeCapture(start_error=capture_start_error)
        captures.append(capture)
        system_capture_helpers.append(helper)
        return capture

    glossary_file = tmp_path / "glossary.json"
    glossary_file.write_text('{"entries": []}', encoding="utf-8")

    def glossary_factory() -> Glossary:
        return Glossary(glossary_file)

    settings = Settings(models_dir=tmp_path / "models", log_level="INFO", port=0)
    pipeline = Pipeline(
        settings,
        "test-token",
        wav_file=wav_file,
        wav_file_paced=wav_file_paced,
        server_factory=server_factory,
        capture_factory=capture_factory,
        system_capture_factory=system_capture_factory or default_system_capture_factory,
        asr_factory=asr_factory,
        llm_factory=llm_factory,
        vad_factory=vad_factory,
        manager_factory=manager_factory,
        glossary_factory=glossary_factory,
        find_ffmpeg_fn=find_ffmpeg_fn or (lambda: "/usr/bin/fake-ffmpeg"),
        find_audiotap_fn=find_audiotap_fn or (lambda: None),
        system_audio_supported_fn=system_audio_supported_fn or (lambda: False),
        list_audio_devices_fn=list_audio_devices_fn or (lambda ffmpeg: []),
        rss_mb_fn=rss_mb_fn or (lambda: 0),
        clock_fn=clock_fn or time.monotonic,
    )
    return Harness(
        pipeline=pipeline,
        server=server,
        manager=manager,
        asr=asr,
        llm=llm,
        vad=vad,
        captures=captures,
        system_capture_helpers=system_capture_helpers,
    )


async def _wait_until(
    predicate: Callable[[], bool], *, timeout: float = 3.0, interval: float = 0.01
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    if not predicate():
        raise AssertionError(f"condition not met within {timeout}s")


def _segment(
    seq: int, marker: float, t_start: float, t_end: float, *, final: bool, energy: float = 0.2
) -> SpeechSegment:
    audio = np.full(FRAME_SAMPLES, marker, dtype=np.float32)
    return SpeechSegment(
        seq=seq, audio=audio, t_start=t_start, t_end=t_end, energy=energy, final=final
    )


async def _ensure_engines(harness: Harness) -> None:
    """White-box engine warm-up for tests that don't care about the lazy-warm
    command flow itself (see test_first_start_lazily_warms_engines... below for
    that). Calls Pipeline._ensure_engines_ready() directly rather than routing
    through a StartCmd/DownloadModelsCmd, since many callers deliberately don't
    want a real capture session (queue/dedup white-box tests)."""
    await harness.pipeline._ensure_engines_ready()
    assert harness.asr.warmup_calls >= 1
    assert harness.llm.warmup_calls >= 1


# ---------------------------------------------------------------------------
# models_ready = disk readiness + lazy engine warmup (Directive ruling)
# ---------------------------------------------------------------------------


async def test_hello_snapshot_reflects_disk_state_true_without_any_warmup(
    tmp_path: Path,
) -> None:
    harness = make_harness(tmp_path, manager_ready=True)
    await harness.pipeline.start()

    # models_ready is disk-derived (manager.all_ready()): true immediately, even
    # though no engine has ever been constructed.
    assert harness.server.snapshots[-1] == ("idle", True, False)
    assert harness.asr.warmup_calls == 0
    assert harness.llm.warmup_calls == 0


async def test_hello_snapshot_reflects_disk_state_false_when_not_downloaded(
    tmp_path: Path,
) -> None:
    harness = make_harness(tmp_path, manager_ready=False)
    await harness.pipeline.start()

    assert harness.server.snapshots[-1] == ("idle", False, False)


async def test_start_with_models_not_on_disk_emits_error_and_never_constructs_engines(
    tmp_path: Path,
) -> None:
    harness = make_harness(tmp_path, manager_ready=False)
    pipeline = harness.pipeline
    await pipeline.start()

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("error") != [])

    error = harness.server.events_of_type("error")[0]
    assert error["code"] == "internal"
    assert error["message"] == "models not ready"
    assert harness.captures == []
    assert harness.asr.warmup_calls == 0
    assert harness.llm.warmup_calls == 0


async def test_first_start_lazily_warms_engines_loading_models_then_running(
    tmp_path: Path,
) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    assert harness.asr.warmup_calls == 0
    assert harness.llm.warmup_calls == 0

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    states = [s["state"] for s in harness.server.events_of_type("status")]
    assert states == ["loading_models", "running"]
    assert harness.asr.warmup_calls == 1
    assert harness.llm.warmup_calls == 1

    await pipeline._on_command(StopCmd())
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "stopped")

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(
        lambda: [s["state"] for s in harness.server.events_of_type("status")][-1] == "running"
    )

    # idempotent: the second session's start does not re-warm and does not
    # re-emit loading_models
    assert harness.asr.warmup_calls == 1
    assert harness.llm.warmup_calls == 1
    states_after_restart = [s["state"] for s in harness.server.events_of_type("status")]
    assert states_after_restart == ["loading_models", "running", "stopped", "running"]


async def test_wav_file_auto_start_still_lazily_warms_engines(tmp_path: Path) -> None:
    wav_path = tmp_path / "fixture.wav"
    _write_tiny_wav(wav_path, seconds=1.0)

    harness = make_harness(tmp_path, wav_file=wav_path, wav_file_paced=False)
    await harness.pipeline.start()

    await _wait_until(
        lambda: any(s["state"] == "stopped" for s in harness.server.events_of_type("status")),
        timeout=4.0,
    )
    states = [s["state"] for s in harness.server.events_of_type("status")]
    assert states == ["loading_models", "running", "stopped"]
    assert harness.asr.warmup_calls == 1
    assert harness.llm.warmup_calls == 1


async def test_concurrent_start_commands_construct_engines_once_and_one_capture(
    tmp_path: Path,
) -> None:
    """Two StartCmds racing through the (slow, awaited) engine warmup must not
    both pass the running-state guard: that would construct/warm the engines
    twice (ADR-7: one MLX owner, doubled RSS) and start two captures, of which
    only the last is kept -- the first ffmpeg/pump would leak beyond StopCmd's
    reach. The start lock serializes them; the loser re-checks state."""
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()

    await asyncio.gather(
        pipeline._on_command(StartCmd(kind="device", index=0)),
        pipeline._on_command(StartCmd(kind="device", index=0)),
    )
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    assert harness.asr.warmup_calls == 1
    assert harness.llm.warmup_calls == 1
    assert len(harness.captures) == 1
    assert harness.captures[0].start_calls == 1
    states = [s["state"] for s in harness.server.events_of_type("status")]
    assert states == ["loading_models", "running"]


async def test_restart_session_resets_seq_and_force_cut_state_no_warm_repeat(
    tmp_path: Path,
) -> None:
    """start -> stop -> start: fresh seq handling, no cross-session force-cut
    dedup leakage, warm not repeated, clean event sequence (Directive item 4)."""
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()

    harness.asr.set_result_for_marker(
        0.5, ASRResult(text="prima sessione", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine(
        "prima sessione", TranslationPair(it="Prima sessione.", en="First session.")
    )
    speech_probs = [0.9] * 28
    silence_probs = [0.05] * 20
    harness.vad.script(speech_probs + silence_probs)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")
    assert harness.asr.warmup_calls == 1
    assert harness.llm.warmup_calls == 1

    capture_1 = harness.captures[0]
    frame_a = np.full(FRAME_SAMPLES, 0.5, dtype=np.float32)
    for _ in range(len(speech_probs) + len(silence_probs)):
        capture_1.push(frame_a)

    await _wait_until(
        lambda: any(e["tier"] == "refined" for e in harness.server.events_of_type("subtitle"))
    )
    session1_refined = [
        e for e in harness.server.events_of_type("subtitle") if e["tier"] == "refined"
    ]
    assert len(session1_refined) == 1
    assert session1_refined[0]["seq"] == 0
    assert pipeline._prev_final_it_text == "Prima sessione."
    assert pipeline._seq_latest_it != {}

    await pipeline._on_command(StopCmd())
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "stopped")

    # session 2: same fake engines, a different marker/text pair
    harness.asr.set_result_for_marker(
        0.25, ASRResult(text="seconda sessione", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine(
        "seconda sessione", TranslationPair(it="Seconda sessione.", en="Second session.")
    )
    harness.vad.script(speech_probs + silence_probs)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    # warm not repeated across sessions (lazy-load idempotency)
    assert harness.asr.warmup_calls == 1
    assert harness.llm.warmup_calls == 1
    # a fresh session clears the force-cut continuity anchor entirely, regardless
    # of how close session 1's last timestamp happens to be to session 2's first
    assert pipeline._prev_final_it_text is None
    assert pipeline._seq_latest_it == {}
    assert pipeline._continuation_prev_seq == {}

    assert len(harness.captures) == 2
    capture_2 = harness.captures[1]
    frame_b = np.full(FRAME_SAMPLES, 0.25, dtype=np.float32)
    for _ in range(len(speech_probs) + len(silence_probs)):
        capture_2.push(frame_b)

    await _wait_until(
        lambda: len(
            [e for e in harness.server.events_of_type("subtitle") if e["tier"] == "refined"]
        )
        == 2
    )
    refined_events = [
        e for e in harness.server.events_of_type("subtitle") if e["tier"] == "refined"
    ]
    session2_refined = refined_events[-1]
    # fresh seq handling: session 2's segmenter is reconstructed from seq 0 too
    assert session2_refined["seq"] == 0
    # no cross-session dedup leakage: session 2's text is untouched by session 1's content
    assert session2_refined["it"] == "Seconda sessione."
    assert session2_refined["en"] == "Second session."

    states = [s["state"] for s in harness.server.events_of_type("status")]
    assert states == ["loading_models", "running", "stopped", "running"]


# ---------------------------------------------------------------------------
# force-cut dedup continuity (white-box: pipeline._route_segment, which records
# the continuation boundary at enqueue time, driving the real inference thread)
# ---------------------------------------------------------------------------


async def test_force_cut_continuation_dedups_against_previous_final(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    # seq 0: a final caused by a force-cut, ending at t=1.000
    seg0 = _segment(0, 10.0, t_start=0.0, t_end=1.000, final=True)
    harness.asr.set_result_for_marker(
        10.0, ASRResult(text="ciao a tutti come", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine(
        "ciao a tutti come", TranslationPair(it="Ciao a tutti, come", en="Hi everyone, how")
    )
    pipeline._route_segment(seg0)
    await _wait_until(
        lambda: any(e["tier"] == "refined" for e in harness.server.events_of_type("subtitle"))
    )

    assert pipeline._prev_final_it_text == "Ciao a tutti, come"
    assert pipeline._seq_latest_it[0] == "Ciao a tutti, come"

    # seq 1: starts within 2 frames of seg0's t_end -> continuation of seg0
    continuity_t_start = 1.000 + FRAME_SAMPLES / SAMPLE_RATE  # well within 2*frame_dur
    seg1_raw = _segment(1, 20.0, t_start=continuity_t_start, t_end=1.5, final=False)
    harness.asr.set_result_for_marker(
        20.0, ASRResult(text="ciao a tutti come stai", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("stai", "you doing")
    pipeline._route_segment(seg1_raw)
    await _wait_until(lambda: len(harness.server.events_of_type("subtitle")) == 3)

    raw_events = harness.server.events_of_type("subtitle")
    assert raw_events, "expected a raw subtitle broadcast"
    raw = raw_events[-1]
    assert raw["tier"] == "raw"
    assert raw["it"] == "stai"  # "ciao a tutti come" overlap stripped by dedup_overlap
    assert raw["en"] == "you doing"


async def test_force_cut_dedup_still_applies_when_raw_precedes_refine_completion(
    tmp_path: Path,
) -> None:
    """Force-cut ordering regression: the continuation's first RAW is normally
    processed BEFORE the previous seq's REFINE completes (RAW outranks REFINE;
    a refine takes seconds). The anchor must resolve at dedup time to seq 0's
    best-available text (here its ASR transcript, refine still mid-generation),
    not be permanently cached as missing."""
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    started, gate = _arm_streaming_refine(harness)
    harness.asr.set_result_for_marker(
        10.0, ASRResult(text="ciao a tutti come", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine(
        "ciao a tutti come", TranslationPair(it="Ciao a tutti, come", en="Hi everyone, how")
    )
    harness.asr.set_result_for_marker(
        20.0, ASRResult(text="ciao a tutti come stai", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("stai", "you doing")

    # seq 0: force-cut final; its refine suspends at the gate after ASR
    pipeline._route_segment(_segment(0, 10.0, t_start=0.0, t_end=12.0, final=True))
    assert started.wait(timeout=2.0), "refine never started"

    # seq 1: the continuation's first RAW (t_start == seq 0's t_end) arrives
    # while REFINE(0) is mid-generation and preempts it inline
    pipeline._route_segment(_segment(1, 20.0, t_start=12.0, t_end=12.5, final=False))
    gate.set()

    await _wait_until(lambda: len(harness.server.events_of_type("subtitle")) == 3)
    events = harness.server.events_of_type("subtitle")
    raws = [e for e in events if e["tier"] == "raw"]
    refined_index = next(i for i, e in enumerate(events) if e["tier"] == "refined")
    # the preempting RAW really was processed before the refine completed...
    assert all(events.index(r) < refined_index for r in raws)
    # ...and its overlap was still deduped against seq 0's ASR transcript
    assert [r["it"] for r in raws] == ["stai", "stai"]
    assert raws[-1]["en"] == "you doing"


async def test_non_continuation_segment_is_not_deduped(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    seg0 = _segment(0, 10.0, t_start=0.0, t_end=1.0, final=True)
    harness.asr.set_result_for_marker(
        10.0, ASRResult(text="buonasera", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine("buonasera", TranslationPair(it="Buonasera.", en="Good evening."))
    pipeline._run_refine(_Job(kind=_JobKind.REFINE, job_id=1, seq=0, segment=seg0))
    await asyncio.sleep(0.05)

    # seq 1 starts a full 2 seconds later (a genuine new utterance, not a force-cut continuation)
    seg1 = _segment(1, 20.0, t_start=3.0, t_end=4.0, final=True)
    harness.asr.set_result_for_marker(
        20.0, ASRResult(text="buonasera a tutti", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine(
        "buonasera a tutti",
        TranslationPair(it="Buonasera a tutti.", en="Good evening everyone."),
    )
    pipeline._run_refine(_Job(kind=_JobKind.REFINE, job_id=2, seq=1, segment=seg1))
    await asyncio.sleep(0.05)

    refined = harness.server.events_of_type("subtitle")
    assert refined[-1]["it"] == "Buonasera a tutti."  # untouched: no overlap stripped


# ---------------------------------------------------------------------------
# unreliable-result suppression
# ---------------------------------------------------------------------------


async def test_unreliable_raw_result_is_not_broadcast(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    seg = _segment(0, 0.5, t_start=0.0, t_end=1.0, final=False)
    harness.asr.set_result_for_marker(
        0.5, ASRResult(text="UNRELIABLE", avg_logprob=-2.0, no_speech_prob=0.9)
    )
    pipeline._run_raw(_Job(kind=_JobKind.RAW, job_id=1, seq=0, segment=seg))
    await asyncio.sleep(0.05)

    assert harness.server.events_of_type("subtitle") == []
    assert harness.llm.translate_fast_calls == []


async def test_unreliable_final_result_suppressed_and_no_context_pushed(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    seg = _segment(0, 0.5, t_start=0.0, t_end=1.0, final=True)
    harness.asr.set_result_for_marker(
        0.5, ASRResult(text="UNRELIABLE", avg_logprob=-2.0, no_speech_prob=0.9)
    )
    pipeline._run_refine(_Job(kind=_JobKind.REFINE, job_id=1, seq=0, segment=seg))
    await asyncio.sleep(0.05)

    assert harness.server.events_of_type("subtitle") == []
    assert harness.llm.push_context_calls == []
    assert pipeline._prev_final_it_text is None


# ---------------------------------------------------------------------------
# ADR-7 queue semantics: REFINE backlog cap + drop-oldest
# ---------------------------------------------------------------------------


async def test_refine_backlog_drop_at_cap_three(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    for seq in range(5):
        marker = 1.0 + seq
        harness.asr.set_result_for_marker(
            marker, ASRResult(text=f"text{seq}", avg_logprob=-0.1, no_speech_prob=0.05)
        )

    gate = threading.Event()
    started = threading.Event()
    harness.asr.gate = gate
    harness.asr.started_event = started

    pipeline._enqueue_refine(_segment(0, 1.0, t_start=0.0, t_end=1.0, final=True))
    assert started.wait(timeout=2.0), "seq 0's job never started processing"

    for seq in range(1, 5):
        pipeline._enqueue_refine(
            _segment(seq, 1.0 + seq, t_start=float(seq), t_end=float(seq) + 1.0, final=True)
        )

    with pipeline._jobs_lock:
        queued_seqs = [pipeline._refine_jobs[jid].seq for jid in pipeline._refine_queue_order]
    assert queued_seqs == [2, 3, 4], "expected seq 1 (oldest) to be dropped at cap=3"

    gate.set()
    await _wait_until(lambda: len(harness.server.events_of_type("subtitle")) == 4)

    texts = {e["it"] for e in harness.server.events_of_type("subtitle")}
    assert texts == {"text0", "text2", "text3", "text4"}
    assert "text1" not in texts


# ---------------------------------------------------------------------------
# ADR-7 queue semantics: newer RAW job for the same seq supersedes the queued one
# ---------------------------------------------------------------------------


async def test_newer_raw_job_supersedes_queued_unprocessed_one(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    harness.asr.set_result_for_marker(
        9.0, ASRResult(text="decoy", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.asr.set_result_for_marker(
        2.0, ASRResult(text="old-partial", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.asr.set_result_for_marker(
        3.0, ASRResult(text="new-partial", avg_logprob=-0.1, no_speech_prob=0.05)
    )

    gate = threading.Event()
    started = threading.Event()
    harness.asr.gate = gate
    harness.asr.started_event = started

    # decoy REFINE job occupies the inference thread first
    pipeline._enqueue_refine(_segment(99, 9.0, t_start=0.0, t_end=1.0, final=True))
    assert started.wait(timeout=2.0)

    # two RAW jobs for the same seq queue up behind the decoy; the second supersedes the first
    pipeline._enqueue_raw(_segment(5, 2.0, t_start=0.0, t_end=0.5, final=False))
    pipeline._enqueue_raw(_segment(5, 3.0, t_start=0.0, t_end=1.0, final=False))

    with pipeline._jobs_lock:
        assert len(pipeline._invalidated) == 1

    gate.set()
    # decoy's refined subtitle + the surviving (newer) raw's split pair: the
    # it-first broadcast, then the translated re-broadcast (ADR-16)
    await _wait_until(lambda: len(harness.server.events_of_type("subtitle")) == 3)

    raws = [e for e in harness.server.events_of_type("subtitle") if e["tier"] == "raw"]
    assert len(raws) == 2
    assert [r["it"] for r in raws] == ["new-partial", "new-partial"]
    assert raws[0]["en"] == ""  # it-first broadcast: no prior en for this seq
    assert raws[1]["en"] == "EN:new-partial"  # translate-half re-broadcast


# ---------------------------------------------------------------------------
# ADR-7 aging amendment: an overdue REFINE preempts the next RAW pop
# ---------------------------------------------------------------------------


async def test_aging_lets_overdue_refine_jobs_flow_despite_continuous_raw_jobs(
    tmp_path: Path,
) -> None:
    """Regression test for the real-world e2e starvation bug: continuous
    hop-cadence RAW jobs during a long force-cut monologue must not starve
    REFINE until the session ends.

    Uses an injected fake clock (not real sleeps): each fake ASR call advances
    it by a fixed "virtual" duration, simulating "every job takes 0.4s" without
    actually taking 0.4s of wall-clock time each, so "RAW jobs arrive every
    0.5s continuously" plays out deterministically and fast (< 1s real time).
    """
    clock = _FakeClock()
    harness = make_harness(tmp_path, clock_fn=clock)
    harness.llm.clock = clock
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    job_virtual_seconds = 0.4
    gate = threading.Event()
    started = threading.Event()
    harness.asr.gate = gate
    harness.asr.started_event = started

    # decoy stalls the worker so the whole scenario below can be enqueued
    # without racing the background inference thread
    harness.asr.set_result_for_marker(
        -1.0, ASRResult(text="decoy", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    pipeline._enqueue_raw(_segment(9_999, -1.0, t_start=0.0, t_end=0.1, final=False))
    assert started.wait(timeout=2.0)
    harness.asr.on_call = lambda: clock.advance(job_virtual_seconds)

    refine_count = 3
    for seq in range(refine_count):
        marker = 1_000.0 + seq
        harness.asr.set_result_for_marker(
            marker, ASRResult(text=f"finale{seq}", avg_logprob=-0.1, no_speech_prob=0.05)
        )
        harness.llm.set_refine(
            f"finale{seq}", TranslationPair(it=f"Finale {seq}.", en=f"Final {seq}.")
        )
        pipeline._enqueue_refine(
            _segment(seq, marker, t_start=float(seq), t_end=float(seq) + 1.0, final=True)
        )

    # a long, continuous stream of RAW jobs for distinct seqs (so none of them
    # supersede each other) -- reproduces "hop-cadence partials during a 12s
    # force-cut monologue" permanently outranking REFINE under naive priority
    raw_count = 40
    for i in range(raw_count):
        marker = 2_000.0 + i
        harness.asr.set_result_for_marker(
            marker, ASRResult(text=f"raw{i}", avg_logprob=-0.1, no_speech_prob=0.05)
        )
        pipeline._enqueue_raw(
            _segment(10_000 + i, marker, t_start=float(i), t_end=float(i) + 0.5, final=False)
        )

    gate.set()
    # each RAW job (decoy + raw_count) broadcasts twice (ADR-16 split raw)
    await _wait_until(
        lambda: len(harness.server.events_of_type("subtitle"))
        == 2 * (1 + raw_count) + refine_count,
        timeout=4.0,
    )

    events = harness.server.events_of_type("subtitle")
    refined = [e for e in events if e["tier"] == "refined"]
    assert len(refined) == refine_count
    assert {e["it"] for e in refined} == {f"Finale {i}." for i in range(refine_count)}

    # "refined events still flow during the run": none of them was starved
    # until the very end (i.e. until the RAW supply exhausted on its own)
    refined_positions = [i for i, e in enumerate(events) if e["tier"] == "refined"]
    assert max(refined_positions) < len(events) - 1, (
        "a refined event was starved until the very end of the run"
    )

    # each refine was serviced within ~2x the aging threshold of virtual time
    # elapsed since it was enqueued (all 3 were enqueued at virtual t=0, while
    # the worker was still stalled on the decoy's gate)
    assert len(harness.llm.refine_call_clock_times) == refine_count
    for clock_at_service in harness.llm.refine_call_clock_times:
        assert clock_at_service <= 2 * REFINE_MAX_WAIT_SECONDS


async def test_aging_never_runs_refine_before_its_seqs_still_queued_raw(
    tmp_path: Path,
) -> None:
    """SPEC §5: refined is terminal per seq -- an overdue REFINE(N) must not age
    in past a still-queued RAW(N), which would broadcast that raw AFTER its
    seq's terminal refined (and waste the raw inference)."""
    clock = _FakeClock()
    harness = make_harness(tmp_path, clock_fn=clock)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    gate = threading.Event()
    started = threading.Event()
    harness.asr.gate = gate
    harness.asr.started_event = started

    # decoy stalls the worker so the RAW/REFINE pair below can be enqueued and
    # made overdue before the worker sees either
    harness.asr.set_result_for_marker(
        -1.0, ASRResult(text="decoy", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    pipeline._enqueue_raw(_segment(9_999, -1.0, t_start=0.0, t_end=0.1, final=False))
    assert started.wait(timeout=2.0)

    harness.asr.set_result_for_marker(
        5.0, ASRResult(text="parziale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("parziale", "partial")
    harness.asr.set_result_for_marker(
        6.0, ASRResult(text="finale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine("finale", TranslationPair(it="Finale.", en="Final."))
    pipeline._enqueue_raw(_segment(0, 5.0, t_start=10.0, t_end=10.5, final=False))
    pipeline._enqueue_refine(_segment(0, 6.0, t_start=10.0, t_end=11.0, final=True))
    clock.advance(REFINE_MAX_WAIT_SECONDS + 0.1)  # REFINE(0) is now overdue

    gate.set()
    # decoy raw x2 + seq-0 raw x2 (ADR-16 split raw) + seq-0 refined
    await _wait_until(lambda: len(harness.server.events_of_type("subtitle")) == 5)

    events = harness.server.events_of_type("subtitle")
    seq0_raw_indices = [
        i for i, e in enumerate(events) if e["tier"] == "raw" and e["seq"] == 0
    ]
    seq0_refined_index = next(
        i for i, e in enumerate(events) if e["tier"] == "refined" and e["seq"] == 0
    )
    assert seq0_raw_indices, "expected raw broadcasts for seq 0"
    assert max(seq0_raw_indices) < seq0_refined_index, (
        "raw for seq 0 was broadcast after its terminal refined"
    )


# ---------------------------------------------------------------------------
# ADR-7 cooperative-preemption amendment: a RAW that arrives while an aged-in
# REFINE is mid-generation is serviced inline (and broadcast) BEFORE the refine
# completes; SHUTDOWN/CONTROL mid-refine abandon it cleanly.
# ---------------------------------------------------------------------------


def _arm_streaming_refine(harness: Harness, *, tokens: int = 8) -> tuple[
    threading.Event, threading.Event
]:
    """Configure the fake LLM so its next refine streams ``tokens`` tokens and
    pauses at its start (on a gate) until released -- long enough that the
    worker's every-4-token preemption poll runs at least once. Returns
    ``(started, gate)``."""
    started = threading.Event()
    gate = threading.Event()
    harness.llm.refine_token_count = tokens
    harness.llm.refine_started_event = started
    harness.llm.refine_gate = gate
    return started, gate


async def test_raw_job_preempts_in_flight_refine_and_is_emitted_first(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    started, gate = _arm_streaming_refine(harness)
    harness.asr.set_result_for_marker(
        5.0, ASRResult(text="finale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine("finale", TranslationPair(it="Finale.", en="Final."))
    harness.asr.set_result_for_marker(
        6.0, ASRResult(text="parziale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("parziale", "partial")

    pipeline._enqueue_refine(_segment(0, 5.0, t_start=0.0, t_end=1.0, final=True))
    assert started.wait(timeout=2.0), "refine never started"

    # a RAW arrives while the refine is suspended at its first token
    pipeline._enqueue_raw(_segment(1, 6.0, t_start=1.0, t_end=1.5, final=False))
    gate.set()  # let the refine stream its remaining tokens

    # the preempting RAW broadcasts twice (ADR-16 split raw) + the refined event
    await _wait_until(
        lambda: len(harness.server.events_of_type("subtitle")) == 3, timeout=3.0
    )
    events = harness.server.events_of_type("subtitle")
    raws = [e for e in events if e["tier"] == "raw"]
    refined_index = next(i for i, e in enumerate(events) if e["tier"] == "refined")
    assert len(raws) == 2
    assert all(events.index(r) < refined_index for r in raws), (
        "both split-raw events must be emitted before the refine completes"
    )
    assert [r["it"] for r in raws] == ["parziale", "parziale"]
    assert raws[0]["en"] == ""  # it-first broadcast
    assert raws[1]["en"] == "partial"  # translate-half re-broadcast
    assert events[refined_index]["it"] == "Finale."
    assert harness.llm.refine_abandoned == 0  # completed normally, not abandoned


async def test_shutdown_mid_refine_abandons_it_cleanly(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    started, gate = _arm_streaming_refine(harness)
    harness.asr.set_result_for_marker(
        5.0, ASRResult(text="finale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine("finale", TranslationPair(it="Finale.", en="Final."))

    pipeline._enqueue_refine(_segment(0, 5.0, t_start=0.0, t_end=1.0, final=True))
    assert started.wait(timeout=2.0)

    # a SHUTDOWN sentinel becomes pending behind the suspended refine
    job_id = pipeline._next_job_id()
    sentinel = _Job(kind=_JobKind.SHUTDOWN, job_id=job_id, seq=-1, segment=None)
    pipeline._queue.put((_JobKind.SHUTDOWN.value, job_id, sentinel))
    gate.set()  # resume: the every-4-token poll finds the SHUTDOWN and abandons

    await _wait_until(lambda: harness.llm.refine_abandoned == 1, timeout=3.0)
    await _wait_until(lambda: pipeline._inference_thread is None or not
                      pipeline._inference_thread.is_alive(), timeout=3.0)

    assert not [
        e for e in harness.server.events_of_type("subtitle") if e["tier"] == "refined"
    ]
    with pipeline._jobs_lock:
        assert pipeline._refine_outstanding == 0  # marked done even though abandoned


async def test_fallback_switch_mid_refine_abandons_refine_then_switches(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    started, gate = _arm_streaming_refine(harness)
    harness.asr.set_result_for_marker(
        5.0, ASRResult(text="finale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine("finale", TranslationPair(it="Finale.", en="Final."))

    pipeline._enqueue_refine(_segment(0, 5.0, t_start=0.0, t_end=1.0, final=True))
    assert started.wait(timeout=2.0)

    # a CONTROL (fallback switch) becomes pending mid-refine
    pipeline._submit_control_job(pipeline._run_switch_to_fallback)
    gate.set()

    await _wait_until(lambda: harness.llm.switch_to_fallback_calls == 1, timeout=3.0)
    assert harness.llm.refine_abandoned == 1
    assert not [
        e for e in harness.server.events_of_type("subtitle") if e["tier"] == "refined"
    ]
    # the switch ran on the inference thread AFTER the abandon (worker's next pop)
    assert harness.llm.switch_to_fallback_thread_name == "Pipeline-inference"
    with pipeline._jobs_lock:
        assert pipeline._refine_outstanding == 0


# ---------------------------------------------------------------------------
# ADR-16 split raw: it-first broadcast after ASR, translated re-broadcast after
# translate_fast; carry-forward of the previous partial's en; superseded jobs
# skip the translate half.
# ---------------------------------------------------------------------------


async def test_split_raw_emits_it_only_then_translated_en_for_same_seq(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    harness.asr.set_result_for_marker(
        4.0, ASRResult(text="primo parziale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("primo parziale", "first partial")
    pipeline._run_raw(
        _Job(
            kind=_JobKind.RAW,
            job_id=1,
            seq=0,
            segment=_segment(0, 4.0, t_start=0.0, t_end=0.5, final=False),
        )
    )
    await _wait_until(lambda: len(harness.server.events_of_type("subtitle")) == 2)

    events = harness.server.events_of_type("subtitle")
    assert [e["tier"] for e in events] == ["raw", "raw"]
    assert [e["seq"] for e in events] == [0, 0]
    assert [e["it"] for e in events] == ["primo parziale", "primo parziale"]
    assert events[0]["en"] == ""  # it-first broadcast precedes any translation
    assert events[1]["en"] == "first partial"  # translated re-broadcast


async def test_split_raw_carries_previous_en_forward_on_subsequent_partials(
    tmp_path: Path,
) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    harness.asr.set_result_for_marker(
        4.0, ASRResult(text="primo parziale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("primo parziale", "first partial")
    harness.asr.set_result_for_marker(
        5.0, ASRResult(text="primo parziale esteso", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("primo parziale esteso", "first partial extended")

    pipeline._run_raw(
        _Job(
            kind=_JobKind.RAW,
            job_id=1,
            seq=0,
            segment=_segment(0, 4.0, t_start=0.0, t_end=0.5, final=False),
        )
    )
    pipeline._run_raw(
        _Job(
            kind=_JobKind.RAW,
            job_id=2,
            seq=0,
            segment=_segment(0, 5.0, t_start=0.0, t_end=1.0, final=False),
        )
    )
    await _wait_until(lambda: len(harness.server.events_of_type("subtitle")) == 4)

    events = harness.server.events_of_type("subtitle")
    # second partial's it-first broadcast carries the first partial's en forward
    assert events[2]["it"] == "primo parziale esteso"
    assert events[2]["en"] == "first partial"
    assert events[3]["it"] == "primo parziale esteso"
    assert events[3]["en"] == "first partial extended"


async def test_split_raw_superseded_job_skips_translate_half_once_seq_has_en(
    tmp_path: Path,
) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    harness.asr.set_result_for_marker(
        4.0, ASRResult(text="primo parziale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("primo parziale", "first partial")
    harness.asr.set_result_for_marker(
        5.0, ASRResult(text="parziale esteso", avg_logprob=-0.1, no_speech_prob=0.05)
    )

    # partial 1 completes both halves -> the seq now has English
    pipeline._run_raw(
        _Job(
            kind=_JobKind.RAW,
            job_id=1,
            seq=0,
            segment=_segment(0, 4.0, t_start=0.0, t_end=0.5, final=False),
        )
    )
    await _wait_until(lambda: len(harness.server.events_of_type("subtitle")) == 2)

    # simulate a newer RAW for seq 0 already enqueued while partial 2 runs: any
    # _pending_raw_by_seq entry for the seq means supersession (this job's own
    # entry was removed when it was popped)
    with pipeline._jobs_lock:
        pipeline._pending_raw_by_seq[0] = 999
    pipeline._run_raw(
        _Job(
            kind=_JobKind.RAW,
            job_id=2,
            seq=0,
            segment=_segment(0, 5.0, t_start=0.0, t_end=1.0, final=False),
        )
    )
    await _wait_until(lambda: len(harness.server.events_of_type("subtitle")) == 3)
    await asyncio.sleep(0.05)  # would give a (wrong) 4th broadcast time to land

    events = harness.server.events_of_type("subtitle")
    assert len(events) == 3  # partial 2: only the it-first broadcast; translate skipped
    assert events[2]["it"] == "parziale esteso"
    assert events[2]["en"] == "first partial"  # carried forward, not retranslated
    assert harness.llm.translate_fast_calls == ["primo parziale"]  # partial 2 never translated


async def test_split_raw_superseded_job_still_translates_when_seq_has_no_en_yet(
    tmp_path: Path,
) -> None:
    """EN-budget guarantee (ADR-16): during continuous speech every partial is
    superseded mid-run (hops outpace processing), so the first translate for a
    seq must complete even when superseded -- otherwise the seq's first English
    would be deferred to segment end, past the 2.2 s budget."""
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    harness.asr.set_result_for_marker(
        4.0, ASRResult(text="primo parziale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("primo parziale", "first partial")
    with pipeline._jobs_lock:
        pipeline._pending_raw_by_seq[0] = 999  # superseded, but seq 0 has no en yet
    pipeline._run_raw(
        _Job(
            kind=_JobKind.RAW,
            job_id=1,
            seq=0,
            segment=_segment(0, 4.0, t_start=0.0, t_end=0.5, final=False),
        )
    )
    await _wait_until(lambda: len(harness.server.events_of_type("subtitle")) == 2)

    events = harness.server.events_of_type("subtitle")
    assert events[0]["en"] == ""
    assert events[1]["en"] == "first partial"  # translate half ran despite supersession


# ---------------------------------------------------------------------------
# command handling: start (mic resolution) / stop / list_devices / reload_glossary
# ---------------------------------------------------------------------------


async def test_start_mic_resolves_device_matching_microphone_regex(tmp_path: Path) -> None:
    devices = [AudioDevice(0, "BlackHole 2ch"), AudioDevice(1, "MacBook Pro Microphone")]
    harness = make_harness(tmp_path, list_audio_devices_fn=lambda ffmpeg: devices)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="mic", index=None))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    assert len(harness.captures) == 1
    assert harness.captures[0].start_calls == 1


async def test_start_mic_falls_back_to_index_zero_when_no_microphone_named_device(
    tmp_path: Path,
) -> None:
    devices = [AudioDevice(0, "BlackHole 2ch"), AudioDevice(1, "Line In")]
    harness = make_harness(tmp_path, list_audio_devices_fn=lambda ffmpeg: devices)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="mic", index=None))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")
    assert len(harness.captures) == 1  # device index 0 chosen (no index assertion needed here)


async def test_start_device_then_stop_transitions_to_stopped(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="device", index=2))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    await pipeline._on_command(StopCmd())
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "stopped")


async def test_start_system_routes_to_system_capture_factory_when_supported(
    tmp_path: Path,
) -> None:
    harness = make_harness(
        tmp_path,
        system_audio_supported_fn=lambda: True,
        find_audiotap_fn=lambda: "/fake/sottovoce-audiotap",
    )
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="system", index=None))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    # routed through the system helper factory (not the ffmpeg capture factory),
    # with the resolved helper path
    assert harness.system_capture_helpers == ["/fake/sottovoce-audiotap"]
    assert len(harness.captures) == 1
    assert harness.captures[0].start_calls == 1


async def test_start_system_gating_failure_broadcasts_system_audio_unavailable(
    tmp_path: Path,
) -> None:
    harness = make_harness(tmp_path, system_audio_supported_fn=lambda: False)
    pipeline = harness.pipeline
    await pipeline.start()

    await pipeline._on_command(StartCmd(kind="system", index=None))
    await _wait_until(lambda: harness.server.events_of_type("error") != [])

    error = harness.server.events_of_type("error")[0]
    assert error["code"] == "system_audio_unavailable"
    assert "14.4" in error["message"]
    # gating happens before loading_models, so the state machine stays idle and
    # no engine is warmed or capture created
    assert harness.captures == []
    assert harness.asr.warmup_calls == 0
    states = [s["state"] for s in harness.server.events_of_type("status")]
    assert "running" not in states
    assert "loading_models" not in states
    assert pipeline._state == "idle"


async def test_start_system_does_not_require_ffmpeg(tmp_path: Path) -> None:
    """System audio skips ffmpeg resolution entirely: a missing ffmpeg must not
    block a system-source start (only mic/device need it)."""
    harness = make_harness(
        tmp_path,
        find_ffmpeg_fn=lambda: None,
        system_audio_supported_fn=lambda: True,
        find_audiotap_fn=lambda: "/fake/sottovoce-audiotap",
    )
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="system", index=None))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    assert harness.server.events_of_type("error") == []
    assert harness.system_capture_helpers == ["/fake/sottovoce-audiotap"]


async def test_list_devices_broadcasts_devices_event(tmp_path: Path) -> None:
    devices = [AudioDevice(0, "Built-in Microphone")]
    harness = make_harness(tmp_path, list_audio_devices_fn=lambda ffmpeg: devices)
    await harness.pipeline.start()

    await harness.pipeline._on_command(ListDevicesCmd())
    await _wait_until(lambda: harness.server.events_of_type("devices") != [])

    event = harness.server.events_of_type("devices")[0]
    assert event["devices"] == [{"index": 0, "name": "Built-in Microphone"}]


async def test_reload_glossary_command_reloads(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    await harness.pipeline.start()
    # Glossary.reload() never raises even on a missing file; this just exercises the wiring.
    await harness.pipeline._on_command(ReloadGlossaryCmd())


# ---------------------------------------------------------------------------
# error paths
# ---------------------------------------------------------------------------


async def test_start_with_no_ffmpeg_emits_ffmpeg_missing_error(tmp_path: Path) -> None:
    harness = make_harness(tmp_path, find_ffmpeg_fn=lambda: None)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("error") != [])

    error = harness.server.events_of_type("error")[0]
    assert error["code"] == "ffmpeg_missing"
    assert harness.captures == []


async def test_start_with_capture_error_emits_capture_failed(tmp_path: Path) -> None:
    harness = make_harness(tmp_path, capture_start_error="ffmpeg exited with code 1")
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("error") != [])

    error = harness.server.events_of_type("error")[0]
    assert error["code"] == "capture_failed"
    assert error["message"] == "ffmpeg exited with code 1"
    statuses = harness.server.events_of_type("status")
    running_statuses = [s for s in statuses if s["state"] == "running"]
    assert running_statuses == []


async def test_first_start_capture_failure_returns_to_idle_not_stuck_loading_models(
    tmp_path: Path,
) -> None:
    """First-ever start (engines not pre-warmed): _ensure_engines_ready has set
    loading_models before the capture is started, so a synchronous capture
    failure must transition back to idle -- not leave clients on loading_models
    forever (which also makes download_models refuse to run)."""
    harness = make_harness(tmp_path, capture_start_error="boom")
    pipeline = harness.pipeline
    await pipeline.start()

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("error") != [])

    assert harness.server.events_of_type("error")[0]["code"] == "capture_failed"
    states = [s["state"] for s in harness.server.events_of_type("status")]
    assert states == ["loading_models", "idle"]
    assert pipeline._state == "idle"


async def test_unexpected_exception_in_command_sets_error_state(tmp_path: Path) -> None:
    def raising_list_devices(ffmpeg: str) -> list[AudioDevice]:
        raise RuntimeError("boom")

    harness = make_harness(tmp_path, list_audio_devices_fn=raising_list_devices)
    await harness.pipeline.start()

    await harness.pipeline._on_command(ListDevicesCmd())
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "error")

    error = harness.server.events_of_type("error")[0]
    assert error["code"] == "internal"


# ---------------------------------------------------------------------------
# download_models: progress + state transitions, and failure recovery
# ---------------------------------------------------------------------------


async def test_download_models_progress_and_transitions_to_idle(tmp_path: Path) -> None:
    harness = make_harness(tmp_path, manager_ready=False)
    harness.manager.progress_script = [("vad", 1000, 2000), ("vad", 2000, 2000)]
    pipeline = harness.pipeline
    await pipeline.start()

    # models_ready reflects disk state; false before download, per the initial hello snapshot
    assert harness.server.snapshots[-1] == ("idle", False, False)

    await pipeline._on_command(DownloadModelsCmd())
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "idle")

    # Directive ruling: download_models does NOT warm engines -- only downloading -> idle
    states = [s["state"] for s in harness.server.events_of_type("status")]
    assert states == ["downloading", "idle"]

    progress_events = harness.server.events_of_type("download_progress")
    assert progress_events[0] == {
        "type": "download_progress",
        "model": "vad",
        "pct": 50.0,
        "bytes_done": 1000,
        "bytes_total": 2000,
    }
    assert harness.asr.warmup_calls == 0
    assert harness.llm.warmup_calls == 0
    # the idle snapshot right after a successful download already reports models_ready=true
    assert harness.server.snapshots[-1] == ("idle", True, False)


async def test_download_models_failure_emits_error_and_returns_to_idle(tmp_path: Path) -> None:
    harness = make_harness(tmp_path, manager_ready=False)
    harness.manager.raise_on_ensure_all = RuntimeError("network down")
    pipeline = harness.pipeline
    await pipeline.start()

    await pipeline._on_command(DownloadModelsCmd())
    await _wait_until(lambda: harness.server.events_of_type("error") != [])

    error = harness.server.events_of_type("error")[0]
    assert error["code"] == "model_download_failed"
    states = [s["state"] for s in harness.server.events_of_type("status")]
    assert states[-1] == "idle"
    assert "error" not in states


# ---------------------------------------------------------------------------
# memory guard (ADR-13)
# ---------------------------------------------------------------------------


async def test_memory_degrade_soft_then_hard_switches_fallback_on_inference_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline_module, "MEMORY_CHECK_SECONDS", 0.02)
    rss_sequence = iter([100, 8500, 9200, 9200, 9200])

    def rss_mb_fn() -> int:
        return next(rss_sequence, 9200)

    harness = make_harness(tmp_path, rss_mb_fn=rss_mb_fn)
    await harness.pipeline.start()
    await _ensure_engines(harness)

    await _wait_until(lambda: harness.llm.switch_to_fallback_calls >= 1, timeout=3.0)

    assert harness.llm.set_context_limit_calls == [CONTEXT_SEGMENTS_DEGRADED]
    assert harness.llm.switch_to_fallback_calls == 1
    assert harness.llm.switch_to_fallback_thread_name == "Pipeline-inference"

    levels = [e["level"] for e in harness.server.events_of_type("memory")]
    assert "degraded_context" in levels
    assert "degraded_model" in levels


async def test_fallback_switch_failure_broadcasts_error_and_primary_keeps_translating(
    tmp_path: Path,
) -> None:
    """ADR-13 regression: a failed fallback load (it runs precisely under RSS
    pressure) must surface an error event and leave the primary model
    translating -- not silently kill every later job."""
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    harness.llm.raise_on_switch = RuntimeError("fallback load failed")
    pipeline._submit_control_job(pipeline._run_switch_to_fallback)
    await _wait_until(lambda: harness.server.events_of_type("error") != [])

    error = harness.server.events_of_type("error")[0]
    assert error["code"] == "internal"
    assert "fallback" in error["message"]
    assert harness.llm.active_model == "primary"

    # translation still works on the primary model afterwards
    harness.asr.set_result_for_marker(
        4.0, ASRResult(text="ancora vivo", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("ancora vivo", "still alive")
    pipeline._enqueue_raw(_segment(0, 4.0, t_start=0.0, t_end=0.5, final=False))
    await _wait_until(
        lambda: any(e["en"] == "still alive" for e in harness.server.events_of_type("subtitle"))
    )


async def test_memory_guard_loop_survives_a_failing_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline_module, "MEMORY_CHECK_SECONDS", 0.02)
    calls = {"n": 0}

    def rss_mb_fn() -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("psutil hiccup")
        return 100

    harness = make_harness(tmp_path, rss_mb_fn=rss_mb_fn)
    await harness.pipeline.start()

    # the loop must outlive the first (raising) iteration and keep reporting
    await _wait_until(lambda: harness.server.events_of_type("memory") != [], timeout=3.0)
    assert calls["n"] >= 2


async def test_shutdown_survives_an_already_failed_background_task(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()

    async def boom() -> None:
        raise RuntimeError("task crashed")

    pipeline._wav_task = asyncio.create_task(boom())
    await asyncio.sleep(0)  # let it fail before shutdown awaits it

    await pipeline.shutdown()  # must not re-raise the task's failure
    assert harness.server.stopped is True


# ---------------------------------------------------------------------------
# FileCapture end-to-end (auto-start, stopped at EOF)
# ---------------------------------------------------------------------------


def _write_tiny_wav(path: Path, *, seconds: float = 1.0) -> None:
    n_frames = int(SAMPLE_RATE * seconds)
    samples = np.zeros(n_frames, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())


async def test_file_capture_auto_starts_and_broadcasts_stopped_at_eof(tmp_path: Path) -> None:
    wav_path = tmp_path / "fixture.wav"
    _write_tiny_wav(wav_path, seconds=1.0)

    harness = make_harness(tmp_path, wav_file=wav_path, wav_file_paced=False)
    await harness.pipeline.start()

    await _wait_until(
        lambda: any(s["state"] == "stopped" for s in harness.server.events_of_type("status")),
        timeout=4.0,
    )
    states = [s["state"] for s in harness.server.events_of_type("status")]
    assert "running" in states
    assert states[-1] == "stopped"


async def test_file_capture_rejects_wrong_format(tmp_path: Path) -> None:
    wav_path = tmp_path / "stereo.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)  # stereo -- must be rejected (mono required)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(np.zeros(1000, dtype=np.int16).tobytes())

    harness = make_harness(tmp_path, wav_file=wav_path, wav_file_paced=False)
    await harness.pipeline.start()

    await _wait_until(lambda: harness.server.events_of_type("error") != [])
    error = harness.server.events_of_type("error")[0]
    assert error["code"] == "capture_failed"


async def test_file_capture_eof_gets_the_same_drain_as_stop(tmp_path: Path) -> None:
    """The wav-file auto-start path funnels through the same
    _frame_pump_loop -> _handle_capture_ended code as AudioCapture, so EOF
    broadcasts stopped immediately and still delivers the in-flight REFINE
    afterwards (trailing refined; v1.1.1 stop-drain reorder)."""
    wav_path = tmp_path / "fixture.wav"
    _write_tiny_wav(wav_path, seconds=2.0)

    harness = make_harness(tmp_path, wav_file=wav_path, wav_file_paced=False)
    pipeline = harness.pipeline

    gate = threading.Event()
    started = threading.Event()
    harness.asr.gate = gate
    harness.asr.started_event = started
    harness.asr.set_result_for_marker(
        0.9, ASRResult(text="finale", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_refine("finale", TranslationPair(it="Finale.", en="Final."))

    # enough speech-then-silence to close one final segment well before the
    # 2s file ends; no partial fires first (10 frames < HOP_SECONDS worth)
    harness.vad.script([0.9] * 10 + [0.05] * 20)

    await pipeline.start()
    await _wait_until(
        lambda: any(s["state"] == "running" for s in harness.server.events_of_type("status"))
    )

    # the file reaches EOF (paced=False -> near-instant) while the refine
    # triggered mid-file is still gated/blocked "in flight" on the inference
    # thread -- stopped broadcasts immediately anyway (capture is dead; the
    # drain no longer holds the state transition hostage)
    assert started.wait(timeout=2.0)
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "stopped")
    assert not any(
        e["tier"] == "refined" for e in harness.server.events_of_type("subtitle")
    )

    gate.set()
    await _wait_until(
        lambda: any(e["tier"] == "refined" for e in harness.server.events_of_type("subtitle"))
    )

    events = harness.server.events()
    stopped_index = next(
        i for i, e in enumerate(events) if e.get("type") == "status" and e["state"] == "stopped"
    )
    refined_index = next(
        i
        for i, e in enumerate(events)
        if e.get("type") == "subtitle" and e.get("tier") == "refined"
    )
    assert stopped_index < refined_index


# ---------------------------------------------------------------------------
# full raw -> refined flow through the real frame-pump + segmenter + inference threads
# ---------------------------------------------------------------------------


async def test_full_raw_then_refined_flow_through_real_segmenter(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    harness.asr.set_result_for_marker(
        0.5, ASRResult(text="ciao a tutti", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("ciao a tutti", "hello everyone")
    harness.llm.set_refine(
        "ciao a tutti", TranslationPair(it="Ciao a tutti.", en="Hello, everyone.")
    )

    speech_probs = [0.9] * 28
    silence_probs = [0.05] * 20
    harness.vad.script(speech_probs + silence_probs)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    capture = harness.captures[0]
    frame = np.full(FRAME_SAMPLES, 0.5, dtype=np.float32)
    for _ in range(len(speech_probs) + len(silence_probs)):
        capture.push(frame)

    await _wait_until(
        lambda: any(
            e["tier"] == "refined" for e in harness.server.events_of_type("subtitle")
        ),
        timeout=4.0,
    )

    subtitle_events = harness.server.events_of_type("subtitle")
    refined = [e for e in subtitle_events if e["tier"] == "refined"]
    assert len(refined) == 1
    assert refined[0]["it"] == "Ciao a tutti."
    assert refined[0]["en"] == "Hello, everyone."
    assert subtitle_events[-1]["tier"] == "refined"

    # ADR-16 split raw: every raw carries the transcript; en is "" only on the
    # seq's very first it-first broadcast (the first translate per seq always
    # completes, even when superseded) and "hello everyone" on every event
    # after that translate lands. The last raw job before the final always
    # completes its translate half too.
    raws = [e for e in subtitle_events if e["tier"] == "raw"]
    for r in raws:
        assert r["it"] == "ciao a tutti"
        assert r["en"] in ("", "hello everyone")
    if raws:
        assert raws[0]["en"] == ""  # very first raw event: nothing to carry forward
        assert raws[-1]["en"] == "hello everyone"


# ---------------------------------------------------------------------------
# session-end drain (Directive ADR-7 amendment; v1.1.1 reorder): stop/EOF
# broadcast `stopped` immediately, then wait for the REFINE backlog (bounded
# by STOP_DRAIN_TIMEOUT_SECONDS) so trailing refined subtitles still land
# ---------------------------------------------------------------------------


async def test_stop_broadcasts_stopped_immediately_and_trailing_refines_still_land(
    tmp_path: Path,
) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    # gate the inference thread so both queued refines are still pending when
    # stop lands -- makes the stopped-vs-refined ordering deterministic
    gate = threading.Event()
    started = threading.Event()
    harness.asr.gate = gate
    harness.asr.started_event = started
    for seq in range(2):
        marker = 5.0 + seq
        harness.asr.set_result_for_marker(
            marker, ASRResult(text=f"finale{seq}", avg_logprob=-0.1, no_speech_prob=0.05)
        )
        harness.llm.set_refine(
            f"finale{seq}", TranslationPair(it=f"Finale {seq}.", en=f"Final {seq}.")
        )
        pipeline._enqueue_refine(
            _segment(seq, marker, t_start=float(seq), t_end=float(seq) + 1.0, final=True)
        )
    assert started.wait(timeout=2.0)

    await pipeline._on_command(StopCmd())
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "stopped")

    gate.set()
    await _wait_until(
        lambda: len(
            [e for e in harness.server.events_of_type("subtitle") if e["tier"] == "refined"]
        )
        == 2
    )

    events = harness.server.events()
    stopped_index = next(
        i for i, e in enumerate(events) if e.get("type") == "status" and e["state"] == "stopped"
    )
    refined_indices = [
        i
        for i, e in enumerate(events)
        if e.get("type") == "subtitle" and e.get("tier") == "refined"
    ]
    assert len(refined_indices) == 2
    assert all(i > stopped_index for i in refined_indices), (
        "stopped broadcasts first; the drained refined events trail in after it"
    )


async def test_stop_drain_times_out_and_still_broadcasts_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline_module, "STOP_DRAIN_TIMEOUT_SECONDS", 0.1)
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    # a refine job that never completes (fake engine blocks forever -- gate never set)
    harness.asr.gate = threading.Event()
    started = threading.Event()
    harness.asr.started_event = started
    pipeline._enqueue_refine(_segment(0, 7.0, t_start=0.0, t_end=1.0, final=True))
    assert started.wait(timeout=2.0)

    await pipeline._on_command(StopCmd())
    await _wait_until(
        lambda: harness.server.events_of_type("status")[-1]["state"] == "stopped", timeout=3.0
    )
    # stopped was broadcast despite the stuck job (immediately, per the
    # v1.1.1 reorder); no refined subtitle was ever produced, and the counter
    # still shows the stuck job the shrunken drain timed out on
    assert harness.server.events_of_type("subtitle") == []
    with pipeline._jobs_lock:
        assert pipeline._refine_outstanding == 1

    harness.asr.gate.set()  # release the stuck job so its background thread can exit cleanly


async def test_start_during_stop_drain_begins_a_new_session_immediately(
    tmp_path: Path,
) -> None:
    """The v1.1.0 field bug: draining before the ``stopped`` broadcast held
    state at "running" for the whole drain window (~17 s of queued LLM
    refines), and every Start/Stop command in that window was silently
    rejected. With the reorder, ``stopped`` lands in well under the untouched
    30 s drain bound even with a stuck refine, a new session starts straight
    through the still-draining predecessor (the drain aborts on the epoch
    change), and the old session's stuck job cannot corrupt the new session's
    accounting (epoch-guarded decrement)."""
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    harness.asr.gate = threading.Event()
    started = threading.Event()
    harness.asr.started_event = started
    pipeline._enqueue_refine(_segment(0, 7.0, t_start=0.0, t_end=1.0, final=True))
    assert started.wait(timeout=2.0)

    await pipeline._on_command(StopCmd())
    await _wait_until(
        lambda: harness.server.events_of_type("status")[-1]["state"] == "stopped", timeout=3.0
    )

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(
        lambda: harness.server.events_of_type("status")[-1]["state"] == "running", timeout=3.0
    )
    assert len(harness.captures) == 2

    harness.asr.gate.set()  # old job completes mid-new-session; decrement is epoch-skipped
    await asyncio.sleep(0.1)
    with pipeline._jobs_lock:
        assert pipeline._refine_outstanding == 0


async def test_stale_jobs_after_drain_timeout_do_not_leak_into_next_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drain timeout leaves refine accounting nonzero and jobs undrained; the
    next session must hard-reset the counters (so its own stop is never stuck
    waiting the full drain window) and the worker must drop the stale queued
    job by its session epoch instead of broadcasting old audio text."""
    monkeypatch.setattr(pipeline_module, "STOP_DRAIN_TIMEOUT_SECONDS", 0.1)
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    # session 1: one refine stuck mid-run on the gate (unreliable, so releasing
    # it later produces no output), a second refine queued behind it; the stop
    # drain times out with both still outstanding
    gate = threading.Event()
    started = threading.Event()
    harness.asr.gate = gate
    harness.asr.started_event = started
    harness.asr.set_result_for_marker(
        7.0, ASRResult(text="UNRELIABLE", avg_logprob=-2.0, no_speech_prob=0.9)
    )
    harness.asr.set_result_for_marker(
        8.0, ASRResult(text="stale queued", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    pipeline._enqueue_refine(_segment(0, 7.0, t_start=0.0, t_end=1.0, final=True))
    assert started.wait(timeout=2.0)
    pipeline._enqueue_refine(_segment(1, 8.0, t_start=2.0, t_end=3.0, final=True))

    await pipeline._on_command(StopCmd())
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "stopped")
    with pipeline._jobs_lock:
        assert pipeline._refine_outstanding == 2  # drain timed out with both leaked

    # session 2 hard-resets the accounting: its stop never inherits the drain wait
    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")
    with pipeline._jobs_lock:
        assert pipeline._refine_outstanding == 0

    # release the stuck job; the worker then pops the stale queued refine and
    # must drop it (stale epoch). A fresh session-2 raw acts as a fence: once
    # its output lands, the worker has already worked past the stale job.
    gate.set()
    harness.asr.set_result_for_marker(
        9.0, ASRResult(text="fresco", avg_logprob=-0.1, no_speech_prob=0.05)
    )
    harness.llm.set_fast("fresco", "fresh")
    pipeline._enqueue_raw(_segment(5, 9.0, t_start=0.0, t_end=0.5, final=False))
    await _wait_until(
        lambda: any(e["en"] == "fresh" for e in harness.server.events_of_type("subtitle"))
    )
    await asyncio.sleep(0.05)  # would give a (wrong) stale broadcast time to land

    assert not any("stale" in e["it"] for e in harness.server.events_of_type("subtitle"))
    # the stale queued job was dropped without ever transcribing its audio
    assert not any(a.size and float(a[0]) == 8.0 for a, _ in harness.asr.calls)
    with pipeline._jobs_lock:
        # the stuck job's late completion did not unbalance the fresh counter
        assert pipeline._refine_outstanding == 0

    await pipeline._on_command(StopCmd())
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "stopped")


# ---------------------------------------------------------------------------
# shutdown
# ---------------------------------------------------------------------------


async def test_shutdown_stops_server_and_capture(tmp_path: Path) -> None:
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    await pipeline.shutdown()

    assert harness.server.stopped is True


async def test_shutdown_sets_shutting_down_flag_and_skips_the_drain(tmp_path: Path) -> None:
    """SIGTERM/SIGINT shutdown must not pay the STOP_DRAIN_TIMEOUT_SECONDS cost.

    Verified directly against ``_handle_capture_ended``'s ``_shutting_down``
    check rather than by timing a real stuck engine through ``shutdown()``
    end-to-end: a truly stuck inference job would also make the *pre-existing*,
    unrelated 10s pump/inference thread-join timeouts slow, which would confound
    a wall-clock assertion here with behavior this change did not touch.
    """
    harness = make_harness(tmp_path)
    pipeline = harness.pipeline
    await pipeline.start()
    await _ensure_engines(harness)

    await pipeline._on_command(StartCmd(kind="device", index=0))
    await _wait_until(lambda: harness.server.events_of_type("status")[-1]["state"] == "running")

    # an outstanding refine job that would never complete if actually drained
    harness.asr.gate = threading.Event()
    started = threading.Event()
    harness.asr.started_event = started
    pipeline._enqueue_refine(_segment(0, 8.0, t_start=0.0, t_end=1.0, final=True))
    assert started.wait(timeout=2.0)

    pipeline._shutting_down = True
    capture = harness.captures[0]
    await pipeline._handle_capture_ended(capture)

    # _handle_capture_ended returned promptly (never awaited _drain_refine_backlog)
    assert harness.server.events_of_type("status")[-1]["state"] == "stopped"
    with pipeline._jobs_lock:
        assert pipeline._refine_outstanding == 1  # still outstanding -- proves no drain happened

    harness.asr.gate.set()  # release the stuck job so its background thread can exit cleanly
