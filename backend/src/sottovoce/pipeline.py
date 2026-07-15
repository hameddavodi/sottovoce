"""Daemon lifecycle: wires capture -> VAD/segmenter -> inference -> WS broadcast (SPEC §4 WP9).

State machine: ``idle <-> downloading -> idle``, ``idle -> loading_models -> running
<-> stopped``, with ``error`` reachable non-fatally from anywhere (SPEC §4, §5).
Per Directive ruling: ``models_ready`` (hello/set_snapshot) reflects disk state
(``ModelManager.all_ready()``) only -- download_models moves ``downloading -> idle``
without ever constructing an engine; engine construction+warmup is deferred to the
first StartCmd or ``--wav-file`` auto-start (``loading_models -> running``), and is
idempotent across sessions (warm runs at most once per process). Every heavy/blocking
dependency (WS server, audio capture, ASR/LLM engines, VAD, model manager) is
injected via a factory callable with a production default, so tests can run the
whole pipeline in-process against fakes with no Metal, no models, no network, and
no real ffmpeg.

Thread topology (ADR-7):
  * event loop thread - owns the WS server, command dispatch, state transitions,
    the memory-guard task, and all broadcasting.
  * capture reader thread - owned by AudioCapture/FileCapture itself.
  * frame-pump thread (one per session) - drains ``capture.frames()``, drives the
    VAD-backed segmenter, and enqueues RAW/REFINE inference jobs.
  * inference thread (exactly one, for the process lifetime) - the sole owner of
    every ASR/LLM call, per ADR-7. Jobs arrive on a ``queue.PriorityQueue`` (RAW >
    REFINE > nothing else queued at those tiers); a CONTROL tier (memory-guard
    fallback switch) preempts both, and a SHUTDOWN sentinel drains the thread.

ADR-7 amendment (Directive-ruled, real-world starvation + latency fixes):
  * "aging": continuous hop-cadence RAW jobs during a long force-cut monologue
    permanently outrank REFINE under naive strict priority, so a REFINE job that
    has waited > REFINE_MAX_WAIT_SECONDS preempts the next RAW pop, throttled to
    at most one preemption between any two RAW jobs so a multi-job REFINE
    backlog interleaves with RAW instead of cascading (see
    ``_pop_overdue_refine_locked``/``_prepare_popped_job``).
  * "cooperative preemption": an aged-in REFINE still blocks the sole inference
    worker for its full 2-4 s generation, so the very RAW partials aging is
    meant to let through queue behind it and blow the raw-latency budget anyway
    (real-world e2e finding: raw latency 2.2-2.4 s vs a 1.5 s budget). The
    worker therefore drives the REFINE via ``LLMEngine.refine_steps``
    token-by-token and, every ``_REFINE_PREEMPT_TOKEN_INTERVAL`` tokens,
    services any pending RAW (run inline on this same thread) before resuming --
    so a queued RAW now waits only ~prefill + a few refine tokens. A CONTROL
    (fallback switch) or SHUTDOWN that arrives mid-refine abandons it cleanly
    (generator closed, nothing emitted for that seq -- its raw subtitle is
    already shown) and is serviced on the worker's next pop (see
    ``_drive_refine_with_preemption``/``_service_pending_preemptors``).
  * "split raw" (ADR-16): even with zero queue wait, one RAW's own sequential
    ASR + translate_fast cost is ~1.55 s on M4 -- over the 1.5 s budget -- so a
    RAW job broadcasts twice: the Italian transcript immediately after ASR
    (``en`` = the previous partial's translation for the seq, else ``""``),
    then the same seq again with fresh English after translate_fast. A newer
    queued RAW for the seq skips the older job's translate half -- but only
    once the seq has any English at all: the first translate per seq always
    completes, or continuous-speech supersession would defer it to segment
    end and bust the EN budget (see ``_run_raw``).
  * "grace window": a fresh (not-yet-overdue) REFINE that becomes the sole
    queued item starts immediately and, once running, cannot be preempted --
    real-world e2e finding: the very next RAW partial, enqueued moments later
    on the hop cadence, then blows its latency budget waiting behind it. Such a
    REFINE is held for a short grace window first, giving that RAW a chance to
    jump the queue (see ``_next_actionable_job``).
  * "stop-drain": session end (StopCmd, capture EOF, or a mid-session capture
    crash) broadcasts status ``stopped`` IMMEDIATELY, then drains any
    outstanding REFINE jobs for that session, bounded by
    STOP_DRAIN_TIMEOUT_SECONDS -- refined subtitles for the ended session
    trail in after ``stopped``, keyed by seq like any other subtitle.
    (v1.1.0 field finding: draining before the broadcast held state at
    "running" for up to ~17 s of queued LLM refines, during which every
    Start/Stop command was silently rejected -- "the buttons don't work".)
    RAW jobs are NOT dropped here -- real-world e2e finding: dropping them
    raced the segmenter's own EOF flush(), which enqueues a REFINE for the
    very segment whose last RAW partial might still be queued, producing a
    `refined` event with no prior `raw`. RAW is cheap and still generally
    outranks REFINE, so leaving it to drain naturally costs little. The drain
    aborts early when a new session takes over (epoch change); SIGTERM/SIGINT
    shutdown skips it entirely and stays fast (see
    ``_handle_capture_ended``/``shutdown``).
"""

import asyncio
import concurrent.futures
import contextlib
import enum
import itertools
import logging
import queue
import re
import threading
import time
import wave
from collections import deque
from collections.abc import Awaitable, Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from sottovoce.asr.dedup import dedup_overlap
from sottovoce.asr.engine import ASREngine, ASRResult
from sottovoce.audio.capture import AudioCapture, SystemAudioCapture
from sottovoce.audio.devices import find_audiotap as _default_find_audiotap
from sottovoce.audio.devices import find_ffmpeg as _default_find_ffmpeg
from sottovoce.audio.devices import list_audio_devices as _default_list_audio_devices
from sottovoce.audio.devices import system_audio_supported as _default_system_audio_supported
from sottovoce.config import (
    CONTEXT_SEGMENTS_DEGRADED,
    FRAME_SAMPLES,
    MEMORY_CHECK_SECONDS,
    REFINE_MAX_WAIT_SECONDS,
    REFINE_QUEUE_MAX,
    SAMPLE_RATE,
    STOP_DRAIN_TIMEOUT_SECONDS,
    Settings,
    glossary_path,
)
from sottovoce.events import AudioDevice, MemoryStatus, Subtitle
from sottovoce.events import SpeechSegment as SpeechSegmentEvent
from sottovoce.glossary import Glossary
from sottovoce.llm.contract import TranslationPair
from sottovoce.llm.engine import LLMEngine
from sottovoce.memory_guard import Level, MemoryGuard
from sottovoce.modelmgr.manager import ModelManager, ProgressCb
from sottovoce.server.protocol import (
    Command,
    DownloadModelsCmd,
    ListDevicesCmd,
    PingCmd,
    ReloadGlossaryCmd,
    StartCmd,
    StopCmd,
    download_progress_event,
    encode_event,
    error_event,
    status_event,
)
from sottovoce.server.ws import SubtitleServer
from sottovoce.vad.segmenter import SpeechSegmenter
from sottovoce.vad.silero import SileroVAD

logger = logging.getLogger(__name__)

_MIC_NAME_RE = re.compile(r"microphone", re.IGNORECASE)
_FRAME_DUR_S = FRAME_SAMPLES / SAMPLE_RATE
_FORCE_CUT_CONTINUITY_S = 2 * _FRAME_DUR_S

# ADR-7 cooperative-preemption amendment: while the inference worker drives an
# aged-in REFINE token-by-token, it polls for a pending RAW/CONTROL/SHUTDOWN job
# every this-many tokens and services it inline before resuming. Small enough
# that a queued RAW waits only ~prefill + a few refine tokens; large enough that
# the per-check queue peek stays negligible against per-token generation cost.
_REFINE_PREEMPT_TOKEN_INTERVAL = 4

CommandHandler = Callable[[Command], Awaitable[None]]


# ---------------------------------------------------------------------------
# structural types for injected dependencies (mypy --strict; concrete classes
# already satisfy these shapes, see module docstrings of the owning WPs)
# ---------------------------------------------------------------------------


class CaptureProtocol(Protocol):
    """Shared surface of ``AudioCapture`` and ``FileCapture`` (SPEC §4 FileCapture ruling)."""

    error: str | None

    def start(self) -> None: ...
    def frames(self) -> Iterator[NDArray[np.float32]]: ...
    def stop(self) -> None: ...
    @property
    def running(self) -> bool: ...


class ASREngineProtocol(Protocol):
    def warmup(self) -> None: ...
    def transcribe(
        self, audio: NDArray[np.float32], *, prev_text: str | None = None
    ) -> ASRResult: ...
    def is_reliable(self, r: ASRResult) -> bool: ...


class LLMEngineProtocol(Protocol):
    def warmup(self) -> None: ...
    def translate_fast(self, it_text: str, glossary: Glossary) -> str: ...
    def refine(self, it_text: str, glossary: Glossary) -> TranslationPair: ...
    def refine_steps(
        self, it_text: str, glossary: Glossary
    ) -> Generator[None, None, TranslationPair]: ...
    def push_context(self, pair: TranslationPair) -> None: ...
    def set_context_limit(self, n: int) -> None: ...
    def switch_to_fallback(self) -> None: ...
    @property
    def active_model(self) -> str: ...


class VADProtocol(Protocol):
    def __call__(self, frame: NDArray[np.float32]) -> float: ...
    def reset(self) -> None: ...


class SegmenterProtocol(Protocol):
    def push(self, frame: NDArray[np.float32], t: float) -> list[SpeechSegmentEvent]: ...
    def flush(self) -> list[SpeechSegmentEvent]: ...


class ServerProtocol(Protocol):
    async def start(self) -> int: ...
    async def stop(self) -> None: ...
    async def broadcast_json(self, payload: str) -> None: ...
    def set_snapshot(self, state: str, models_ready: bool, system_audio: bool) -> None: ...


class ModelManagerProtocol(Protocol):
    def status(self) -> dict[str, bool]: ...
    def all_ready(self) -> bool: ...
    def ensure_all(self, progress: ProgressCb) -> None: ...
    def local_path(self, name: str) -> Path: ...


class MemoryGuardProtocol(Protocol):
    def evaluate(self, rss_mb: int) -> Level: ...


def _default_server_factory(token: str, on_command: CommandHandler, port: int) -> ServerProtocol:
    return SubtitleServer(token, on_command, port=port)


def _default_glossary_factory() -> Glossary:
    return Glossary(glossary_path())


def _default_file_capture_factory(wav_path: Path, paced: bool) -> CaptureProtocol:
    return FileCapture(wav_path, paced=paced)


# ---------------------------------------------------------------------------
# FileCapture (SPEC §4 FileCapture ruling: lives here, not audio/ -- WP1 is closed)
# ---------------------------------------------------------------------------


class FileCapture:
    """Paces a 16 kHz mono 16-bit PCM WAV file out as float32 frames (debug/smoke, --wav-file).

    Mirrors ``AudioCapture``'s ``start()``/``frames()``/``stop()``/``error``/``running``
    surface so the pipeline can drive either capture source identically. ``paced``
    controls whether ``frames()`` sleeps to wall-clock cadence (real-time playback of
    the file) or yields as fast as possible (tests).
    """

    def __init__(self, wav_path: Path, *, paced: bool = True) -> None:
        self._wav_path = wav_path
        self._paced = paced
        self._running = False
        self._stop_requested = threading.Event()
        self._wave_file: wave.Wave_read | None = None
        self.error: str | None = None

    def start(self) -> None:
        self.error = None
        self._stop_requested.clear()
        try:
            # Deliberately not a `with` block: the file must stay open across
            # start()/frames()/stop(), not just this method.
            wave_file = wave.open(str(self._wav_path), "rb")  # noqa: SIM115
        except (OSError, wave.Error) as exc:
            self.error = f"failed to open wav file {self._wav_path}: {exc}"
            logger.error(self.error)
            return
        if (
            wave_file.getframerate() != SAMPLE_RATE
            or wave_file.getnchannels() != 1
            or wave_file.getsampwidth() != 2
        ):
            self.error = (
                f"wav file must be {SAMPLE_RATE} Hz mono 16-bit PCM, got "
                f"{wave_file.getframerate()} Hz, {wave_file.getnchannels()} ch, "
                f"{wave_file.getsampwidth() * 8}-bit"
            )
            logger.error(self.error)
            wave_file.close()
            return
        self._wave_file = wave_file
        self._running = True

    def frames(self) -> Iterator[NDArray[np.float32]]:
        wave_file = self._wave_file
        if wave_file is None:
            return
        start_time = time.monotonic()
        frame_index = 0
        try:
            while not self._stop_requested.is_set():
                raw = wave_file.readframes(FRAME_SAMPLES)
                if len(raw) < FRAME_SAMPLES * 2:
                    break
                pcm16 = np.frombuffer(raw, dtype=np.int16)
                frame: NDArray[np.float32] = (pcm16.astype(np.float32) / 32768.0).astype(
                    np.float32
                )
                if self._paced:
                    target = start_time + frame_index * (FRAME_SAMPLES / SAMPLE_RATE)
                    remaining = target - time.monotonic()
                    if remaining > 0:
                        time.sleep(remaining)
                frame_index += 1
                yield frame
        finally:
            self._running = False
            wave_file.close()

    def stop(self) -> None:
        self._stop_requested.set()
        self._running = False

    @property
    def running(self) -> bool:
        return self._running


# ---------------------------------------------------------------------------
# inference job model (ADR-7)
# ---------------------------------------------------------------------------


class _JobKind(enum.IntEnum):
    """Lower value = higher PriorityQueue precedence."""

    SHUTDOWN = 0
    CONTROL = 1
    RAW = 2
    REFINE = 3


@dataclass(frozen=True)
class _Job:
    kind: _JobKind
    job_id: int
    seq: int
    segment: SpeechSegmentEvent | None
    run: Callable[[], None] | None = None
    # Session epoch the job belongs to (RAW/REFINE only): the worker drops any
    # job whose epoch is stale, so an undrained leftover from a previous session
    # can never broadcast old audio text under a colliding fresh seq.
    epoch: int = 0


_QueueItem = tuple[int, int, _Job]


class Pipeline:
    """Owns the daemon's entire runtime lifecycle (SPEC §4 WP9)."""

    def __init__(
        self,
        settings: Settings,
        token: str,
        *,
        wav_file: Path | None = None,
        wav_file_paced: bool = True,
        server_factory: Callable[[str, CommandHandler, int], ServerProtocol] = (
            _default_server_factory
        ),
        capture_factory: Callable[[str, int], CaptureProtocol] = AudioCapture,
        system_capture_factory: Callable[[str], CaptureProtocol] = SystemAudioCapture,
        asr_factory: Callable[[str], ASREngineProtocol] = ASREngine,
        llm_factory: Callable[[str, str], LLMEngineProtocol] = LLMEngine,
        vad_factory: Callable[[Path], VADProtocol] = SileroVAD,
        manager_factory: Callable[[Path], ModelManagerProtocol] = ModelManager,
        glossary_factory: Callable[[], Glossary] = _default_glossary_factory,
        segmenter_factory: Callable[[VADProtocol], SegmenterProtocol] = SpeechSegmenter,
        file_capture_factory: Callable[[Path, bool], CaptureProtocol] = (
            _default_file_capture_factory
        ),
        find_ffmpeg_fn: Callable[[], str | None] = _default_find_ffmpeg,
        find_audiotap_fn: Callable[[], str | None] = _default_find_audiotap,
        system_audio_supported_fn: Callable[[], bool] = _default_system_audio_supported,
        list_audio_devices_fn: Callable[[str], list[AudioDevice]] = (
            _default_list_audio_devices
        ),
        memory_guard_factory: Callable[[], MemoryGuardProtocol] = MemoryGuard,
        rss_mb_fn: Callable[[], int] = MemoryGuard.rss_mb,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._wav_file = wav_file
        self._wav_file_paced = wav_file_paced

        self._capture_factory = capture_factory
        self._system_capture_factory = system_capture_factory
        self._asr_factory = asr_factory
        self._llm_factory = llm_factory
        self._vad_factory = vad_factory
        self._segmenter_factory = segmenter_factory
        self._file_capture_factory = file_capture_factory
        self._find_ffmpeg = find_ffmpeg_fn
        self._find_audiotap = find_audiotap_fn
        self._system_audio_supported = system_audio_supported_fn
        self._list_audio_devices = list_audio_devices_fn
        self._rss_mb_fn = rss_mb_fn
        self._clock_fn = clock_fn

        self._manager: ModelManagerProtocol = manager_factory(settings.models_dir)
        self._glossary = glossary_factory()
        self._memory_guard = memory_guard_factory()
        self._server: ServerProtocol = server_factory(token, self._on_command, settings.port)

        self._state = "idle"
        self._vad: VADProtocol | None = None
        self._asr: ASREngineProtocol | None = None
        self._llm: LLMEngineProtocol | None = None

        self._capture: CaptureProtocol | None = None
        self._pump_thread: threading.Thread | None = None
        self._shutting_down = False

        self._loop: asyncio.AbstractEventLoop | None = None
        self._memory_task: asyncio.Task[None] | None = None
        self._wav_task: asyncio.Task[None] | None = None
        # Serializes session start (StartCmd + --wav-file auto-start): both pass
        # the state guard before ~10 s of engine warmup completes, so without
        # this two concurrent starts would double-construct engines (ADR-7) and
        # leak a capture. Re-check state after acquiring.
        self._start_lock = asyncio.Lock()

        self._queue: queue.PriorityQueue[_QueueItem] = queue.PriorityQueue()
        self._job_ids = itertools.count()
        # Bumped on every session start; RAW/REFINE jobs are tagged with it so a
        # stale job left queued by a previous (e.g. drain-timed-out) session is
        # dropped by the worker instead of running under a colliding fresh seq.
        self._session_epoch = 0
        self._jobs_lock = threading.Lock()
        self._invalidated: set[int] = set()
        self._pending_raw_by_seq: dict[int, int] = {}
        # REFINE bookkeeping (ADR-7 aging amendment): _refine_queue_order is the
        # FIFO of currently-queued job_ids; _refine_jobs/_refine_enqueued_at let
        # the worker pull the oldest one out of the PriorityQueue's heap early
        # (by job_id, invalidating its original heap entry) when it's overdue,
        # since PriorityQueue itself supports no targeted peek/removal.
        # _refine_outstanding counts every REFINE job from enqueue until it is
        # either processed or abandoned (cap-dropped) -- used by the stop-drain.
        self._refine_queue_order: deque[int] = deque()
        self._refine_jobs: dict[int, _Job] = {}
        self._refine_enqueued_at: dict[int, float] = {}
        self._refine_outstanding = 0
        # Real-world e2e finding: with REFINE_QUEUE_MAX overdue refines all
        # backed up at once, unthrottled aging drains them back-to-back on
        # consecutive RAW pops (each re-check finds the *next* one already
        # overdue too), starving RAW long enough to blow the raw-latency
        # budget. Forcing exactly one RAW job through between any two
        # aging-preemptions interleaves them instead of cascading -- see
        # _worker_loop.
        self._skip_next_aging_check = False
        self._inference_thread: threading.Thread | None = None

        self._prev_final_it_text: str | None = None
        # Force-cut continuation dedup (see _continuation_anchor): the boundary
        # (which previous seq a seq continues, by timestamp) is recorded at
        # enqueue time on the pump thread -- order-independent of the inference
        # thread's RAW>REFINE reordering -- while the anchor TEXT is resolved
        # lazily at dedup time from the best-available final Italian per seq
        # (refined if that seq's REFINE finished, else its latest ASR text).
        self._continuation_prev_seq: dict[int, int] = {}
        self._seq_latest_it: dict[int, str] = {}
        self._pump_prev_segment_end: tuple[int, float] | None = None
        # ADR-16 split raw: last successfully translated English per seq, carried
        # forward into the immediate (post-ASR, pre-translate) broadcast of the
        # next partial for that seq. Written/read on the inference thread only;
        # cleared at session start (no jobs can be running then) and dropped
        # per-seq once that seq's refine lands (refined is terminal per seq).
        self._last_raw_en_by_seq: dict[int, str] = {}

        self._context_degrade_applied = False
        self._model_degrade_applied = False

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> int:
        """Start the inference thread + WS server; return the bound port."""
        self._loop = asyncio.get_running_loop()
        self._inference_thread = threading.Thread(
            target=self._worker_loop, name="Pipeline-inference", daemon=True
        )
        self._inference_thread.start()
        port = await self._server.start()
        self._server.set_snapshot(
            self._state, self._manager.all_ready(), self._system_audio_supported()
        )
        self._memory_task = asyncio.create_task(self._memory_guard_loop())
        if self._wav_file is not None:
            self._wav_task = asyncio.create_task(self._auto_start_wav_file())
        return port

    async def shutdown(self) -> None:
        """Graceful shutdown: stop capture, drain the inference thread, stop the server.

        Deliberately skips the session-end REFINE backlog drain (see
        ``_handle_capture_ended``): SIGTERM/SIGINT shutdown must stay fast,
        bounded only by the existing thread-join timeouts, not
        ``STOP_DRAIN_TIMEOUT_SECONDS``. Setting ``_shutting_down`` before
        ``capture.stop()`` is what suppresses the drain -- the frame-pump
        thread's own ``finally`` block still fires (same code path as a normal
        stop) and still schedules ``_handle_capture_ended``, which checks this
        flag.
        """
        self._shutting_down = True
        for task in (self._memory_task, self._wav_task):
            if task is None:
                continue
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                # An already-failed task re-raises here; log and press on so a
                # crashed background task can't abort capture/server teardown.
                logger.exception("background task raised during shutdown")
        capture = self._capture
        if capture is not None:
            await asyncio.to_thread(capture.stop)
        if self._pump_thread is not None:
            await asyncio.to_thread(self._pump_thread.join, 10.0)
            self._pump_thread = None
        await asyncio.to_thread(self._stop_inference_thread)
        await self._server.stop()

    # -- command dispatch -----------------------------------------------------

    async def _on_command(self, cmd: Command) -> None:
        try:
            match cmd:
                case StartCmd():
                    await self._handle_start(cmd)
                case StopCmd():
                    await self._handle_stop()
                case ListDevicesCmd():
                    await self._handle_list_devices()
                case DownloadModelsCmd():
                    await self._handle_download_models()
                case ReloadGlossaryCmd():
                    self._glossary.reload()
                case PingCmd():
                    pass  # SubtitleServer answers ping internally; never forwarded here
        except Exception:
            logger.exception("unexpected error handling command %r", cmd)
            await self._broadcast(error_event("internal", "unexpected internal error"))
            await self._set_state("error")

    async def _handle_start(self, cmd: StartCmd) -> None:
        async with self._start_lock:
            if self._state == "running":
                logger.debug("start command ignored: a session is already running")
                return
            if not self._manager.all_ready():
                await self._broadcast(error_event("internal", "models not ready"))
                return
            if cmd.kind == "system":
                # ADR-17: native system audio skips ffmpeg entirely; gate on
                # macOS >= 14.4 + helper presence *before* loading_models so a
                # gating failure leaves the state machine idle.
                if not self._system_audio_supported():
                    await self._broadcast(
                        error_event(
                            "system_audio_unavailable",
                            "System-audio capture needs macOS 14.4+ and the bundled "
                            "sottovoce-audiotap helper",
                        )
                    )
                    return
                if not await self._ensure_engines_ready():
                    return  # _ensure_engines_ready already broadcast an error event
                helper = self._find_audiotap()
                assert helper is not None  # guaranteed by _system_audio_supported()
                await self._start_session(self._system_capture_factory(helper))
                return
            ffmpeg = self._find_ffmpeg()
            if ffmpeg is None:
                await self._broadcast(error_event("ffmpeg_missing", "ffmpeg was not found"))
                return
            if not await self._ensure_engines_ready():
                return  # _ensure_engines_ready already broadcast an error event
            if cmd.kind == "mic":
                device_index = await asyncio.to_thread(self._resolve_mic_device, ffmpeg)
            else:
                assert cmd.index is not None
                device_index = cmd.index
            capture = self._capture_factory(ffmpeg, device_index)
            await self._start_session(capture)

    def _resolve_mic_device(self, ffmpeg: str) -> int:
        for device in self._list_audio_devices(ffmpeg):
            if _MIC_NAME_RE.search(device.name):
                return device.index
        return 0

    async def _handle_stop(self) -> None:
        if self._state != "running":
            return
        capture = self._capture
        if capture is not None:
            await asyncio.to_thread(capture.stop)

    async def _handle_list_devices(self) -> None:
        ffmpeg = self._find_ffmpeg()
        if ffmpeg is None:
            await self._broadcast(error_event("ffmpeg_missing", "ffmpeg was not found"))
            return
        devices = await asyncio.to_thread(self._list_audio_devices, ffmpeg)
        await self._broadcast(encode_event(devices))

    async def _handle_download_models(self) -> None:
        if self._state in ("downloading", "loading_models"):
            return
        if self._manager.all_ready():
            return  # models_ready is disk-derived (see _set_state) -- nothing to do
        await self._set_state("downloading")
        try:
            await asyncio.to_thread(self._manager.ensure_all, self._download_progress_cb)
        except Exception as exc:
            logger.exception("model download failed")
            await self._broadcast(error_event("model_download_failed", str(exc)))
            await self._set_state("idle")
            return
        # Directive ruling: download_models does NOT warm engines -- the first
        # StartCmd (or --wav-file auto-start) does that lazily. This transition's
        # snapshot already reports models_ready=true (disk state), even though no
        # engine has been constructed yet.
        await self._set_state("idle")

    def _download_progress_cb(self, name: str, done: int, total: int) -> None:
        pct = round(done / total * 100, 1) if total > 0 else 0.0
        self._broadcast_threadsafe(download_progress_event(name, pct, done, total))

    async def _ensure_engines_ready(self) -> bool:
        """Lazily construct + warm ASR/LLM/VAD on first use; idempotent.

        Directive ruling: engine construction+warmup is deferred from
        download_models to the first StartCmd (or --wav-file auto-start), since
        models_ready (hello/set_snapshot) now reflects disk state only, not
        engine-load state. A second/later call is a no-op returning True
        immediately -- warm runs exactly once across the process lifetime.

        Runs via ``asyncio.to_thread`` rather than a dedicated inference-thread
        CONTROL job, but still respects the ADR-7 one-MLX-thread invariant: this
        can only ever execute once, and strictly *before* any RAW/REFINE/CONTROL
        job that touches ASR/LLM can exist -- ``_run_raw``/``_run_refine``/
        ``_run_switch_to_fallback`` all guard on ``self._asr``/``self._llm``
        being non-None, and no session (hence no segment, hence no job) exists
        before the first call here succeeds. So there is never a moment where
        this construction races a real inference-thread MLX call.
        """
        if self._asr is not None and self._llm is not None and self._vad is not None:
            return True
        await self._set_state("loading_models")
        try:
            await asyncio.to_thread(self._construct_and_warm_engines)
        except Exception as exc:
            logger.exception("engine loading failed")
            await self._broadcast(error_event("model_download_failed", str(exc)))
            await self._set_state("idle")
            return False
        return True

    def _construct_and_warm_engines(self) -> None:
        vad = self._vad_factory(self._manager.local_path("vad"))
        asr = self._asr_factory(str(self._manager.local_path("asr")))
        llm = self._llm_factory(
            str(self._manager.local_path("llm")), str(self._manager.local_path("llm_fallback"))
        )
        asr.warmup()
        llm.warmup()
        self._vad = vad
        self._asr = asr
        self._llm = llm

    # -- session (capture + segmenter frame pump) -----------------------------

    async def _start_session(self, capture: CaptureProtocol) -> None:
        capture.start()
        if capture.error is not None:
            await self._broadcast(error_event("capture_failed", capture.error))
            # Leave the state machine idle, not stuck on the loading_models set
            # by _ensure_engines_ready on a first-ever start (else clients hang
            # and download_models refuses to run).
            await self._set_state("idle")
            return
        assert self._vad is not None
        self._vad.reset()
        segmenter = self._segmenter_factory(self._vad)
        # Hard-reset per-session job bookkeeping so a previous session's stuck
        # accounting (e.g. after a drain timeout left _refine_outstanding > 0)
        # can never make this session's stop wait the full drain, and no stale
        # queued job survives to run under this session (checked via epoch).
        with self._jobs_lock:
            self._session_epoch += 1
            self._pending_raw_by_seq.clear()
            self._invalidated.clear()
            self._refine_queue_order.clear()
            self._refine_jobs.clear()
            self._refine_enqueued_at.clear()
            self._refine_outstanding = 0
            self._skip_next_aging_check = False
            self._continuation_prev_seq.clear()
        self._seq_latest_it.clear()
        self._pump_prev_segment_end = None
        self._last_raw_en_by_seq.clear()
        self._prev_final_it_text = None
        self._capture = capture
        self._pump_thread = threading.Thread(
            target=self._frame_pump_loop,
            args=(capture, segmenter),
            name="Pipeline-framepump",
            daemon=True,
        )
        self._pump_thread.start()
        await self._set_state("running")

    async def _auto_start_wav_file(self) -> None:
        assert self._wav_file is not None
        async with self._start_lock:
            if self._state == "running":
                logger.debug("wav-file auto-start ignored: a session is already running")
                return
            if not self._manager.all_ready():
                message = "--wav-file requires all models to already be downloaded"
                logger.error(message)
                await self._broadcast(error_event("model_download_failed", message))
                return
            if not await self._ensure_engines_ready():
                return  # _ensure_engines_ready already broadcast an error event
            capture = self._file_capture_factory(self._wav_file, self._wav_file_paced)
            await self._start_session(capture)

    def _frame_pump_loop(self, capture: CaptureProtocol, segmenter: SegmenterProtocol) -> None:
        frames_consumed = 0
        try:
            for frame in capture.frames():
                t = frames_consumed * FRAME_SAMPLES / SAMPLE_RATE
                frames_consumed += 1
                for segment in segmenter.push(frame, t):
                    self._route_segment(segment)
        except Exception:
            logger.exception("frame pump thread crashed")
        finally:
            for segment in segmenter.flush():
                self._route_segment(segment)
            self._capture = None
            self._on_capture_ended_threadsafe(capture)

    def _route_segment(self, segment: SpeechSegmentEvent) -> None:
        self._record_continuation_boundary(segment)
        if segment.final:
            self._enqueue_refine(segment)
        else:
            self._enqueue_raw(segment)

    def _record_continuation_boundary(self, segment: SpeechSegmentEvent) -> None:
        """Pump thread: record, at enqueue time, whether ``segment.seq`` is a
        force-cut continuation of the previous seq (its start within 2 frame
        durations of that seq's end -- the segmenter sets them equal on a
        force-cut). Recorded in routed (timestamp) order, so it is immune to the
        inference thread's RAW>REFINE reordering that made the old end-of-REFINE
        detection miss continuations when RAW(N+1) ran before REFINE(N)."""
        prev = self._pump_prev_segment_end
        if prev is not None:
            prev_seq, prev_t_end = prev
            if segment.seq != prev_seq and abs(segment.t_start - prev_t_end) <= (
                _FORCE_CUT_CONTINUITY_S
            ):
                with self._jobs_lock:
                    self._continuation_prev_seq[segment.seq] = prev_seq
        self._pump_prev_segment_end = (segment.seq, segment.t_end)

    def _on_capture_ended_threadsafe(self, capture: CaptureProtocol) -> None:
        loop = self._loop
        if loop is None:
            return
        fut = asyncio.run_coroutine_threadsafe(self._handle_capture_ended(capture), loop)
        fut.add_done_callback(self._log_future_exception)

    async def _handle_capture_ended(self, capture: CaptureProtocol) -> None:
        if capture.error is not None:
            await self._broadcast(error_event("capture_failed", capture.error))
        if self._state == "running":
            # ``stopped`` broadcasts the moment capture ends: capture is
            # already dead here, and holding state at "running" through the
            # drain below (up to ~17 s of queued LLM refines) made the UI
            # silently reject every Start/Stop command for that window
            # (v1.1.0 field finding). Refined subtitles for the ended session
            # trail in after ``stopped`` -- same accepted Directive class as
            # the stray late RAW.
            await self._set_state("stopped")
            if not self._shutting_down:
                # Session end (StopCmd, capture EOF, or a mid-session capture
                # crash -- all three funnel through here): the segmenter's own
                # flush() already enqueued any trailing FINAL/REFINE job before
                # this coroutine was scheduled (frame-pump's `finally` block
                # runs synchronously, before the threadsafe callback fires), so
                # draining just means waiting for the inference thread to work
                # through whatever REFINE jobs are still outstanding for this
                # session, keeping their delivery observable and bounded.
                #
                # Deliberately does NOT also drop pending RAW jobs here (an
                # earlier version did, reasoning "their value is gone" --
                # real-world e2e finding: that raced flush()'s own trailing
                # FINAL, which closes and enqueues a REFINE for the very same
                # still-open segment whose last RAW partial might still be
                # sitting unprocessed in queue. Dropping it let `refined`
                # reach the client with no prior `raw` for that seq. RAW
                # processing is cheap, so leaving it to drain naturally (it
                # still generally outranks REFINE) costs little; on the rare
                # chance it's still unprocessed when this drain completes, it
                # is simply abandoned like any other queued work at shutdown
                # -- a stray late RAW after `stopped` is accepted (Directive).
                await self._drain_refine_backlog()

    # -- state / broadcasting --------------------------------------------------

    async def _set_state(self, state: str) -> None:
        self._state = state
        self._server.set_snapshot(
            state, self._manager.all_ready(), self._system_audio_supported()
        )
        await self._broadcast(status_event(state))

    async def _broadcast(self, payload: str) -> None:
        await self._server.broadcast_json(payload)

    def _broadcast_threadsafe(self, payload: str) -> None:
        loop = self._loop
        if loop is None:
            return
        fut = asyncio.run_coroutine_threadsafe(self._server.broadcast_json(payload), loop)
        fut.add_done_callback(self._log_future_exception)

    def _mark_refine_done_threadsafe(self, epoch: int) -> None:
        """Decrement ``_refine_outstanding`` via the event loop, not directly.

        This must NOT just take ``self._jobs_lock`` and decrement here on the
        inference thread: ``_drain_refine_backlog`` polls the counter from the
        event loop, and a REFINE job's subtitle broadcast is *also* only
        scheduled (fire-and-forget, via ``_broadcast_threadsafe``) rather than
        awaited to completion. If the counter hit zero directly on this thread,
        the drain could observe "no refine jobs outstanding" and return before
        the loop has actually gotten around to running the still-queued
        broadcast callback for this job's subtitle -- letting session teardown
        outrun the delivery it exists to wait for. Scheduling the decrement through the
        loop too (submitted strictly after the broadcast, from this same
        thread) relies on ``call_soon_threadsafe``'s FIFO ordering to
        guarantee the broadcast is always applied first.

        ``epoch`` is the finished job's session epoch: a decrement that lands
        after a newer session already hard-reset the counter (a drain-timed-out
        job finally completing mid-next-session) must be skipped, or the fresh
        counter would go negative and every later stop would drain-timeout.
        """
        loop = self._loop
        if loop is None:
            with self._jobs_lock:
                if epoch == self._session_epoch:
                    self._refine_outstanding -= 1
            return
        fut = asyncio.run_coroutine_threadsafe(self._mark_refine_done(epoch), loop)
        fut.add_done_callback(self._log_future_exception)

    async def _mark_refine_done(self, epoch: int) -> None:
        with self._jobs_lock:
            if epoch == self._session_epoch:
                self._refine_outstanding -= 1

    @staticmethod
    def _log_future_exception(fut: "concurrent.futures.Future[Any]") -> None:
        if fut.cancelled():
            return
        exc = fut.exception()
        if exc is not None:
            logger.error("scheduled coroutine failed: %s", exc)

    # -- memory guard (ADR-13) -------------------------------------------------

    async def _memory_guard_loop(self) -> None:
        while True:
            await asyncio.sleep(MEMORY_CHECK_SECONDS)
            try:
                await self._memory_guard_iteration()
            except Exception:
                # One bad iteration (e.g. a psutil hiccup) must not silently end
                # RSS monitoring for the rest of the process lifetime.
                logger.exception("memory guard iteration failed")

    async def _memory_guard_iteration(self) -> None:
        rss = self._rss_mb_fn()
        level = self._memory_guard.evaluate(rss)
        await self._broadcast(encode_event(MemoryStatus(rss_mb=rss, level=level.value)))
        if level is Level.DEGRADED_CONTEXT and not self._context_degrade_applied:
            self._context_degrade_applied = True
            logger.warning("RSS %d MB reached the soft threshold; shrinking LLM context", rss)
            if self._llm is not None:
                # Called directly here (event loop thread), not via a CONTROL job:
                # safe only because CPython's GIL makes the deque ops inside
                # set_context_limit atomic w.r.t. a concurrent refine() read on the
                # inference thread (project pins 3.12); a free-threaded build would
                # need this routed through a CONTROL job like switch_to_fallback below.
                self._llm.set_context_limit(CONTEXT_SEGMENTS_DEGRADED)
        if level is Level.DEGRADED_MODEL and not self._model_degrade_applied:
            self._model_degrade_applied = True
            logger.warning("RSS %d MB reached the hard threshold; switching LLM fallback", rss)
            self._submit_control_job(self._run_switch_to_fallback)

    def _run_switch_to_fallback(self) -> None:
        if self._llm is None:
            return
        try:
            self._llm.switch_to_fallback()
        except Exception:
            logger.exception("switch_to_fallback failed")
            self._broadcast_threadsafe(
                error_event(
                    "internal",
                    "fallback model load failed; continuing with the primary translation model",
                )
            )

    # -- inference thread (ADR-7) -----------------------------------------------

    def _next_job_id(self) -> int:
        return next(self._job_ids)

    def _enqueue_raw(self, segment: SpeechSegmentEvent) -> None:
        job_id = self._next_job_id()
        with self._jobs_lock:
            job = _Job(
                kind=_JobKind.RAW,
                job_id=job_id,
                seq=segment.seq,
                segment=segment,
                epoch=self._session_epoch,
            )
            superseded = self._pending_raw_by_seq.get(segment.seq)
            if superseded is not None:
                self._invalidated.add(superseded)
            self._pending_raw_by_seq[segment.seq] = job_id
        self._queue.put((_JobKind.RAW.value, job_id, job))

    def _enqueue_refine(self, segment: SpeechSegmentEvent) -> None:
        job_id = self._next_job_id()
        with self._jobs_lock:
            job = _Job(
                kind=_JobKind.REFINE,
                job_id=job_id,
                seq=segment.seq,
                segment=segment,
                epoch=self._session_epoch,
            )
            self._refine_queue_order.append(job_id)
            self._refine_jobs[job_id] = job
            self._refine_enqueued_at[job_id] = self._clock_fn()
            self._refine_outstanding += 1
            while len(self._refine_queue_order) > REFINE_QUEUE_MAX:
                dropped_id = self._refine_queue_order.popleft()
                dropped_job = self._refine_jobs.pop(dropped_id, None)
                self._refine_enqueued_at.pop(dropped_id, None)
                self._invalidated.add(dropped_id)
                self._refine_outstanding -= 1
                logger.warning(
                    "REFINE backlog exceeded cap=%d; dropping oldest queued job (seq=%d)",
                    REFINE_QUEUE_MAX,
                    dropped_job.seq if dropped_job is not None else -1,
                )
        self._queue.put((_JobKind.REFINE.value, job_id, job))

    def _pop_overdue_refine_locked(self) -> "_Job | None":
        """Must be called while holding ``self._jobs_lock``.

        ADR-7 aging amendment: returns and removes bookkeeping for the oldest
        queued REFINE job if it has been waiting >= REFINE_MAX_WAIT_SECONDS,
        else ``None``. ``queue.PriorityQueue`` supports no targeted removal, so
        the job's *original* heap entry is left in ``self._queue``; its
        ``job_id`` is added to ``_invalidated`` so that entry is silently
        skipped whenever the worker eventually pops it there.

        An overdue REFINE whose seq still has a pending RAW is NOT aged in: the
        raw would then broadcast after its seq's terminal refined (SPEC §5).
        That RAW generally pops next anyway (RAW outranks REFINE), after which
        the still-overdue REFINE ages in normally.
        """
        if not self._refine_queue_order:
            return None
        oldest_job_id = self._refine_queue_order[0]
        enqueued_at = self._refine_enqueued_at.get(oldest_job_id)
        if enqueued_at is None or self._clock_fn() - enqueued_at < REFINE_MAX_WAIT_SECONDS:
            return None
        oldest_job = self._refine_jobs.get(oldest_job_id)
        if oldest_job is not None and oldest_job.seq in self._pending_raw_by_seq:
            return None
        self._refine_queue_order.popleft()
        self._refine_enqueued_at.pop(oldest_job_id, None)
        job = self._refine_jobs.pop(oldest_job_id, None)
        self._invalidated.add(oldest_job_id)
        return job

    def _submit_control_job(self, run: Callable[[], None]) -> None:
        job_id = self._next_job_id()
        job = _Job(kind=_JobKind.CONTROL, job_id=job_id, seq=-1, segment=None, run=run)
        self._queue.put((_JobKind.CONTROL.value, job_id, job))

    def _stop_inference_thread(self) -> None:
        if self._inference_thread is None:
            return
        job_id = self._next_job_id()
        sentinel = _Job(kind=_JobKind.SHUTDOWN, job_id=job_id, seq=-1, segment=None)
        self._queue.put((_JobKind.SHUTDOWN.value, job_id, sentinel))
        self._inference_thread.join(timeout=10.0)
        self._inference_thread = None

    async def _drain_refine_backlog(self) -> None:
        """Wait for the ended session's outstanding REFINE jobs to finish,
        bounded by STOP_DRAIN_TIMEOUT_SECONDS (SPEC ADR-7 amendment: session
        end must keep trailing FINAL transcription/refine delivery observable
        and bounded, but must not hang forever on a stuck engine). Runs after
        ``stopped`` has already broadcast; aborts early when a new session
        takes over (epoch change) -- the counter then tracks the NEW session's
        jobs, which are that session's own stop-drain's business."""
        deadline = time.monotonic() + STOP_DRAIN_TIMEOUT_SECONDS
        with self._jobs_lock:
            entry_epoch = self._session_epoch
        while True:
            with self._jobs_lock:
                remaining = self._refine_outstanding
                epoch = self._session_epoch
            if remaining == 0 or epoch != entry_epoch:
                return
            if time.monotonic() >= deadline:
                logger.warning(
                    "stop drain timed out after %.1fs with %d refine job(s) still outstanding",
                    STOP_DRAIN_TIMEOUT_SECONDS,
                    remaining,
                )
                return
            await asyncio.sleep(0.02)

    def _prepare_popped_job(self, job: "_Job") -> "_Job | None":
        """Bookkeeping for a job just popped off ``self._queue``.

        Returns ``None`` if the job was invalidated (caller should pop again).
        Otherwise returns the job to actually run -- which may differ from the
        input if an overdue REFINE preempted a RAW job here (ADR-7 aging
        amendment).
        """
        job_id = job.job_id
        with self._jobs_lock:
            if job_id in self._invalidated:
                self._invalidated.discard(job_id)
                return None
            if job.kind in (_JobKind.RAW, _JobKind.REFINE) and job.epoch != self._session_epoch:
                # Stale leftover from a previous session (its bookkeeping was
                # hard-reset at session start): drop without running.
                return None
            if job.kind is _JobKind.REFINE:
                self._refine_enqueued_at.pop(job_id, None)
                self._refine_jobs.pop(job_id, None)
                with contextlib.suppress(ValueError):
                    self._refine_queue_order.remove(job_id)
                return job
            if job.kind is _JobKind.RAW:
                # ADR-7 aging amendment: an overdue REFINE preempts the RAW job
                # we just popped -- put the RAW back (still "pending" for
                # supersede purposes, so a fresher partial for the same seq can
                # still invalidate it) and process the REFINE now. Throttled to
                # at most one preemption between any two RAW jobs (see
                # _skip_next_aging_check) so a backlog of several overdue
                # REFINEs interleaves with RAW instead of draining as an
                # uninterrupted cascade that starves raw latency.
                if self._skip_next_aging_check:
                    self._skip_next_aging_check = False
                    overdue = None
                else:
                    overdue = self._pop_overdue_refine_locked()
                if overdue is not None:
                    self._queue.put((_JobKind.RAW.value, job_id, job))
                    self._skip_next_aging_check = True
                    return overdue
                if self._pending_raw_by_seq.get(job.seq) == job_id:
                    del self._pending_raw_by_seq[job.seq]
                return job
            return job  # CONTROL

    def _next_actionable_job(self) -> "_Job | None":
        """Blocks until a job is ready to actually run; ``None`` means SHUTDOWN.

        A grace-window variant of this (holding a freshly-idle-popped REFINE
        for a short pause to let the next RAW partial jump the queue first)
        was tried and measured against real models -- net effect was *worse*
        raw-tier latency, not better: the fixed pause taxes every naturally
        popped REFINE even on the (common) occasions nothing arrives to rescue
        it, pushing that REFINE's own finish time later and so delaying
        whatever RAW arrives *during* its real run even further. Reverted;
        see ``_prepare_popped_job`` for what aging alone still guarantees.
        """
        _, _, job = self._queue.get()
        while True:
            if job.kind is _JobKind.SHUTDOWN:
                return None
            prepared = self._prepare_popped_job(job)
            if prepared is not None:
                return prepared
            _, _, job = self._queue.get()

    def _worker_loop(self) -> None:
        while True:
            job = self._next_actionable_job()
            if job is None:
                return
            try:
                if job.kind is _JobKind.CONTROL:
                    assert job.run is not None
                    job.run()
                elif job.kind is _JobKind.RAW:
                    self._run_raw(job)
                else:
                    self._run_refine(job)
            except Exception:
                logger.exception(
                    "inference job failed (kind=%s seq=%d)", job.kind.name, job.seq
                )
            finally:
                if job.kind is _JobKind.REFINE:
                    self._mark_refine_done_threadsafe(job.epoch)

    def _continuation_anchor(self, segment: SpeechSegmentEvent) -> str | None:
        """Best-effort force-cut continuation anchor for ``segment.seq``.

        The boundary (which seq this one continues, if any) was recorded at
        enqueue time on the pump thread (``_record_continuation_boundary``);
        the anchor TEXT is resolved lazily here, at dedup time, to the best
        final Italian known for that previous seq right now -- its refined
        text if the REFINE already landed, else its latest ASR transcript.
        Resolving lazily (never caching a miss) keeps dedup working in the
        common force-cut ordering where RAW(N+1) is processed before REFINE(N)
        completes (RAW outranks REFINE on the inference queue).
        """
        with self._jobs_lock:
            prev_seq = self._continuation_prev_seq.get(segment.seq)
        if prev_seq is None:
            return None
        return self._seq_latest_it.get(prev_seq)

    def _dedup_text(self, segment: SpeechSegmentEvent, text: str) -> str:
        anchor = self._continuation_anchor(segment)
        if anchor is None:
            return text.strip()
        return dedup_overlap(anchor, text)

    def _run_raw(self, job: _Job) -> None:
        """One RAW job = two sequential halves on this thread (ADR-16 split raw).

        The pinned models make an all-inclusive raw budget physically
        unreachable (measured M4 floor: whisper's ~1.1 s fixed 30s-window
        encoder + ~0.5 s minimum fast-translate = ~1.55 s > 1.5 s), so the
        transcript is broadcast the moment ASR completes -- ``en`` carries the
        previous partial's translation for this seq if one exists, else ``""``
        -- and the same seq is re-broadcast with fresh English after
        ``translate_fast``. Raw repeats per seq are protocol-legal (§5: UI
        replaces by seq). If a newer RAW for this seq was enqueued meanwhile
        AND the seq already has some English, the translate half is skipped
        (the newer job will emit better text); if the seq has NO English yet
        it translates anyway -- measured e2e finding: hops (0.5 s) outpace a
        partial's ~1.2 s processing, so during continuous speech every partial
        is superseded mid-run and an unconditional skip would defer the seq's
        first English to segment end (~2.4-2.5 s, busting the 2.2 s EN budget).
        """
        segment = job.segment
        assert segment is not None
        if self._asr is None or self._llm is None:
            return
        result = self._asr.transcribe(segment.audio, prev_text=self._prev_final_it_text)
        if not self._asr.is_reliable(result):
            return
        it_text = self._dedup_text(segment, result.text)
        if not it_text:
            return
        self._seq_latest_it[segment.seq] = it_text
        carried_en = self._last_raw_en_by_seq.get(segment.seq, "")
        self._broadcast_threadsafe(encode_event(self._raw_subtitle(segment, it_text, carried_en)))
        with self._jobs_lock:
            # our own entry was removed when this job was popped, so any entry
            # now present for this seq means a newer RAW superseded us mid-run.
            superseded = segment.seq in self._pending_raw_by_seq
        if superseded and carried_en:
            return  # seq already shows English; the newer job will refresh it
        en_text = self._llm.translate_fast(it_text, self._glossary)
        self._last_raw_en_by_seq[segment.seq] = en_text
        self._broadcast_threadsafe(encode_event(self._raw_subtitle(segment, it_text, en_text)))

    @staticmethod
    def _raw_subtitle(segment: SpeechSegmentEvent, it_text: str, en_text: str) -> Subtitle:
        return Subtitle(
            seq=segment.seq,
            tier="raw",
            it=it_text,
            en=en_text,
            t_start=segment.t_start,
            t_end=segment.t_end,
            speaker_energy=segment.energy,
        )

    def _run_refine(self, job: _Job) -> None:
        segment = job.segment
        assert segment is not None
        if self._asr is None or self._llm is None:
            return
        result = self._asr.transcribe(segment.audio, prev_text=self._prev_final_it_text)
        if not self._asr.is_reliable(result):
            return
        it_text = self._dedup_text(segment, result.text)
        if not it_text:
            return
        self._seq_latest_it[segment.seq] = it_text
        pair = self._drive_refine_with_preemption(it_text)
        if pair is None:
            return  # abandoned mid-generation (SHUTDOWN or fallback-switch CONTROL)
        subtitle = Subtitle(
            seq=segment.seq,
            tier="refined",
            it=pair.it,
            en=pair.en,
            t_start=segment.t_start,
            t_end=segment.t_end,
            speaker_energy=segment.energy,
        )
        self._broadcast_threadsafe(encode_event(subtitle))
        self._llm.push_context(pair)
        self._last_raw_en_by_seq.pop(segment.seq, None)  # refined is terminal per seq (ADR-16)
        self._seq_latest_it[segment.seq] = pair.it
        self._prev_final_it_text = pair.it

    def _drive_refine_with_preemption(self, it_text: str) -> TranslationPair | None:
        """Drive ``LLMEngine.refine_steps`` token-by-token, servicing any pending
        higher-priority job between tokens (ADR-7 cooperative-preemption amendment).

        Returns the refined ``TranslationPair``, or ``None`` if the refine was
        abandoned because a SHUTDOWN sentinel or a CONTROL (fallback-switch) job
        became pending mid-generation. In the abandoned case nothing is emitted
        for this seq (its raw subtitle is already displayed) and the pending job
        is left on the queue for the worker loop to handle on its next pop.
        """
        assert self._llm is not None
        gen = self._llm.refine_steps(it_text, self._glossary)
        tokens_since_check = 0
        try:
            while True:
                try:
                    next(gen)
                except StopIteration as stop:
                    return cast("TranslationPair", stop.value)
                tokens_since_check += 1
                if tokens_since_check >= _REFINE_PREEMPT_TOKEN_INTERVAL:
                    tokens_since_check = 0
                    if self._service_pending_preemptors(gen):
                        return None
        finally:
            gen.close()

    def _service_pending_preemptors(
        self, gen: "Generator[None, None, TranslationPair]"
    ) -> bool:
        """Flush every pending RAW job inline while a REFINE is suspended between
        tokens; abandon the REFINE if a SHUTDOWN/CONTROL job is pending.

        Returns ``True`` if the caller must abandon the in-flight refine (the
        SHUTDOWN/CONTROL job has been put back for the worker loop and ``gen`` has
        been closed), else ``False`` (nothing higher-priority than REFINE remains
        queued -- resume generation). RAW jobs run on this same inference thread,
        so MLX ops still serialize per ADR-7. Aging is deliberately NOT consulted
        here -- swapping in an overdue REFINE would start a second, nested refine.
        """
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return False
            _, _, pending = item
            if pending.kind is _JobKind.REFINE:
                # lowest priority: nothing higher-priority is queued -> resume.
                self._queue.put(item)
                return False
            if pending.kind in (_JobKind.SHUTDOWN, _JobKind.CONTROL):
                self._queue.put(item)  # hand back to the worker loop
                gen.close()  # runs refine_steps' finally -> _clear_cache()
                return True
            raw = self._prepare_preempting_raw(pending)
            if raw is not None:
                self._run_raw(raw)

    def _prepare_preempting_raw(self, job: _Job) -> "_Job | None":
        """RAW bookkeeping for a job popped during REFINE preemption: honor
        invalidation and supersede, but skip aging (see
        ``_service_pending_preemptors``). Returns the job to run, or ``None`` if
        it was invalidated/superseded away.
        """
        with self._jobs_lock:
            if job.job_id in self._invalidated:
                self._invalidated.discard(job.job_id)
                return None
            if job.epoch != self._session_epoch:
                return None  # stale leftover from a previous session
            if self._pending_raw_by_seq.get(job.seq) == job.job_id:
                del self._pending_raw_by_seq[job.seq]
            return job
