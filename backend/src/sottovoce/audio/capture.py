"""Subprocess-backed audio capture into fixed-size float32 frames (SPEC §4, ADR-17).

Both capture sources spawn a child process that pipes continuous raw f32le PCM
(16 kHz, mono) to stdout, drained on a dedicated reader thread into fixed
``FRAME_SAMPLES``-sample numpy frames placed on a bounded queue. No exception
escapes the reader thread; abnormal child exit is reported via the ``error``
attribute instead of raising. The shared machinery lives in ``_ProcessCapture``;
subclasses only supply the argv:

* ``AudioCapture`` — ``ffmpeg -f avfoundation`` (mic/device sources, SPEC §4).
* ``SystemAudioCapture`` — the bundled ``sottovoce-audiotap`` helper, a byte-for-byte
  drop-in for the ffmpeg stream (Core Audio process taps, ADR-17 / plan D2).
"""

import contextlib
import logging
import queue
import subprocess
import threading
from collections import deque
from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from sottovoce.config import FRAME_SAMPLES, SAMPLE_RATE

logger = logging.getLogger(__name__)

_QUEUE_MAXSIZE = 256
_STOP_TIMEOUT_SECONDS = 2.0
_READ_CHUNK_BYTES = 4096
_BYTES_PER_SAMPLE = 4  # float32
_FRAME_BYTES = FRAME_SAMPLES * _BYTES_PER_SAMPLE
_STDERR_TAIL_MAX_CHARS = 500
_STDERR_RING_MAX_LINES = 200  # ring buffer of most-recent stderr lines (drained live)

_Frame = NDArray[np.float32]


class _ProcessCapture:
    """Shared subprocess capture machinery: spawn ``argv``, drain its stdout into
    fixed 16 kHz mono float32 frames, surface abnormal exit via ``error``.

    Subclasses supply the argv (and whether to hold ``stdin`` open). ``name`` is
    the human-readable process name used in error messages and thread names.
    """

    def __init__(self, argv: list[str], *, name: str, hold_stdin: bool = False) -> None:
        self._argv = argv
        self._name = name
        self._hold_stdin = hold_stdin
        self._process: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_lines: deque[str] = deque(maxlen=_STDERR_RING_MAX_LINES)
        self._frame_queue: queue.Queue[_Frame | None] = queue.Queue(maxsize=_QUEUE_MAXSIZE)
        self._running = False
        self._stop_requested = threading.Event()
        self._dropped_logged = False
        self.error: str | None = None

    def start(self) -> None:
        """Spawn the child and start the reader thread. No-op if already running."""
        if self._running:
            return
        self.error = None
        self._stop_requested.clear()
        self._dropped_logged = False
        self._stderr_lines.clear()
        try:
            self._process = subprocess.Popen(
                self._argv,
                stdin=subprocess.PIPE if self._hold_stdin else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as exc:
            self.error = f"failed to start {self._name}: {exc}"
            logger.error(self.error)
            self._put(None)
            return
        self._running = True
        self._reader_thread = threading.Thread(
            target=self._read_loop, name=f"{self._name}-reader", daemon=True
        )
        self._reader_thread.start()
        # Drain stderr continuously: a chatty child (e.g. an avfoundation device)
        # can otherwise fill the ~64 KB pipe buffer mid-session, blocking the
        # child's stderr write and stalling stdout (frozen capture). The ring
        # buffer bounds memory.
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, name=f"{self._name}-stderr", daemon=True
        )
        self._stderr_thread.start()

    def frames(self) -> Iterator[_Frame]:
        """Blocking generator of fixed-size frames; ends on stop() or EOF."""
        while True:
            frame = self._frame_queue.get()
            if frame is None:
                return
            yield frame

    def stop(self) -> None:
        """Terminate the child (SIGTERM, SIGKILL after 2 s) and join the reader thread.

        Closes the held-open stdin (if any) first: for a child that treats EOF
        as its teardown signal (``sottovoce-audiotap``) that alone usually ends
        it, leaving SIGTERM as a backstop.
        """
        self._stop_requested.set()
        self._close_stdin()
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=_STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=_STOP_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    logger.error("%s process did not exit after SIGKILL", self._name)
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=_STOP_TIMEOUT_SECONDS)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=_STOP_TIMEOUT_SECONDS)
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def _read_loop(self) -> None:
        process = self._process
        assert process is not None
        assert process.stdout is not None
        stdout = process.stdout
        buffer = bytearray()
        try:
            while not self._stop_requested.is_set():
                chunk = stdout.read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                buffer.extend(chunk)
                while len(buffer) >= _FRAME_BYTES:
                    frame_bytes = bytes(buffer[:_FRAME_BYTES])
                    del buffer[:_FRAME_BYTES]
                    frame: _Frame = np.frombuffer(frame_bytes, dtype=np.float32).copy()
                    self._put(frame)
        except Exception:
            logger.exception("audio capture reader thread crashed")
        finally:
            self._finalize()

    def _drain_stderr(self) -> None:
        """Continuously read the child's stderr into a bounded ring buffer.

        Runs on its own daemon thread for the process lifetime, ending at EOF
        (child exit). Reading line-by-line keeps the pipe drained so the child
        never blocks on a stderr write (which would stall stdout).
        """
        process = self._process
        if process is None or process.stderr is None:
            return
        try:
            for raw_line in process.stderr:
                self._stderr_lines.append(raw_line.decode("utf-8", errors="replace"))
        except (OSError, ValueError):
            pass

    def _finalize(self) -> None:
        process = self._process
        if process is not None:
            # Release the held-open stdin so a child treating EOF as teardown
            # exits even when the pipeline reaches this via capture EOF (which
            # does not call stop()); a no-op for the ffmpeg path (no stdin pipe).
            self._close_stdin()
            if process.stdout is not None:
                with contextlib.suppress(OSError):
                    process.stdout.close()
            try:
                returncode: int | None = process.wait(timeout=_STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                returncode = None
                if not self._stop_requested.is_set():
                    # Reader hit EOF/exception while the child is still alive and
                    # stop was NOT requested: reclaim the device/CPU instead of
                    # walking away and leaking a live child until daemon exit.
                    self._terminate_process(process)
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=_STOP_TIMEOUT_SECONDS)
            if not self._stop_requested.is_set() and returncode not in (0, None):
                stderr_tail = self._stderr_tail()
                self.error = f"{self._name} exited with code {returncode}: {stderr_tail}"
                logger.error("audio capture failed: %s", self.error)
        self._running = False
        self._put(None)

    def _terminate_process(self, process: "subprocess.Popen[bytes]") -> None:
        process.terminate()
        try:
            process.wait(timeout=_STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=_STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                logger.error("%s process did not exit after SIGKILL", self._name)

    def _close_stdin(self) -> None:
        process = self._process
        if process is not None and process.stdin is not None:
            with contextlib.suppress(OSError):
                process.stdin.close()

    def _stderr_tail(self) -> str:
        return "".join(self._stderr_lines)[-_STDERR_TAIL_MAX_CHARS:]

    def _put(self, item: _Frame | None) -> None:
        """Enqueue a frame (or the None end-of-stream sentinel), dropping the oldest on full."""
        try:
            self._frame_queue.put_nowait(item)
            return
        except queue.Full:
            pass
        with contextlib.suppress(queue.Empty):
            self._frame_queue.get_nowait()
        if not self._dropped_logged:
            logger.warning("audio frame queue full; dropping oldest frame(s)")
            self._dropped_logged = True
        with contextlib.suppress(queue.Full):
            self._frame_queue.put_nowait(item)


class AudioCapture(_ProcessCapture):
    """Captures 16 kHz mono float32 audio from an avfoundation device."""

    def __init__(self, ffmpeg: str, device_index: int) -> None:
        argv = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "avfoundation",
            "-i",
            f":{device_index}",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "f32le",
            "-fflags",
            "flush_packets",
            "-",
        ]
        super().__init__(argv, name="ffmpeg")


class SystemAudioCapture(_ProcessCapture):
    """Captures 16 kHz mono float32 system audio via the ``sottovoce-audiotap`` helper.

    A drop-in replacement for ``AudioCapture`` with an identical frame/queue/error
    surface: the helper writes the same continuous raw f32le, 16 kHz, mono stream
    to stdout (Core Audio process taps, ADR-17 / plan D2). ``stdin`` is a held-open
    pipe the daemon never writes to; closing it (``stop()``/finalize) is the
    helper's clean-teardown / parent-death signal — it exits on EOF, so SIGTERM is
    usually only a backstop (plan §3.1).
    """

    def __init__(self, helper: str) -> None:
        super().__init__([helper], name="sottovoce-audiotap", hold_stdin=True)
