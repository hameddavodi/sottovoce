"""ffmpeg-backed audio capture into fixed-size float32 frames (SPEC §4).

``AudioCapture`` spawns ``ffmpeg -f avfoundation`` piping raw f32le PCM to
stdout, and drains it on a dedicated reader thread into fixed
``FRAME_SAMPLES``-sample numpy frames placed on a bounded queue. No exception
escapes the reader thread; abnormal ffmpeg exit is reported via the
``error`` attribute instead of raising.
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


class AudioCapture:
    """Captures 16 kHz mono float32 audio from an avfoundation device."""

    def __init__(self, ffmpeg: str, device_index: int) -> None:
        self._ffmpeg = ffmpeg
        self._device_index = device_index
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
        """Spawn ffmpeg and start the reader thread. No-op if already running."""
        if self._running:
            return
        command = [
            self._ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "avfoundation",
            "-i",
            f":{self._device_index}",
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
        self.error = None
        self._stop_requested.clear()
        self._dropped_logged = False
        self._stderr_lines.clear()
        try:
            self._process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as exc:
            self.error = f"failed to start ffmpeg: {exc}"
            logger.error(self.error)
            self._put(None)
            return
        self._running = True
        self._reader_thread = threading.Thread(
            target=self._read_loop, name="AudioCapture-reader", daemon=True
        )
        self._reader_thread.start()
        # Drain stderr continuously: a chatty avfoundation device can otherwise
        # fill the ~64 KB pipe buffer mid-session, blocking ffmpeg's stderr write
        # and stalling stdout (frozen capture). The ring buffer bounds memory.
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, name="AudioCapture-stderr", daemon=True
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
        """Terminate ffmpeg (SIGTERM, SIGKILL after 2 s) and join the reader thread."""
        self._stop_requested.set()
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
                    logger.error("ffmpeg process did not exit after SIGKILL")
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
        """Continuously read ffmpeg's stderr into a bounded ring buffer.

        Runs on its own daemon thread for the process lifetime, ending at EOF
        (ffmpeg exit). Reading line-by-line keeps the pipe drained so ffmpeg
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
            if process.stdout is not None:
                with contextlib.suppress(OSError):
                    process.stdout.close()
            try:
                returncode: int | None = process.wait(timeout=_STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                returncode = None
                if not self._stop_requested.is_set():
                    # Reader hit EOF/exception while ffmpeg is still alive and
                    # stop was NOT requested: reclaim the mic/CPU instead of
                    # walking away and leaking a live ffmpeg until daemon exit.
                    self._terminate_process(process)
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=_STOP_TIMEOUT_SECONDS)
            if not self._stop_requested.is_set() and returncode not in (0, None):
                stderr_tail = self._stderr_tail()
                self.error = f"ffmpeg exited with code {returncode}: {stderr_tail}"
                logger.error("audio capture failed: %s", self.error)
        self._running = False
        self._put(None)

    @staticmethod
    def _terminate_process(process: "subprocess.Popen[bytes]") -> None:
        process.terminate()
        try:
            process.wait(timeout=_STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=_STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                logger.error("ffmpeg process did not exit after SIGKILL")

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
