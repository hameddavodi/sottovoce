"""Unit tests for sottovoce.audio.capture (SPEC §8 WP1 acceptance).

Uses a generated fake-ffmpeg executable (a tiny Python script) instead of a
real avfoundation device, per SPEC §7 ("fakes over mocks where practical").
No real audio devices or subprocesses named `ffmpeg` are used.
"""

import logging
import stat
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from sottovoce.audio.capture import AudioCapture, SystemAudioCapture
from sottovoce.config import FRAME_SAMPLES

_FAKE_FFMPEG_SOURCE = '''\
"""Fake ffmpeg: writes a deterministic f32le pattern to stdout, ignoring argv."""
import os
import signal
import struct
import sys
import time


def main() -> None:
    frame_samples = int(os.environ.get("FAKE_FRAME_SAMPLES", "512"))
    frame_count = int(os.environ.get("FAKE_FRAME_COUNT", "3"))
    chunk_bytes = int(os.environ.get("FAKE_CHUNK_BYTES", "0"))
    sleep_between = float(os.environ.get("FAKE_SLEEP_SECONDS", "0"))
    partial_tail_bytes = int(os.environ.get("FAKE_PARTIAL_TAIL_BYTES", "0"))
    exit_code = int(os.environ.get("FAKE_EXIT_CODE", "0"))
    stderr_text = os.environ.get("FAKE_STDERR_TEXT", "")
    stderr_spam_bytes = int(os.environ.get("FAKE_STDERR_SPAM_BYTES", "0"))
    close_stdout = os.environ.get("FAKE_CLOSE_STDOUT") == "1"
    hang_after = os.environ.get("FAKE_HANG_AFTER") == "1"
    ignore_sigterm = os.environ.get("FAKE_IGNORE_SIGTERM") == "1"

    if ignore_sigterm:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    out = sys.stdout.buffer
    if stderr_spam_bytes:
        # chatty-device simulation: spam stderr BEFORE any stdout is written, so
        # a capture that does not drain stderr live deadlocks right here once
        # the ~64 KB pipe buffer fills, and no frame ever arrives.
        spam_line = "s" * 1023 + "\\n"
        written = 0
        while written < stderr_spam_bytes:
            sys.stderr.write(spam_line)
            written += len(spam_line)
        sys.stderr.flush()
    for frame_i in range(frame_count):
        samples = [float(frame_i) + i * 0.001 for i in range(frame_samples)]
        data = struct.pack(f"<{frame_samples}f", *samples)
        if chunk_bytes > 0:
            for i in range(0, len(data), chunk_bytes):
                out.write(data[i : i + chunk_bytes])
                out.flush()
                if sleep_between:
                    time.sleep(sleep_between)
        else:
            out.write(data)
            out.flush()
            if sleep_between:
                time.sleep(sleep_between)

    if partial_tail_bytes:
        out.write(b"\\x00" * partial_tail_bytes)
        out.flush()

    if close_stdout:
        # abnormal-reader-EOF simulation: the reader sees EOF while this
        # process stays alive (see hang_after below). os.close(1), not
        # out.close(): Python's std streams carry closefd=False, so closing
        # the object would never close the fd (no EOF until process exit).
        out.flush()
        os.close(1)

    if stderr_text:
        sys.stderr.write(stderr_text)
        sys.stderr.flush()

    if hang_after:
        time.sleep(60)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
'''


@pytest.fixture
def fake_ffmpeg(tmp_path: Path) -> Path:
    """Generate an executable fake-ffmpeg script into tmp_path."""
    script = tmp_path / "fake_ffmpeg"
    script.write_text(f"#!{sys.executable}\n{_FAKE_FFMPEG_SOURCE}")
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return script


_FAKE_AUDIOTAP_SOURCE = '''\
"""Fake sottovoce-audiotap: writes a deterministic f32le pattern to stdout,
ignoring argv; optionally exits cleanly on stdin EOF (parent-death safety)."""
import os
import signal
import struct
import sys
import threading
import time


def main() -> None:
    frame_samples = int(os.environ.get("FAKE_FRAME_SAMPLES", "512"))
    frame_count = int(os.environ.get("FAKE_FRAME_COUNT", "3"))
    exit_code = int(os.environ.get("FAKE_EXIT_CODE", "0"))
    stderr_text = os.environ.get("FAKE_STDERR_TEXT", "")
    watch_stdin = os.environ.get("FAKE_WATCH_STDIN") == "1"
    ignore_sigterm = os.environ.get("FAKE_IGNORE_SIGTERM") == "1"
    hang_after = os.environ.get("FAKE_HANG_AFTER") == "1"

    if ignore_sigterm:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    if watch_stdin:
        def _watch() -> None:
            sys.stdin.buffer.read()  # blocks until the parent closes stdin (EOF)
            os._exit(0)

        threading.Thread(target=_watch, daemon=True).start()

    out = sys.stdout.buffer
    for frame_i in range(frame_count):
        samples = [float(frame_i) + i * 0.001 for i in range(frame_samples)]
        out.write(struct.pack(f"<{frame_samples}f", *samples))
        out.flush()

    if stderr_text:
        sys.stderr.write(stderr_text)
        sys.stderr.flush()

    if hang_after:
        time.sleep(60)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
'''


@pytest.fixture
def fake_audiotap(tmp_path: Path) -> Path:
    """Generate an executable fake sottovoce-audiotap script into tmp_path."""
    script = tmp_path / "fake_audiotap"
    script.write_text(f"#!{sys.executable}\n{_FAKE_AUDIOTAP_SOURCE}")
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return script


def _expected_frame(frame_i: int, frame_samples: int = FRAME_SAMPLES) -> np.ndarray:
    samples = [float(frame_i) + i * 0.001 for i in range(frame_samples)]
    return np.array(samples, dtype=np.float32)


class TestAudioCaptureFrames:
    def test_exact_frame_contents(self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "3")
        monkeypatch.setenv("FAKE_CHUNK_BYTES", "0")  # write whole frames at once
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        try:
            frames = list(capture.frames())
        finally:
            capture.stop()

        assert len(frames) == 3
        for i, frame in enumerate(frames):
            assert frame.dtype == np.float32
            assert frame.shape == (FRAME_SAMPLES,)
            np.testing.assert_array_equal(frame, _expected_frame(i))
        assert capture.error is None
        assert capture.running is False

    def test_frame_boundaries_across_partial_reads(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Chunk size of 7 bytes does not divide evenly into 4-byte float32
        # samples or the 2048-byte frame, forcing individual samples to be
        # split across separate stdout reads.
        monkeypatch.setenv("FAKE_FRAME_COUNT", "2")
        monkeypatch.setenv("FAKE_CHUNK_BYTES", "7")
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        try:
            frames = list(capture.frames())
        finally:
            capture.stop()

        assert len(frames) == 2
        for i, frame in enumerate(frames):
            assert frame.shape == (FRAME_SAMPLES,)
            np.testing.assert_array_equal(frame, _expected_frame(i))

    def test_incomplete_trailing_frame_is_discarded(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        monkeypatch.setenv("FAKE_PARTIAL_TAIL_BYTES", "100")  # < one frame's worth
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        try:
            frames = list(capture.frames())
        finally:
            capture.stop()

        # only the one complete frame is emitted; the 100-byte tail never
        # reaches FRAME_SAMPLES*4 bytes and is silently dropped at EOF.
        assert len(frames) == 1
        np.testing.assert_array_equal(frames[0], _expected_frame(0))

    def test_eof_ends_iterator_cleanly(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "2")
        monkeypatch.setenv("FAKE_EXIT_CODE", "0")
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        frame_iter = capture.frames()
        collected = list(frame_iter)
        assert len(collected) == 2
        # generator must be exhausted (StopIteration), not blocked
        with pytest.raises(StopIteration):
            next(frame_iter)
        assert capture.error is None
        assert capture.running is False
        capture.stop()


class TestAudioCaptureErrors:
    def test_error_attribute_set_on_nonzero_exit(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        monkeypatch.setenv("FAKE_EXIT_CODE", "17")
        monkeypatch.setenv("FAKE_STDERR_TEXT", "device disconnected\n")
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        list(capture.frames())
        capture.stop()

        assert capture.error is not None
        assert "17" in capture.error
        assert "device disconnected" in capture.error

    def test_error_stderr_tail_is_truncated(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        long_text = "x" * 2000
        monkeypatch.setenv("FAKE_FRAME_COUNT", "0")
        monkeypatch.setenv("FAKE_EXIT_CODE", "1")
        monkeypatch.setenv("FAKE_STDERR_TEXT", long_text)
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        list(capture.frames())
        capture.stop()

        assert capture.error is not None
        assert len(capture.error) <= 500 + 100  # tail cap + "ffmpeg exited..." prefix

    def test_no_error_on_clean_zero_exit(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        monkeypatch.setenv("FAKE_EXIT_CODE", "0")
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        list(capture.frames())
        capture.stop()
        assert capture.error is None

    def test_start_failure_sets_error(self, tmp_path: Path) -> None:
        nonexistent = tmp_path / "no-such-binary"
        capture = AudioCapture(str(nonexistent), device_index=0)
        capture.start()
        assert capture.error is not None
        assert capture.running is False

    def test_chatty_stderr_does_not_stall_capture_and_error_tail_survives(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 256 KB of stderr chatter is written BEFORE any frame: without a live
        # stderr drain, ffmpeg blocks on the full ~64 KB pipe and no frame ever
        # arrives (frozen capture). The drained ring buffer must still provide
        # the stderr tail for the error message on abnormal exit.
        monkeypatch.setenv("FAKE_STDERR_SPAM_BYTES", "262144")
        monkeypatch.setenv("FAKE_FRAME_COUNT", "3")
        monkeypatch.setenv("FAKE_STDERR_TEXT", "device disconnected\n")
        monkeypatch.setenv("FAKE_EXIT_CODE", "1")
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        try:
            frames = list(capture.frames())
        finally:
            capture.stop()

        assert len(frames) == 3
        for i, frame in enumerate(frames):
            np.testing.assert_array_equal(frame, _expected_frame(i))
        assert capture.error is not None
        assert "device disconnected" in capture.error
        assert len(capture.error) <= 500 + 100  # tail cap + "ffmpeg exited..." prefix


class TestAudioCaptureLifecycle:
    def test_running_property_transitions(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        monkeypatch.setenv("FAKE_HANG_AFTER", "1")
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        assert capture.running is False
        capture.start()
        assert capture.running is True
        capture.stop()
        assert capture.running is False

    def test_stop_terminates_promptly(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        monkeypatch.setenv("FAKE_HANG_AFTER", "1")  # would hang 60s without SIGTERM
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        # consume the one frame so the fake process reaches its hang point
        frame_iter = capture.frames()
        next(frame_iter)

        start = time.monotonic()
        capture.stop()
        elapsed = time.monotonic() - start

        assert elapsed < 2.0
        assert capture.running is False
        assert capture._process is not None
        assert capture._process.poll() is not None  # reaped, not a zombie
        assert capture._reader_thread is not None
        assert capture._reader_thread.is_alive() is False

    def test_stop_escalates_to_sigkill_when_sigterm_is_ignored(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        monkeypatch.setenv("FAKE_HANG_AFTER", "1")  # would hang 60s without SIGKILL
        monkeypatch.setenv("FAKE_IGNORE_SIGTERM", "1")  # SIGTERM alone can't stop it
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        # consume the one frame so the fake process reaches its hang point
        frame_iter = capture.frames()
        next(frame_iter)

        start = time.monotonic()
        capture.stop()
        elapsed = time.monotonic() - start

        # must wait out the ~2 s SIGTERM grace period before SIGKILL lands,
        # but SIGKILL itself cannot be trapped, so it should still land promptly after.
        assert 2.0 <= elapsed < 3.0
        assert capture.running is False
        assert capture._process is not None
        assert capture._process.poll() is not None  # reaped via SIGKILL, not a zombie
        assert capture._process.returncode != 0
        assert capture._reader_thread is not None
        assert capture._reader_thread.is_alive() is False

    def test_abnormal_reader_eof_terminates_still_alive_ffmpeg(
        self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The fake closes its stdout after one frame but keeps running (60 s
        # hang): the reader hits EOF while the process is alive and stop was
        # never requested. _finalize must terminate/kill it rather than walk
        # away and leak a live ffmpeg (holding the mic) until daemon exit.
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        monkeypatch.setenv("FAKE_CLOSE_STDOUT", "1")
        monkeypatch.setenv("FAKE_HANG_AFTER", "1")
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()

        frames = list(capture.frames())  # ends via _finalize's end-of-stream sentinel

        assert len(frames) == 1
        assert capture._process is not None
        assert capture._process.poll() is not None  # reclaimed, not leaked
        assert capture.running is False
        capture.stop()  # still safe afterwards

    def test_stop_is_idempotent(self, fake_ffmpeg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        capture = AudioCapture(str(fake_ffmpeg), device_index=0)
        capture.start()
        list(capture.frames())
        capture.stop()
        capture.stop()  # must not raise
        assert capture.running is False

    def test_stop_without_start_is_safe(self) -> None:
        capture = AudioCapture("unused-ffmpeg-path", device_index=0)
        capture.stop()  # must not raise
        assert capture.running is False


class TestQueueOverflow:
    def test_drop_oldest_on_full_queue_logs_once(self, caplog: pytest.LogCaptureFixture) -> None:
        # White-box test of the bounded-queue policy, independent of any
        # subprocess/timing: push more frames than the queue can hold and
        # verify the oldest ones are evicted while a single warning is logged.
        capture = AudioCapture("unused-ffmpeg-path", device_index=0)
        maxsize = capture._frame_queue.maxsize
        total = maxsize + 50

        with caplog.at_level(logging.WARNING):
            for i in range(total):
                frame = np.full(FRAME_SAMPLES, float(i), dtype=np.float32)
                capture._put(frame)

        drained: list[np.ndarray] = []
        while not capture._frame_queue.empty():
            item = capture._frame_queue.get_nowait()
            assert item is not None
            drained.append(item)
        assert len(drained) == maxsize
        # oldest frames were dropped: the surviving ones are the most recent `maxsize`
        assert drained[0][0] == float(total - maxsize)
        assert drained[-1][0] == float(total - 1)

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1


class TestSystemAudioCapture:
    """SystemAudioCapture shares _ProcessCapture with AudioCapture; these cover the
    system-audio specifics: byte-exact frames, nonzero exit, and the held-open
    stdin that ends the helper on EOF (plan §3.1)."""

    def test_exact_frame_contents(
        self, fake_audiotap: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "3")
        capture = SystemAudioCapture(str(fake_audiotap))
        capture.start()
        try:
            frames = list(capture.frames())
        finally:
            capture.stop()

        assert len(frames) == 3
        for i, frame in enumerate(frames):
            assert frame.dtype == np.float32
            assert frame.shape == (FRAME_SAMPLES,)
            np.testing.assert_array_equal(frame, _expected_frame(i))
        assert capture.error is None
        assert capture.running is False

    def test_running_property_transitions(
        self, fake_audiotap: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        monkeypatch.setenv("FAKE_HANG_AFTER", "1")
        capture = SystemAudioCapture(str(fake_audiotap))
        assert capture.running is False
        capture.start()
        assert capture.running is True
        capture.stop()
        assert capture.running is False

    def test_error_attribute_set_on_nonzero_exit(
        self, fake_audiotap: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        monkeypatch.setenv("FAKE_EXIT_CODE", "3")  # §3.1: tap/aggregate create-or-start failed
        monkeypatch.setenv("FAKE_STDERR_TEXT", "audiotap: tap create failed\n")
        capture = SystemAudioCapture(str(fake_audiotap))
        capture.start()
        list(capture.frames())
        capture.stop()

        assert capture.error is not None
        assert "3" in capture.error
        assert "tap create failed" in capture.error

    def test_stdin_close_stops_helper_before_sigterm_escalation(
        self, fake_audiotap: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The helper ignores SIGTERM and exits only on stdin EOF: stop() must
        # close the held-open stdin so it exits 0 well before the 2 s
        # SIGTERM->SIGKILL escalation would otherwise reap it. Proves both that
        # stdin is held open and that closing it is the clean-teardown signal.
        monkeypatch.setenv("FAKE_FRAME_COUNT", "1")
        monkeypatch.setenv("FAKE_WATCH_STDIN", "1")
        monkeypatch.setenv("FAKE_HANG_AFTER", "1")  # would hang 60 s absent stdin EOF
        monkeypatch.setenv("FAKE_IGNORE_SIGTERM", "1")  # SIGTERM alone cannot stop it
        capture = SystemAudioCapture(str(fake_audiotap))
        capture.start()
        frame_iter = capture.frames()
        next(frame_iter)  # consume the frame so the fake reaches its hang point

        start = time.monotonic()
        capture.stop()
        elapsed = time.monotonic() - start

        assert elapsed < 2.0  # exited on stdin EOF, before the SIGTERM grace elapsed
        assert capture.running is False
        assert capture._process is not None
        assert capture._process.poll() == 0  # clean EOF exit, not SIGKILL
        assert capture._reader_thread is not None
        assert capture._reader_thread.is_alive() is False
