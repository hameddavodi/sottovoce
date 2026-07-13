"""Speech segmentation via VAD hysteresis (SPEC §4 WP2).

Re-implements the official Silero ``VADIterator`` enter/exit hysteresis
(torch-free, VAD injected as a callable) plus SottoVoce-specific behavior:
a minimum-speech-duration gate before committing to an open segment, periodic
partial emission on a hop cadence, and force-cut of overlong segments.
"""

import math
from collections import deque
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from sottovoce.config import (
    FRAME_SAMPLES,
    HOP_SECONDS,
    MAX_SEGMENT_SECONDS,
    MIN_SILENCE_MS,
    MIN_SPEECH_MS,
    RAW_WINDOW_SECONDS,
    SAMPLE_RATE,
    SPEECH_PAD_MS,
    VAD_THRESHOLD,
)
from sottovoce.events import SpeechSegment

_FRAME_DUR_S: float = FRAME_SAMPLES / SAMPLE_RATE
_NEG_THRESHOLD_OFFSET: float = 0.15

_Frame = tuple[NDArray[np.float32], float]


def _energy(audio: NDArray[np.float32]) -> float:
    """Mean RMS of ``audio``, clamped to [0, 1]."""
    if audio.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    return min(1.0, max(0.0, rms))


def _concat(frames: list[_Frame]) -> NDArray[np.float32]:
    if not frames:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([f for f, _ in frames]).astype(np.float32, copy=False)


class SpeechSegmenter:
    """Streaming speech segmenter: VAD-driven hysteresis with partial/final SpeechSegment emission.

    Assumes every pushed frame spans exactly ``FRAME_SAMPLES / SAMPLE_RATE`` seconds
    (the fixed ADR-1 frame contract) and that ``t`` values are monotonically
    non-decreasing, spaced by that same duration, as the pipeline supplies them.
    """

    def __init__(
        self,
        vad: Callable[[NDArray[np.float32]], float],
        *,
        threshold: float = VAD_THRESHOLD,
        min_speech_ms: int = MIN_SPEECH_MS,
        min_silence_ms: int = MIN_SILENCE_MS,
        speech_pad_ms: int = SPEECH_PAD_MS,
        max_segment_s: float = MAX_SEGMENT_SECONDS,
        hop_s: float = HOP_SECONDS,
    ) -> None:
        self._vad = vad
        self._threshold = threshold
        self._neg_threshold = threshold - _NEG_THRESHOLD_OFFSET
        self._min_speech_s = min_speech_ms / 1000
        self._min_silence_s = min_silence_ms / 1000
        self._pad_s = speech_pad_ms / 1000
        self._max_segment_s = max_segment_s
        self._hop_s = hop_s

        preroll_span_s = self._pad_s + self._min_speech_s
        preroll_capacity = max(1, math.ceil(preroll_span_s / _FRAME_DUR_S) + 4)
        self._preroll: deque[_Frame] = deque(maxlen=preroll_capacity)

        self._seq_counter = 0
        self._pending_since: float | None = None
        self._triggered = False
        self._temp_end: float | None = None
        self._segment_start = 0.0
        self._segment_frames: list[_Frame] = []
        self._current_seq = 0
        self._last_emit_t = 0.0

    def _alloc_seq(self) -> int:
        seq = self._seq_counter
        self._seq_counter += 1
        return seq

    def push(self, frame: NDArray[np.float32], t: float) -> list[SpeechSegment]:
        """Feed one FRAME_SAMPLES-long frame starting at timestamp ``t`` (seconds)."""
        results: list[SpeechSegment] = []
        stored_frame = frame.astype(np.float32, copy=False)
        frame_end = t + _FRAME_DUR_S
        self._preroll.append((stored_frame, t))

        prob = self._vad(frame)

        if self._triggered:
            self._segment_frames.append((stored_frame, t))
            self._handle_triggered(t, frame_end, prob, results)
        else:
            self._handle_idle_or_pending(t, frame_end, prob)

        return results

    def _handle_idle_or_pending(self, t: float, frame_end: float, prob: float) -> None:
        if prob >= self._threshold:
            if self._pending_since is None:
                self._pending_since = t
            elif frame_end - self._pending_since >= self._min_speech_s:
                self._commit(frame_end)
        else:
            self._pending_since = None

    def _commit(self, frame_end: float) -> None:
        assert self._pending_since is not None
        padded_start = max(0.0, self._pending_since - self._pad_s)
        self._segment_frames = [f for f in self._preroll if f[1] >= padded_start]
        self._segment_start = padded_start
        self._pending_since = None
        self._triggered = True
        self._temp_end = None
        self._current_seq = self._alloc_seq()
        self._last_emit_t = frame_end

    def _handle_triggered(
        self, t: float, frame_end: float, prob: float, results: list[SpeechSegment]
    ) -> None:
        if prob >= self._threshold and self._temp_end is not None:
            self._temp_end = None

        if frame_end - self._segment_start >= self._max_segment_s:
            self._force_cut(frame_end, results)
            return

        if prob < self._neg_threshold:
            if self._temp_end is None:
                self._temp_end = t
            if frame_end - self._temp_end >= self._min_silence_s:
                self._close(results)
                return

        self._maybe_emit_partial(frame_end, results)

    def _force_cut(self, frame_end: float, results: list[SpeechSegment]) -> None:
        audio = _concat(self._segment_frames)
        results.append(
            SpeechSegment(
                seq=self._current_seq,
                audio=audio,
                t_start=self._segment_start,
                t_end=frame_end,
                energy=_energy(audio),
                final=True,
            )
        )
        self._segment_start = frame_end
        self._segment_frames = []
        self._temp_end = None
        self._current_seq = self._alloc_seq()
        self._last_emit_t = frame_end

    def _close(self, results: list[SpeechSegment]) -> None:
        assert self._temp_end is not None
        upper_bound = (
            self._segment_frames[-1][1] + _FRAME_DUR_S
            if self._segment_frames
            else self._segment_start
        )
        end = min(max(self._temp_end + self._pad_s, self._segment_start), upper_bound)
        frames = [f for f in self._segment_frames if f[1] < end]
        audio = _concat(frames)
        results.append(
            SpeechSegment(
                seq=self._current_seq,
                audio=audio,
                t_start=self._segment_start,
                t_end=end,
                energy=_energy(audio),
                final=True,
            )
        )
        self._triggered = False
        self._temp_end = None
        self._segment_frames = []

    def _maybe_emit_partial(self, frame_end: float, results: list[SpeechSegment]) -> None:
        if frame_end - self._last_emit_t < self._hop_s:
            return
        window_start = max(self._segment_start, frame_end - RAW_WINDOW_SECONDS)
        frames = [f for f in self._segment_frames if f[1] >= window_start]
        audio = _concat(frames)
        # t_start must reflect the first *retained* frame, not the raw window
        # arithmetic: RAW_WINDOW_SECONDS need not be a whole number of frames,
        # so `window_start` can fall strictly between two frame boundaries.
        # Anchoring t_start to the actual first frame keeps it exactly
        # consistent with len(audio) (no fencepost / sub-frame drift).
        t_start = frames[0][1] if frames else window_start
        results.append(
            SpeechSegment(
                seq=self._current_seq,
                audio=audio,
                t_start=t_start,
                t_end=frame_end,
                energy=_energy(audio),
                final=False,
            )
        )
        self._last_emit_t = frame_end

    def flush(self) -> list[SpeechSegment]:
        """End-of-stream: close any open segment as final. Idempotent; never raises."""
        results: list[SpeechSegment] = []
        if self._triggered:
            audio = _concat(self._segment_frames)
            end = (
                self._segment_frames[-1][1] + _FRAME_DUR_S
                if self._segment_frames
                else self._segment_start
            )
            results.append(
                SpeechSegment(
                    seq=self._current_seq,
                    audio=audio,
                    t_start=self._segment_start,
                    t_end=end,
                    energy=_energy(audio),
                    final=True,
                )
            )
            self._triggered = False
            self._segment_frames = []
            self._temp_end = None
        self._pending_since = None
        return results
