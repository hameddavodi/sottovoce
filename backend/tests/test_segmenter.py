"""Tests for vad/segmenter.py (SPEC §4 WP2): SpeechSegmenter hysteresis + cadence.

The VAD is injected as a scripted callable (never onnx) per SPEC §7 ("fakes
over mocks"). Most tests use frame-count-aligned constructor overrides (e.g.
``min_speech_ms=256`` = exactly 8 frames at the fixed 32 ms/frame contract) so
expected timestamps and counts are exact, not float-boundary-dependent.
"""

from collections.abc import Callable, Iterator

import numpy as np
import pytest
from numpy.typing import NDArray

from sottovoce.config import FRAME_SAMPLES, RAW_WINDOW_SECONDS, SAMPLE_RATE
from sottovoce.events import SpeechSegment
from sottovoce.vad.segmenter import SpeechSegmenter, _energy

FRAME_DUR_S = FRAME_SAMPLES / SAMPLE_RATE  # 0.032 s at the pinned 512/16000 contract


def _frame(amplitude: float = 0.4) -> NDArray[np.float32]:
    """A constant-amplitude frame — gives an exactly-known RMS energy."""
    return np.full(FRAME_SAMPLES, amplitude, dtype=np.float32)


def _scripted(probs: list[float]) -> Callable[[NDArray[np.float32]], float]:
    """A VAD stand-in that replays a fixed probability script, one per call."""
    it: Iterator[float] = iter(probs)

    def _vad(_frame: NDArray[np.float32]) -> float:
        return next(it)

    return _vad


def _run(segmenter: SpeechSegmenter, probs: list[float]) -> list[SpeechSegment]:
    """Push ``len(probs)`` frames (t advancing by FRAME_DUR_S each) and flatten results."""
    results: list[SpeechSegment] = []
    for i in range(len(probs)):
        results.extend(segmenter.push(_frame(), t=i * FRAME_DUR_S))
    return results


# --- no speech ---------------------------------------------------------------


def test_no_speech_never_emits() -> None:
    segmenter = SpeechSegmenter(_scripted([0.0] * 50))
    results = _run(segmenter, [0.0] * 50)
    assert results == []
    assert segmenter.flush() == []


# --- short blip rejected -------------------------------------------------


def test_short_blip_below_min_speech_is_rejected() -> None:
    # min_speech_ms=256 -> 8 frames needed; only 5 above threshold, then silence.
    probs = [0.9] * 5 + [0.0] * 10
    segmenter = SpeechSegmenter(_scripted(probs), min_speech_ms=256)
    results = _run(segmenter, probs)
    assert results == []
    assert segmenter.flush() == []


def test_rejected_blip_does_not_corrupt_state_for_next_real_segment() -> None:
    min_speech_ms = 256  # 8 frames
    min_silence_ms = 320  # 10 frames
    blip = [0.9] * 5 + [0.0] * 3  # rejected: only 5/8 frames accumulated
    real_speech = [0.9] * 8  # commits
    tail_silence = [0.1] * 10  # closes
    probs = blip + real_speech + tail_silence
    segmenter = SpeechSegmenter(
        _scripted(probs),
        min_speech_ms=min_speech_ms,
        min_silence_ms=min_silence_ms,
        speech_pad_ms=0,
    )
    results = _run(segmenter, probs)
    finals = [s for s in results if s.final]
    assert len(finals) == 1
    assert finals[0].seq == 0


# --- clean enter/exit with padding -------------------------------------------


def test_clean_enter_exit_applies_speech_pad_both_sides() -> None:
    amplitude = 0.4
    pre_idle = 5
    speech_len = 8  # == min_speech_ms frames -> commits on the 8th
    post_speech = 5  # extra speech frames while triggered, no events
    silence_len = 10  # == min_silence_ms frames -> confirms close
    tail_idle = 3

    probs = (
        [0.0] * pre_idle
        + [0.9] * speech_len
        + [0.9] * post_speech
        + [0.1] * silence_len
        + [0.0] * tail_idle
    )
    segmenter = SpeechSegmenter(
        _scripted(probs),
        min_speech_ms=256,  # 8 frames
        min_silence_ms=320,  # 10 frames
        speech_pad_ms=64,  # 2 frames
        hop_s=100.0,  # disable partial emission for this test
        max_segment_s=100.0,  # disable force-cut for this test
    )

    results: list[SpeechSegment] = []
    for i, _ in enumerate(probs):
        results.extend(segmenter.push(_frame(amplitude), t=i * FRAME_DUR_S))

    assert len(results) == 1
    seg = results[0]
    assert seg.final is True
    assert seg.seq == 0

    pending_since = pre_idle * FRAME_DUR_S
    expected_start = pending_since - 2 * FRAME_DUR_S  # 2 frames of pad
    first_silent_idx = pre_idle + speech_len + post_speech
    temp_end = first_silent_idx * FRAME_DUR_S
    expected_end = temp_end + 2 * FRAME_DUR_S  # 2 frames of pad

    assert seg.t_start == pytest.approx(expected_start)
    assert seg.t_end == pytest.approx(expected_end)
    assert seg.energy == pytest.approx(amplitude)
    # audio length must match the padded span to within one frame (a frame
    # whose start sits exactly on the end boundary is a float-epsilon fencepost,
    # not a meaningful padding error).
    expected_samples = (seg.t_end - seg.t_start) * SAMPLE_RATE
    assert abs(len(seg.audio) - expected_samples) <= FRAME_SAMPLES


def test_padded_start_clamps_at_zero_near_stream_start() -> None:
    # pending_since is frame 0 -> padded start would go negative; must clamp to 0.
    probs = [0.9] * 8 + [0.1] * 10
    segmenter = SpeechSegmenter(
        _scripted(probs), min_speech_ms=256, min_silence_ms=320, speech_pad_ms=192, hop_s=100.0
    )
    results = _run(segmenter, probs)
    finals = [s for s in results if s.final]
    assert len(finals) == 1
    assert finals[0].t_start == 0.0


# --- silence shorter than min_silence does not close -------------------------


def test_brief_dip_below_min_silence_does_not_close_segment() -> None:
    speech_len = 8  # commits
    short_dip = 5  # < 10 frames needed to close -> must NOT close
    resume = 2  # speech resumes, cancels the tentative close
    full_silence = 10  # now closes for real

    probs = [0.9] * speech_len + [0.1] * short_dip + [0.9] * resume + [0.1] * full_silence
    segmenter = SpeechSegmenter(
        _scripted(probs),
        min_speech_ms=256,
        min_silence_ms=320,
        speech_pad_ms=0,
        hop_s=100.0,
        max_segment_s=100.0,
    )

    results: list[SpeechSegment] = []
    for i, _ in enumerate(probs):
        step = segmenter.push(_frame(), t=i * FRAME_DUR_S)
        # during and right after the short dip, nothing may close yet
        if speech_len <= i < speech_len + short_dip + resume:
            assert step == []
        results.extend(step)

    finals = [s for s in results if s.final]
    assert len(finals) == 1
    assert finals[0].seq == 0


def test_dead_zone_probs_do_not_start_silence_tracking() -> None:
    # threshold=0.5 (default) -> neg_threshold = 0.35. Dead zone = [0.35, 0.5).
    # A wrong implementation that exits on `prob < threshold` (0.5) instead of
    # `prob < neg_threshold` (0.35) would treat 0.40 as silence and close the
    # segment after min_silence frames; the correct hysteresis must not even
    # start silence-tracking here.
    speech_len = 8  # min_speech_ms=256 -> commits
    dead_zone_len = 15  # > min_silence frames (10); sustained in the dead zone
    real_silence_len = 10  # only this should actually close it

    probs = [0.9] * speech_len + [0.40] * dead_zone_len + [0.1] * real_silence_len
    segmenter = SpeechSegmenter(
        _scripted(probs),
        min_speech_ms=256,
        min_silence_ms=320,
        speech_pad_ms=0,
        hop_s=100.0,
        max_segment_s=100.0,
    )

    results: list[SpeechSegment] = []
    for i, _ in enumerate(probs):
        step = segmenter.push(_frame(), t=i * FRAME_DUR_S)
        if speech_len <= i < speech_len + dead_zone_len:
            assert step == []  # dead-zone probs must never close the segment
        results.extend(step)

    finals = [s for s in results if s.final]
    assert len(finals) == 1
    assert finals[0].seq == 0
    # t_end = temp_end + pad_s (pad=0 here) lands at the START of the silence
    # that triggered the close, not after the confirmation delay -- proving
    # temp_end was only set once, at the first *real* silence frame (index
    # speech_len + dead_zone_len), not somewhere inside the dead zone.
    expected_temp_end = (speech_len + dead_zone_len) * FRAME_DUR_S
    assert finals[0].t_end == pytest.approx(expected_temp_end)


# --- partial cadence + final ordering ----------------------------------------


def test_partial_cadence_count_and_final_ordering() -> None:
    hop_frames = 10  # hop_s = 10 * FRAME_DUR_S
    speech_len = 8  # min_speech_ms frames -> commits
    sustain = 40  # frames of continued speech after commit
    silence_len = 10  # closes

    probs = [0.9] * speech_len + [0.9] * sustain + [0.1] * silence_len
    segmenter = SpeechSegmenter(
        _scripted(probs),
        min_speech_ms=speech_len * 32,
        min_silence_ms=silence_len * 32,
        speech_pad_ms=0,
        hop_s=hop_frames * FRAME_DUR_S,
        max_segment_s=100.0,
    )
    results = _run(segmenter, probs)

    partials = [s for s in results if not s.final]
    finals = [s for s in results if s.final]

    assert len(partials) == 4  # sustain=40 frames -> partials at 10,20,30,40
    assert len(finals) == 1
    assert all(p.seq == 0 for p in partials)
    assert finals[0].seq == 0
    # ordering: all partials precede the single final in emission order
    assert [s.final for s in results] == [False, False, False, False, True]


def test_partial_caps_audio_to_raw_window_seconds_when_speech_exceeds_it() -> None:
    hop_frames = 10  # hop_s = 10 * FRAME_DUR_S
    speech_len = 8  # min_speech_ms frames -> commits
    # RAW_WINDOW_SECONDS=6.0s default; sustain well past it (8.256s total after
    # commit start) so a late partial's window must actually get capped.
    sustain_frames = 250

    probs = [0.9] * speech_len + [0.9] * sustain_frames
    segmenter = SpeechSegmenter(
        _scripted(probs),
        min_speech_ms=256,
        min_silence_ms=320,
        speech_pad_ms=0,
        hop_s=hop_frames * FRAME_DUR_S,
        max_segment_s=100.0,  # disable force-cut, keep it a single open segment
    )
    results = _run(segmenter, probs)
    partials = [s for s in results if not s.final]
    assert partials  # sanity: cadence produced partials before the cap section

    late = partials[-1]
    max_window_samples = round(RAW_WINDOW_SECONDS * SAMPLE_RATE)

    assert len(late.audio) <= max_window_samples
    # t_start reflects the trailing window, not the original segment start (t=0)
    assert late.t_start > 0.0
    assert late.t_start == pytest.approx(late.t_end - RAW_WINDOW_SECONDS, abs=FRAME_DUR_S)
    # t_start and len(audio) must be exactly consistent (no fencepost drift)
    assert len(late.audio) == round((late.t_end - late.t_start) / FRAME_DUR_S) * FRAME_SAMPLES


# --- force-cut ----------------------------------------------------------------


def test_force_cut_emits_two_contiguous_segments_with_consecutive_seq() -> None:
    max_segment_s = 8 * FRAME_DUR_S  # force-cut after 8 frames of open segment
    min_speech_ms = 64  # 2 frames -> commits fast
    min_silence_ms = 320  # 10 frames

    # 2 frames to commit, then enough continued speech to cross max_segment_s
    # (commit happens with 2 pre-existing frames already in the segment, so 6
    # more speech frames triggers the cut at frame index 7), then a few more
    # speech frames in the reopened segment (staying well under its own
    # force-cut boundary), then real silence to close it naturally.
    probs = [0.9] * 2 + [0.9] * 6 + [0.9] * 3 + [0.1] * 10
    segmenter = SpeechSegmenter(
        _scripted(probs),
        min_speech_ms=min_speech_ms,
        min_silence_ms=min_silence_ms,
        speech_pad_ms=0,
        hop_s=100.0,
        max_segment_s=max_segment_s,
    )
    results = _run(segmenter, probs)
    finals = [s for s in results if s.final]

    assert len(finals) == 2
    assert finals[0].seq == 0
    assert finals[1].seq == 1
    # reopened segment starts exactly where the force-cut one ended: no gap.
    assert finals[1].t_start == pytest.approx(finals[0].t_end)


# --- flush ---------------------------------------------------------------


def test_flush_closes_open_segment_as_final() -> None:
    probs = [0.9] * 2 + [0.9] * 2  # commits at frame index 1 (min_speech=64ms=2 frames)
    segmenter = SpeechSegmenter(_scripted(probs), min_speech_ms=64, speech_pad_ms=0)
    live_results = _run(segmenter, probs)
    assert live_results == []  # nothing closed yet, still triggered

    flushed = segmenter.flush()
    assert len(flushed) == 1
    seg = flushed[0]
    assert seg.final is True
    assert seg.seq == 0
    assert seg.t_start == pytest.approx(0.0)
    assert seg.t_end == pytest.approx(len(probs) * FRAME_DUR_S)
    assert len(seg.audio) == len(probs) * FRAME_SAMPLES


def test_flush_is_idempotent_when_nothing_is_open() -> None:
    segmenter = SpeechSegmenter(_scripted([0.0] * 5))
    _run(segmenter, [0.0] * 5)
    assert segmenter.flush() == []
    assert segmenter.flush() == []


def test_flush_on_pending_but_uncommitted_speech_emits_nothing() -> None:
    # 3 frames above threshold but min_speech_ms needs 8 -> never committed.
    probs = [0.9] * 3
    segmenter = SpeechSegmenter(_scripted(probs), min_speech_ms=256)
    _run(segmenter, probs)
    assert segmenter.flush() == []


# --- energy clamp (pure helper) -----------------------------------------


def test_energy_of_silence_is_zero() -> None:
    assert _energy(np.zeros(FRAME_SAMPLES, dtype=np.float32)) == 0.0


def test_energy_of_empty_audio_is_zero() -> None:
    assert _energy(np.zeros(0, dtype=np.float32)) == 0.0


def test_energy_matches_rms_for_in_range_signal() -> None:
    audio = np.full(FRAME_SAMPLES, 0.3, dtype=np.float32)
    assert _energy(audio) == pytest.approx(0.3, abs=1e-6)


def test_energy_clamps_above_one() -> None:
    audio = np.full(FRAME_SAMPLES, 5.0, dtype=np.float32)
    assert _energy(audio) == 1.0


def test_energy_clamps_below_zero() -> None:
    audio = np.full(FRAME_SAMPLES, -5.0, dtype=np.float32)
    assert _energy(audio) == 1.0  # RMS of a constant negative signal is still positive magnitude
