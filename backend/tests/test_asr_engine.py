"""Tests for asr/engine.py (SPEC §4 WP5, ADR-14): ASREngine over mlx_whisper.transcribe.

``mlx_whisper.transcribe`` is monkeypatched module-wide for every unit test
(engine.py imports the module lazily inside ``transcribe()``, so patching the
already-imported ``mlx_whisper`` module object's attribute is visible to
that later local import). A real-model integration test is included,
auto-skipped when the ASR model directory has not been downloaded.
"""

from pathlib import Path
from typing import Any

import mlx_whisper
import numpy as np
import pytest
from numpy.typing import NDArray

from sottovoce.asr.engine import ASREngine, ASRResult, _reduce_result
from sottovoce.config import ASR_REPO, SAMPLE_RATE, models_dir

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return tmp_path


class _CapturedCall:
    """Records the args/kwargs of the most recent captured transcribe() call."""

    def __init__(self) -> None:
        self.audio: NDArray[np.float32] | None = None
        self.kwargs: dict[str, Any] = {}
        self.call_count = 0


def _install_fake_transcribe(
    monkeypatch: pytest.MonkeyPatch, result: dict[str, Any]
) -> _CapturedCall:
    captured = _CapturedCall()

    def fake_transcribe(audio: NDArray[np.float32], **kwargs: Any) -> dict[str, Any]:
        captured.audio = audio
        captured.kwargs = kwargs
        captured.call_count += 1
        return result

    monkeypatch.setattr(mlx_whisper, "transcribe", fake_transcribe)
    return captured


def _canned_result(text: str = "ciao") -> dict[str, Any]:
    return {
        "text": text,
        "segments": [
            {
                "id": 0,
                "seek": 0,
                "start": 0.0,
                "end": 1.0,
                "text": text,
                "tokens": [1, 2, 3],
                "temperature": 0.0,
                "avg_logprob": -0.2,
                "compression_ratio": 1.0,
                "no_speech_prob": 0.05,
            }
        ],
        "language": "it",
    }


# ---------------------------------------------------------------------------
# path_or_hf_repo resolution (__init__)
# ---------------------------------------------------------------------------


def test_init_uses_local_dir_when_it_exists(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_dir = models_dir() / "whisper-large-v3-turbo-8bit"
    local_dir.mkdir(parents=True)

    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    captured = _install_fake_transcribe(monkeypatch, _canned_result())
    engine.transcribe(np.zeros(10, dtype=np.float32))

    assert captured.kwargs["path_or_hf_repo"] == str(local_dir)


def test_init_falls_back_to_repo_id_when_local_dir_absent(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    captured = _install_fake_transcribe(monkeypatch, _canned_result())
    engine.transcribe(np.zeros(10, dtype=np.float32))

    assert captured.kwargs["path_or_hf_repo"] == "mlx-community/whisper-large-v3-turbo-8bit"


def test_init_uses_explicit_directory_path_verbatim_over_default_dir_copy(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fully resolved path (as the pipeline passes, keyed to --models-dir)
    must be used as given -- never re-resolved against the default models_dir(),
    which would silently load a stale same-basename copy there."""
    (models_dir() / "whisper-large-v3-turbo-8bit").mkdir(parents=True)  # stale default copy
    custom = fake_home / "custom-models" / "whisper-large-v3-turbo-8bit"
    custom.mkdir(parents=True)

    engine = ASREngine(str(custom))
    captured = _install_fake_transcribe(monkeypatch, _canned_result())
    engine.transcribe(np.zeros(10, dtype=np.float32))

    assert captured.kwargs["path_or_hf_repo"] == str(custom)


# ---------------------------------------------------------------------------
# transcribe(): exact kwargs per SPEC §4
# ---------------------------------------------------------------------------


def test_transcribe_calls_mlx_whisper_with_exact_spec_kwargs(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    captured = _install_fake_transcribe(monkeypatch, _canned_result())
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)

    engine.transcribe(audio, prev_text="ciao")

    assert captured.call_count == 1
    assert captured.audio is audio
    assert captured.kwargs == {
        "path_or_hf_repo": "mlx-community/whisper-large-v3-turbo-8bit",
        "language": "it",
        "task": "transcribe",
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
        "initial_prompt": "ciao",
        "verbose": None,
        "fp16": True,
    }


def test_transcribe_prev_text_none_passes_none_initial_prompt(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    captured = _install_fake_transcribe(monkeypatch, _canned_result())

    engine.transcribe(np.zeros(10, dtype=np.float32))

    assert captured.kwargs["initial_prompt"] is None


def test_transcribe_prev_text_under_200_chars_passes_through_unchanged(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    captured = _install_fake_transcribe(monkeypatch, _canned_result())
    short_text = "a" * 150

    engine.transcribe(np.zeros(10, dtype=np.float32), prev_text=short_text)

    assert captured.kwargs["initial_prompt"] == short_text


def test_transcribe_prev_text_truncated_to_last_200_chars(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    captured = _install_fake_transcribe(monkeypatch, _canned_result())
    long_text = "x" * 50 + "y" * 200  # 250 chars total; last 200 are all "y"

    engine.transcribe(np.zeros(10, dtype=np.float32), prev_text=long_text)

    initial_prompt = captured.kwargs["initial_prompt"]
    assert initial_prompt == long_text[-200:]
    assert len(initial_prompt) == 200
    assert initial_prompt == "y" * 200


def test_transcribe_prev_text_exactly_200_chars_unchanged(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    captured = _install_fake_transcribe(monkeypatch, _canned_result())
    text_200 = "z" * 200

    engine.transcribe(np.zeros(10, dtype=np.float32), prev_text=text_200)

    assert captured.kwargs["initial_prompt"] == text_200


# ---------------------------------------------------------------------------
# warmup()
# ---------------------------------------------------------------------------


def test_warmup_calls_transcribe_with_16000_zeros(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    captured = _install_fake_transcribe(monkeypatch, _canned_result())

    engine.warmup()

    assert captured.call_count == 1
    assert captured.audio is not None
    assert captured.audio.shape == (16000,)
    assert captured.audio.dtype == np.float32
    assert np.all(captured.audio == 0.0)
    assert captured.kwargs["initial_prompt"] is None


# ---------------------------------------------------------------------------
# result reduction: text join + duration-weighted averaging
# ---------------------------------------------------------------------------


def test_reduce_result_joins_and_strips_segment_texts() -> None:
    raw = {
        "segments": [
            {
                "text": "  Ciao ",
                "start": 0.0,
                "end": 1.0,
                "avg_logprob": -0.1,
                "no_speech_prob": 0.1,
            },
            {
                "text": "come stai ",
                "start": 1.0,
                "end": 2.0,
                "avg_logprob": -0.1,
                "no_speech_prob": 0.1,
            },
        ]
    }
    result = _reduce_result(raw)
    assert result.text == "Ciao come stai"


def test_reduce_result_weighted_average_hand_computed() -> None:
    # weights: 2.0 and 1.0 (total 3.0)
    # avg_logprob: (2*-0.2 + 1*-0.5) / 3 = -0.9 / 3 = -0.3
    # no_speech_prob: (2*0.1 + 1*0.3) / 3 = 0.5 / 3 = 0.16666...
    raw = {
        "segments": [
            {"text": "Ciao", "start": 0.0, "end": 2.0, "avg_logprob": -0.2, "no_speech_prob": 0.1},
            {
                "text": "come stai",
                "start": 2.0,
                "end": 3.0,
                "avg_logprob": -0.5,
                "no_speech_prob": 0.3,
            },
        ]
    }
    result = _reduce_result(raw)
    assert result.text == "Ciao come stai"
    assert result.avg_logprob == pytest.approx(-0.3)
    assert result.no_speech_prob == pytest.approx(1.0 / 6.0)


def test_reduce_result_falls_back_to_unweighted_mean_on_zero_duration_segments() -> None:
    # both durations are 0 -> unweighted mean:
    # avg_logprob=(-0.2-0.6)/2=-0.4, no_speech=(0.1+0.5)/2=0.3
    raw = {
        "segments": [
            {"text": "a", "start": 0.0, "end": 0.0, "avg_logprob": -0.2, "no_speech_prob": 0.1},
            {"text": "b", "start": 0.0, "end": 0.0, "avg_logprob": -0.6, "no_speech_prob": 0.5},
        ]
    }
    result = _reduce_result(raw)
    assert result.avg_logprob == pytest.approx(-0.4)
    assert result.no_speech_prob == pytest.approx(0.3)


def test_reduce_result_falls_back_to_unweighted_mean_on_negative_duration_segment() -> None:
    # one segment has end < start (bad data) -> guard falls back for all segments
    raw = {
        "segments": [
            {"text": "a", "start": 5.0, "end": 3.0, "avg_logprob": -0.2, "no_speech_prob": 0.1},
            {"text": "b", "start": 3.0, "end": 4.0, "avg_logprob": -0.6, "no_speech_prob": 0.5},
        ]
    }
    result = _reduce_result(raw)
    assert result.avg_logprob == pytest.approx((-0.2 + -0.6) / 2)
    assert result.no_speech_prob == pytest.approx((0.1 + 0.5) / 2)


def test_reduce_result_empty_segments_yields_maximally_unreliable_result() -> None:
    result = _reduce_result({"segments": []})
    assert result == ASRResult(text="", avg_logprob=0.0, no_speech_prob=1.0)


def test_reduce_result_missing_segments_key_treated_as_empty() -> None:
    result = _reduce_result({"text": "", "language": "it"})
    assert result == ASRResult(text="", avg_logprob=0.0, no_speech_prob=1.0)


def test_transcribe_returns_reduced_result_from_canned_dict(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    _install_fake_transcribe(monkeypatch, _canned_result("ciao come stai"))

    result = engine.transcribe(np.zeros(10, dtype=np.float32))

    assert result == ASRResult(text="ciao come stai", avg_logprob=-0.2, no_speech_prob=0.05)


# ---------------------------------------------------------------------------
# is_reliable(): boundary conditions
# ---------------------------------------------------------------------------


def test_is_reliable_true_for_good_result(fake_home: Path) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    assert engine.is_reliable(ASRResult(text="ciao", avg_logprob=-0.5, no_speech_prob=0.2)) is True


def test_is_reliable_no_speech_prob_exactly_0_6_is_reliable(fake_home: Path) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    assert engine.is_reliable(ASRResult(text="ciao", avg_logprob=-0.5, no_speech_prob=0.6)) is True


def test_is_reliable_no_speech_prob_above_0_6_is_unreliable(fake_home: Path) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    result = ASRResult(text="ciao", avg_logprob=-0.5, no_speech_prob=0.61)
    assert engine.is_reliable(result) is False


def test_is_reliable_avg_logprob_exactly_neg_1_is_reliable(fake_home: Path) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    assert engine.is_reliable(ASRResult(text="ciao", avg_logprob=-1.0, no_speech_prob=0.2)) is True


def test_is_reliable_avg_logprob_below_neg_1_is_unreliable(fake_home: Path) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    result = ASRResult(text="ciao", avg_logprob=-1.01, no_speech_prob=0.2)
    assert engine.is_reliable(result) is False


def test_is_reliable_empty_text_is_unreliable(fake_home: Path) -> None:
    engine = ASREngine("mlx-community/whisper-large-v3-turbo-8bit")
    assert engine.is_reliable(ASRResult(text="", avg_logprob=-0.1, no_speech_prob=0.1)) is False


# ---------------------------------------------------------------------------
# integration: exercises the real downloaded model
# ---------------------------------------------------------------------------

_MODEL_DIR = models_dir() / "whisper-large-v3-turbo-8bit"


@pytest.mark.integration
@pytest.mark.skipif(not _MODEL_DIR.exists(), reason="whisper-large-v3-turbo-8bit not downloaded")
def test_real_model_transcribes_silence_without_crashing() -> None:
    engine = ASREngine(ASR_REPO)
    engine.warmup()
    result = engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert isinstance(result.text, str)
    assert isinstance(result.avg_logprob, float)
    assert isinstance(result.no_speech_prob, float)
