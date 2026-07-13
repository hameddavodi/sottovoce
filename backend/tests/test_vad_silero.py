"""Tests for vad/silero.py (SPEC §4 WP2, ADR-1, ADR-4): SileroVAD via raw onnxruntime.

Shape/dtype validation is tested against the pure ``_validate_frame`` helper so
it runs without any onnx session (no model required). The real-model behavior
(speech vs. silence discrimination, reset() determinism) is exercised in a
``@pytest.mark.integration`` test, auto-skipped when the asset is absent.
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from sottovoce.config import FRAME_SAMPLES, SAMPLE_RATE
from sottovoce.vad.silero import SileroVAD, _validate_frame, default_onnx_path

MODEL_PATH = default_onnx_path()


def test_default_onnx_path_points_inside_vad_package() -> None:
    path = default_onnx_path()
    assert path.name == "silero_vad.onnx"
    assert path.parent.name == "vad"


def test_validate_frame_accepts_correct_shape_and_dtype() -> None:
    _validate_frame(np.zeros(FRAME_SAMPLES, dtype=np.float32))  # must not raise


def test_validate_frame_rejects_wrong_length() -> None:
    with pytest.raises(ValueError, match="shape"):
        _validate_frame(np.zeros(256, dtype=np.float32))


def test_validate_frame_rejects_extra_dimension() -> None:
    with pytest.raises(ValueError, match="shape"):
        _validate_frame(np.zeros((1, FRAME_SAMPLES), dtype=np.float32))


def test_validate_frame_rejects_float64() -> None:
    with pytest.raises(ValueError, match="float32"):
        _validate_frame(np.zeros(FRAME_SAMPLES, dtype=np.float64))


def test_validate_frame_rejects_int16() -> None:
    with pytest.raises(ValueError, match="float32"):
        _validate_frame(np.zeros(FRAME_SAMPLES, dtype=np.int16))


# --- integration: exercises the real downloaded onnx model -----------------


def _silence(seconds: float) -> NDArray[np.float32]:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def _vowel_like(
    seconds: float, seed: int, f0: float = 120.0, mod_hz: float = 4.0
) -> NDArray[np.float32]:
    """A synthesized speech-like signal: a pitched harmonic stack (fundamental +
    11 harmonics, random phases) shaped by a syllabic amplitude envelope — the
    same building blocks (periodicity + formant-ish harmonic content + a slow
    envelope) that make real voiced speech acoustically distinct from noise or
    silence, so it reliably drives Silero's speech probability up.
    """
    n = int(seconds * SAMPLE_RATE)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SAMPLE_RATE
    n_harmonics = 12
    signal = np.zeros(n)
    for k in range(1, n_harmonics + 1):
        phase = rng.uniform(0, 2 * np.pi)
        signal += (1.0 / k) * np.sin(2 * np.pi * f0 * k * t + phase)
    signal = signal / np.max(np.abs(signal))
    envelope = 0.2 + 0.8 * np.clip(np.sin(2 * np.pi * mod_hz * t - np.pi / 2), 0, None)
    jitter = 1.0 + 0.02 * rng.standard_normal(n)
    return (signal * envelope * 0.4 * jitter).astype(np.float32)


def _frames(audio: NDArray[np.float32]) -> list[NDArray[np.float32]]:
    n_frames = len(audio) // FRAME_SAMPLES
    return [audio[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES] for i in range(n_frames)]


@pytest.mark.integration
@pytest.mark.skipif(not MODEL_PATH.exists(), reason="silero_vad.onnx not downloaded")
def test_speech_like_signal_scores_higher_than_silence() -> None:
    vad = SileroVAD(MODEL_PATH)

    vad.reset()
    silence_probs = [vad(f) for f in _frames(_silence(1.0))]

    vad.reset()
    speech_probs = [vad(f) for f in _frames(_vowel_like(1.0, seed=7))]

    assert all(p < 0.3 for p in silence_probs)
    mean_silence = sum(silence_probs) / len(silence_probs)
    mean_speech = sum(speech_probs) / len(speech_probs)
    assert mean_speech > mean_silence + 0.3


@pytest.mark.integration
@pytest.mark.skipif(not MODEL_PATH.exists(), reason="silero_vad.onnx not downloaded")
def test_reset_reproduces_identical_prob_sequence() -> None:
    vad = SileroVAD(MODEL_PATH)
    frames = _frames(_vowel_like(1.0, seed=11))

    vad.reset()
    first = [vad(f) for f in frames]
    vad.reset()
    second = [vad(f) for f in frames]

    assert first == second


@pytest.mark.integration
@pytest.mark.skipif(not MODEL_PATH.exists(), reason="silero_vad.onnx not downloaded")
def test_call_raises_on_bad_frame_with_real_session() -> None:
    vad = SileroVAD(MODEL_PATH)
    with pytest.raises(ValueError):
        vad(np.zeros(100, dtype=np.float32))
