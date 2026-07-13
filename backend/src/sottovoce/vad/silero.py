"""Silero VAD inference via raw onnxruntime — no torch (ADR-1, ADR-4).

Reimplements the official ``OnnxWrapper.__call__`` streaming contract: each
call feeds ``concat(64-sample rolling context, 512-sample frame)`` through the
ONNX graph together with the recurrent ``state`` and a fixed ``sr`` scalar,
then folds the returned state and the tail of the fed samples back in as the
context/state for the next call.
"""

import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from sottovoce.config import CONTEXT_SAMPLES, FRAME_SAMPLES, SAMPLE_RATE

logger = logging.getLogger(__name__)

_STATE_SHAPE = (2, 1, 128)


def default_onnx_path() -> Path:
    """Package-local path to the downloaded Silero VAD ONNX model."""
    return Path(__file__).parent / "silero_vad.onnx"


def _validate_frame(frame: NDArray[np.float32]) -> None:
    """Raise ValueError unless ``frame`` is exactly FRAME_SAMPLES float32 samples."""
    if frame.shape != (FRAME_SAMPLES,):
        raise ValueError(f"frame must have shape ({FRAME_SAMPLES},), got {frame.shape}")
    if frame.dtype != np.float32:
        raise ValueError(f"frame must be float32, got dtype {frame.dtype}")


class SileroVAD:
    """Streaming Silero VAD: feed exactly FRAME_SAMPLES @ SAMPLE_RATE, get a speech prob back."""

    def __init__(self, onnx_path: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self._state: NDArray[np.float32] = np.zeros(_STATE_SHAPE, dtype=np.float32)
        self._context: NDArray[np.float32] = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        logger.debug("loaded Silero VAD session from %s", onnx_path)

    def __call__(self, frame: NDArray[np.float32]) -> float:
        _validate_frame(frame)
        x = np.concatenate([self._context, frame.reshape(1, -1)], axis=1)
        outputs = self._session.run(None, {"input": x, "state": self._state, "sr": self._sr})
        prob, state = outputs
        self._state = np.asarray(state, dtype=np.float32)
        self._context = x[:, -CONTEXT_SAMPLES:]
        return float(np.asarray(prob).reshape(-1)[0])

    def reset(self) -> None:
        """Zero the recurrent state and rolling context (new utterance / stream)."""
        self._state = np.zeros(_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
