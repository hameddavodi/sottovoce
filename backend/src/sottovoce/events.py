"""Shared event dataclasses passed between pipeline stages and the WS server (SPEC §4).

This module is a spec artifact: shapes are fixed by docs/SPEC.md.
Serialization lives in server/protocol.py, not here.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AudioDevice:
    """One avfoundation audio input device."""

    index: int
    name: str


@dataclass(frozen=True)
class SpeechSegment:
    """A (possibly still-growing) speech segment emitted by the segmenter.

    ``final=False`` marks a partial snapshot of an ongoing utterance emitted on
    the hop cadence; ``final=True`` marks the completed, padded utterance.
    """

    seq: int
    audio: NDArray[np.float32]
    t_start: float
    t_end: float
    energy: float  # mean RMS, clamped 0..1
    final: bool


@dataclass(frozen=True)
class Subtitle:
    """A subtitle event ready for broadcast."""

    seq: int
    tier: Literal["raw", "refined"]
    it: str
    en: str
    t_start: float
    t_end: float
    speaker_energy: float


@dataclass(frozen=True)
class MemoryStatus:
    """Memory-guard status snapshot."""

    rss_mb: int
    level: Literal["ok", "degraded_context", "degraded_model"]
