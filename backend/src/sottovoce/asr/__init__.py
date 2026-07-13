"""ASR package: mlx-whisper transcription engine + overlap dedup (SPEC §4 WP5)."""

from sottovoce.asr.dedup import dedup_overlap
from sottovoce.asr.engine import ASREngine, ASRResult

__all__ = ["ASREngine", "ASRResult", "dedup_overlap"]
