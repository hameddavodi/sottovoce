"""Shared constants, filesystem paths, and runtime settings (SPEC §4).

This module is a spec artifact: every value here is fixed by docs/SPEC.md.
Do not modify without a Directive-approved spec change.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

SAMPLE_RATE: Final = 16000
FRAME_SAMPLES: Final = 512  # 32 ms @ 16 kHz (ADR-1)
CONTEXT_SAMPLES: Final = 64  # silero rolling context
HOP_SECONDS: Final = 0.5  # partial-transcription cadence during speech
MAX_SEGMENT_SECONDS: Final = 12.0  # force-cut long monologues
MIN_SPEECH_MS: Final = 250
MIN_SILENCE_MS: Final = 550  # conversational Italian end-of-utterance
SPEECH_PAD_MS: Final = 100
VAD_THRESHOLD: Final = 0.5  # exit threshold = VAD_THRESHOLD - 0.15
RAW_WINDOW_SECONDS: Final = 6.0  # partials transcribe only the last N seconds
CONTEXT_SEGMENTS: Final = 15  # LLM rolling context pairs
CONTEXT_SEGMENTS_DEGRADED: Final = 4
RSS_SOFT_MB: Final = 8000
RSS_HARD_MB: Final = 9000
MEMORY_CHECK_SECONDS: Final = 5.0
REFINE_QUEUE_MAX: Final = 3
REFINE_MAX_WAIT_SECONDS: Final = 3.0  # aging: overdue REFINE outranks RAW (ADR-7 amendment)
STOP_DRAIN_TIMEOUT_SECONDS: Final = 30.0  # max wait for refine backlog drain before `stopped`

ASR_REPO: Final = "mlx-community/whisper-large-v3-turbo-8bit"
LLM_REPO: Final = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
LLM_FALLBACK_REPO: Final = "mlx-community/Llama-3.2-3B-Instruct-4bit"

VERSION: Final = "1.1.0"


def app_support_dir() -> Path:
    """Return ~/Library/Application Support/SottoVoce, creating it on demand."""
    path = Path.home() / "Library" / "Application Support" / "SottoVoce"
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    """Return the model storage directory, creating it on demand."""
    path = app_support_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def glossary_path() -> Path:
    """Return the glossary JSON path (file may not exist yet)."""
    return app_support_dir() / "glossary.json"


def logs_dir() -> Path:
    """Return the log directory, creating it on demand."""
    path = app_support_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class Settings:
    """Daemon runtime settings, built from argv by cli.py."""

    models_dir: Path
    log_level: str = "INFO"
    port: int = 0  # 0 = ephemeral
