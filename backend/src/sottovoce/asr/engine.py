"""mlx-whisper transcription engine (SPEC §4 WP5, ADR-14).

``mlx_whisper`` is imported lazily inside ``transcribe()`` rather than at
module level: importing it eagerly would (indirectly, via ``mlx``) touch the
Metal device as soon as this module loads, which breaks on machines/CI
without a GPU and makes unit tests import-order-sensitive. Deferring the
import to call time means module import stays a pure, side-effect-free
operation, and unit tests can monkeypatch ``mlx_whisper.transcribe`` (the
module object is cached in ``sys.modules`` after the first real import, so
the patched attribute is visible to every subsequent local ``import
mlx_whisper`` in this module) without ever touching the GPU.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sottovoce.config import SAMPLE_RATE, models_dir

logger = logging.getLogger(__name__)

_INITIAL_PROMPT_MAX_CHARS = 200  # ADR-14: initial_prompt is the tail of the previous transcript


@dataclass(frozen=True)
class ASRResult:
    """Reduced transcription result for one audio segment."""

    text: str
    avg_logprob: float
    no_speech_prob: float


def _reduce_result(raw: dict[str, Any]) -> ASRResult:
    """Collapse mlx_whisper's per-segment output into a single ``ASRResult``.

    Segment texts are stripped and joined with single spaces. ``avg_logprob``
    and ``no_speech_prob`` are averaged across segments weighted by segment
    duration (``end - start``); a non-positive total duration, or any single
    segment with a non-positive duration, falls back to an unweighted mean
    rather than risk a zero-division or a nonsensical negative weight. An
    empty segment list yields an empty, maximally-unreliable result.
    """
    segments: list[dict[str, Any]] = raw.get("segments") or []
    if not segments:
        return ASRResult(text="", avg_logprob=0.0, no_speech_prob=1.0)

    texts = [str(segment["text"]).strip() for segment in segments]
    text = " ".join(t for t in texts if t)

    durations = [float(segment["end"]) - float(segment["start"]) for segment in segments]
    logprobs = [float(segment["avg_logprob"]) for segment in segments]
    no_speech_probs = [float(segment["no_speech_prob"]) for segment in segments]
    total_duration = sum(durations)

    if total_duration <= 0.0 or any(duration <= 0.0 for duration in durations):
        avg_logprob = sum(logprobs) / len(logprobs)
        no_speech_prob = sum(no_speech_probs) / len(no_speech_probs)
    else:
        avg_logprob = (
            sum(d * lp for d, lp in zip(durations, logprobs, strict=True)) / total_duration
        )
        no_speech_prob = (
            sum(d * p for d, p in zip(durations, no_speech_probs, strict=True)) / total_duration
        )

    return ASRResult(text=text, avg_logprob=avg_logprob, no_speech_prob=no_speech_prob)


class ASREngine:
    """Wraps ``mlx_whisper.transcribe`` for the pinned large-v3-turbo-8bit model."""

    def __init__(self, model_repo_or_path: str) -> None:
        """Resolve and store the model identifier; the model itself loads lazily.

        mlx-whisper's own ``ModelHolder`` (module-level singleton cache
        keyed by this identifier string) loads and caches the model on the
        first ``transcribe()`` call — nothing is loaded here.

        An already-existing directory (as the pipeline passes, resolved against
        ``--models-dir``) is used verbatim -- never re-resolved against the
        default ``models_dir()``, which would silently prefer a stale
        same-basename copy there. Only a bare repo id gets basename resolution.
        """
        if Path(model_repo_or_path).is_dir():
            self._path_or_hf_repo = model_repo_or_path
        else:
            local_dir = models_dir() / Path(model_repo_or_path).name
            self._path_or_hf_repo = str(local_dir) if local_dir.is_dir() else model_repo_or_path
        logger.info("ASR engine configured with path_or_hf_repo=%s", self._path_or_hf_repo)

    def warmup(self) -> None:
        """Transcribe 1.0 s of silence to force the model load + kernel compile."""
        logger.info("warming up ASR engine")
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def transcribe(self, audio: NDArray[np.float32], *, prev_text: str | None = None) -> ASRResult:
        """Transcribe ``audio`` (float32 mono 16 kHz in [-1, 1]) to Italian text.

        ``prev_text`` (if given) is truncated to its last 200 characters
        before being passed as ``initial_prompt`` (ADR-14).
        """
        import mlx_whisper

        initial_prompt = (
            prev_text[-_INITIAL_PROMPT_MAX_CHARS:] if prev_text is not None else None
        )
        raw: dict[str, Any] = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self._path_or_hf_repo,
            language="it",
            task="transcribe",
            temperature=0.0,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            initial_prompt=initial_prompt,
            verbose=None,
            fp16=True,
        )
        return _reduce_result(raw)

    def is_reliable(self, r: ASRResult) -> bool:
        """False when the transcript is empty or the model signals low confidence."""
        if not r.text:
            return False
        if r.no_speech_prob > 0.6:
            return False
        return not r.avg_logprob < -1.0
