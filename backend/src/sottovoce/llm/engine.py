"""Two-tier LLM translation engine: FAST (bare text) + REFINE (strict JSON).

SPEC §4 WP6, ADR-13 (memory guard: shrink context, then swap to the fallback
model), ADR-14 (deterministic sampling, ``temp=0``).

``mlx_lm`` and ``mlx.core`` are imported lazily, inside the small module-level
wrapper functions below (``_load``/``_generate``/``_stream_generate``/
``_make_sampler``/``_clear_cache``), rather than at module import time. Two reasons: (1) unit
tests run without any model downloaded and must not trigger a network call or
an ``mlx`` import merely by importing this module; (2) tests inject fake
model/generation behavior by monkeypatching these module-level wrappers
directly, which is simpler and more explicit than reaching into ``mlx_lm``
internals.
"""

import logging
from collections import deque
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any, cast

from sottovoce.config import CONTEXT_SEGMENTS, models_dir
from sottovoce.glossary import Glossary
from sottovoce.llm.contract import TranslationPair, parse_translation_json
from sottovoce.llm.prompts import fast_messages, refine_messages

logger = logging.getLogger(__name__)

_FAST_MAX_TOKENS_CAP = 256
_FAST_TOKENS_PER_INPUT_TOKEN = 2
_FAST_TOKENS_HEADROOM = 32

_REFINE_MAX_TOKENS_CAP = 512
_REFINE_TOKENS_PER_INPUT_TOKEN = 3
_REFINE_TOKENS_HEADROOM = 64

_FALLBACK_CHARS_PER_TOKEN = 3

# A path that is guaranteed not to exist (package-relative, never written by
# anything) so warmup() can pass Glossary() an always-empty glossary without
# touching the real app-support directory or Application Support I/O.
_WARMUP_GLOSSARY_PATH = Path(__file__).parent / ".warmup-empty-glossary.json"


def _load(path_or_repo: str) -> tuple[Any, Any]:
    """Lazily import mlx_lm and load a (model, tokenizer) pair.

    ``mlx_lm.load`` is typed to return a 3-tuple when ``return_config=True`` is
    passed; we never pass it, so the runtime result is always the 2-tuple —
    the cast documents that narrowing for mypy.
    """
    from mlx_lm import load as mlx_lm_load

    return cast("tuple[Any, Any]", mlx_lm_load(path_or_repo))


def _generate(
    model: Any,
    tokenizer: Any,
    *,
    prompt: Any,
    max_tokens: int,
    sampler: Any,
    verbose: bool = False,
) -> str:
    """Lazily import mlx_lm and run a single deterministic generation."""
    from mlx_lm import generate as mlx_lm_generate

    text: str = mlx_lm_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=verbose,
    )
    return text


def _stream_generate(
    model: Any,
    tokenizer: Any,
    *,
    prompt: Any,
    max_tokens: int,
    sampler: Any,
) -> Iterator[Any]:
    """Lazily import mlx_lm and stream a deterministic generation token-by-token.

    Yields ``mlx_lm`` ``GenerationResponse`` objects (one per decoded token;
    ``.text`` is that token's incremental text, ``.finish_reason`` is set on the
    final yield). Kept as a thin module-level wrapper -- like ``_generate`` -- so
    unit tests can inject a fake token stream by monkeypatching it directly.
    """
    from mlx_lm import stream_generate as mlx_lm_stream_generate

    yield from mlx_lm_stream_generate(
        model,
        tokenizer,
        prompt,
        max_tokens=max_tokens,
        sampler=sampler,
    )


def _make_sampler(*, temp: float) -> Any:
    """Lazily import mlx_lm's sampler factory."""
    from mlx_lm.sample_utils import make_sampler

    return make_sampler(temp=temp)


def _clear_cache() -> None:
    """Lazily import mlx.core and release the Metal allocator's free-list."""
    import mlx.core as mx

    mx.clear_cache()


def _resolve_model_path(repo_or_path: str) -> str:
    """Resolve a model identifier to a local dir or repo id (SPEC §4 model path resolution).

    An already-existing directory path (as the pipeline passes, resolved against
    ``--models-dir``) is used verbatim -- never re-resolved against the default
    ``models_dir()``, which would silently prefer a stale same-basename copy
    there. Only a bare repo id gets ``models_dir()/<basename>`` when present,
    else the id itself (dev convenience; offline is enforced via HF_HUB_OFFLINE).
    """
    if Path(repo_or_path).is_dir():
        return repo_or_path
    local_dir = models_dir() / Path(repo_or_path).name
    return str(local_dir) if local_dir.is_dir() else repo_or_path


def _token_count(tokenizer: Any, text: str) -> int:
    """Token count for ``text`` via the tokenizer, falling back to a char estimate."""
    encode = getattr(tokenizer, "encode", None)
    if encode is None:
        return len(text) // _FALLBACK_CHARS_PER_TOKEN
    try:
        return len(encode(text))
    except Exception:
        logger.debug("tokenizer.encode failed; falling back to char estimate", exc_info=True)
        return len(text) // _FALLBACK_CHARS_PER_TOKEN


class LLMEngine:
    """Owns the loaded MLX model(s), rolling context, and the two translate tiers."""

    def __init__(self, repo_or_path: str, fallback_repo_or_path: str) -> None:
        self._primary_id = _resolve_model_path(repo_or_path)
        self._fallback_id = _resolve_model_path(fallback_repo_or_path)
        self._active_id = self._primary_id
        self._context_limit = CONTEXT_SEGMENTS
        self._context: deque[TranslationPair] = deque(maxlen=self._context_limit)
        self._model, self._tokenizer = _load(self._primary_id)

    def warmup(self) -> None:
        """Run one throwaway FAST generation to pay first-call JIT/compile cost eagerly."""
        self.translate_fast("Buongiorno.", Glossary(_WARMUP_GLOSSARY_PATH))

    def translate_fast(self, it_text: str, glossary: Glossary) -> str:
        """RAW-tier translation: bare English text, no JSON, cheapest max_tokens budget."""
        messages = fast_messages(it_text, glossary.entries())
        prompt = self._tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        it_token_count = _token_count(self._tokenizer, it_text)
        max_tokens = min(
            _FAST_MAX_TOKENS_CAP,
            _FAST_TOKENS_PER_INPUT_TOKEN * it_token_count + _FAST_TOKENS_HEADROOM,
        )
        sampler = _make_sampler(temp=0.0)
        text = _generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        ).strip()
        return text if text else it_text

    def refine_steps(
        self, it_text: str, glossary: Glossary
    ) -> Generator[None, None, TranslationPair]:
        """REFINE-tier as a cooperative generator (ADR-7 preemption amendment).

        Builds the identical prompt/sampler/max_tokens as ``refine`` and drives
        ``mlx_lm``'s ``stream_generate`` token-by-token, yielding ``None`` after
        each token so the single inference worker can service a pending
        RAW/CONTROL/SHUTDOWN job between tokens instead of blocking on the full
        2-4 s generation. On completion (EOS or max_tokens) it parses the
        accumulated output via ``parse_translation_json`` with the same fallback
        semantics as ``refine`` (a parse failure falls back to a short, inline
        ``translate_fast``) and RETURNS the resulting ``TranslationPair`` as the
        generator's return value. ``mx.clear_cache()`` runs in a ``finally`` so
        it fires whether the generator runs to completion or is abandoned early
        (``close()``) by a preempting caller.
        """
        glossary_terms = glossary.entries()
        messages = refine_messages(it_text, list(self._context), glossary_terms)
        prompt = self._tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        it_token_count = _token_count(self._tokenizer, it_text)
        max_tokens = min(
            _REFINE_MAX_TOKENS_CAP,
            _REFINE_TOKENS_PER_INPUT_TOKEN * it_token_count + _REFINE_TOKENS_HEADROOM,
        )
        sampler = _make_sampler(temp=0.0)
        parts: list[str] = []
        try:
            for response in _stream_generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
            ):
                parts.append(response.text)
                yield
            pair = parse_translation_json("".join(parts))
            if pair is None:
                logger.debug("refine: JSON parse failed, falling back to translate_fast")
                return TranslationPair(it=it_text, en=self.translate_fast(it_text, glossary))
            return pair
        finally:
            _clear_cache()

    def refine(self, it_text: str, glossary: Glossary) -> TranslationPair:
        """REFINE-tier: strict-JSON (it, en) pair; never surfaces a parse failure to the caller.

        Thin blocking wrapper that drives ``refine_steps`` to completion -- kept
        so callers/tests wanting a single blocking call (rather than the
        cooperative, preemptible generator the inference worker uses) stay valid.
        """
        gen = self.refine_steps(it_text, glossary)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            pair: TranslationPair = stop.value
            return pair

    def push_context(self, pair: TranslationPair) -> None:
        """Append a refined pair to the rolling context (oldest dropped at maxlen)."""
        self._context.append(pair)

    def set_context_limit(self, n: int) -> None:
        """ADR-13 soft degrade: resize the context window, keeping only the newest ``n``."""
        limit = max(n, 0)
        self._context_limit = limit
        current = list(self._context)
        kept = current[len(current) - limit :] if limit > 0 else []
        self._context = deque(kept, maxlen=limit)

    def switch_to_fallback(self) -> None:
        """ADR-13 hard degrade: free the current model and load the fallback in its place.

        The fallback is loaded into locals *first*, then the primary is freed and
        rebound: a failed load (this runs precisely under RSS pressure) must leave
        the primary model intact and translating, not brick the engine. The
        transient two-model peak is accepted.
        """
        model, tokenizer = _load(self._fallback_id)
        del self._model
        del self._tokenizer
        _clear_cache()
        self._model = model
        self._tokenizer = tokenizer
        self._active_id = self._fallback_id

    @property
    def active_model(self) -> str:
        """Resolved identifier (local path or repo id) of the currently loaded model."""
        return self._active_id
