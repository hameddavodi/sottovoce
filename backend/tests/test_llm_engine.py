"""Tests for llm/engine.py (SPEC §4 WP6, ADR-13, ADR-14): LLMEngine two-tier translation.

No real model is loaded: ``mlx_lm``/``mlx.core`` are lazily imported inside
module-level wrapper functions (``_load``, ``_generate``, ``_make_sampler``,
``_clear_cache``) that this suite monkeypatches directly, per the WP6 test
injection contract. Fake model/tokenizer objects stand in for the real MLX
objects; the fake tokenizer's ``apply_chat_template`` returns ``list[int]``
and ``encode`` returns ``list[int]`` (one "token" per character, so
max_tokens math is easy to verify exactly).
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from sottovoce.config import LLM_FALLBACK_REPO, LLM_REPO, models_dir
from sottovoce.glossary import Glossary
from sottovoce.llm import engine as engine_module
from sottovoce.llm.contract import TranslationPair
from sottovoce.llm.engine import LLMEngine

# ---------------------------------------------------------------------------
# fakes for the mlx_lm / mlx.core boundary
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    def __init__(self, label: str) -> None:
        self.label = label
        self.template_calls: list[list[dict[str, str]]] = []

    def apply_chat_template(
        self, messages: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> list[int]:
        self.template_calls.append(messages)
        return [1, 2, 3]

    def encode(self, text: str) -> list[int]:
        return list(range(len(text)))  # one "token" per character: deterministic


class _FakeModel:
    def __init__(self, label: str) -> None:
        self.label = label


@dataclass
class _StreamResponse:
    """Stand-in for mlx_lm's per-token ``GenerationResponse`` (only ``.text`` is
    read by ``refine_steps``)."""

    text: str
    finish_reason: str | None = None


@dataclass
class _GenerateCall:
    model: Any
    tokenizer: Any
    prompt: Any
    max_tokens: int
    sampler: Any
    verbose: bool


class _EngineFakes:
    """Records calls into the module-level wrappers LLMEngine calls for injection."""

    def __init__(self) -> None:
        self.load_calls: list[str] = []
        self.generate_calls: list[_GenerateCall] = []
        self.sampler_calls: list[float] = []
        self.clear_cache_calls = 0
        self.tokenizers: dict[str, _FakeTokenizer] = {}
        self._generate_script: list[str] = []
        self.raise_on_load: Exception | None = None

    def load(self, path_or_repo: str) -> tuple[_FakeModel, _FakeTokenizer]:
        self.load_calls.append(path_or_repo)
        if self.raise_on_load is not None:
            raise self.raise_on_load
        tokenizer = _FakeTokenizer(path_or_repo)
        self.tokenizers[path_or_repo] = tokenizer
        return _FakeModel(path_or_repo), tokenizer

    def make_sampler(self, *, temp: float) -> str:
        self.sampler_calls.append(temp)
        return f"sampler(temp={temp})"

    def clear_cache(self) -> None:
        self.clear_cache_calls += 1

    def script_generate(self, *outputs: str) -> None:
        self._generate_script.extend(outputs)

    def generate(
        self,
        model: Any,
        tokenizer: Any,
        *,
        prompt: Any,
        max_tokens: int,
        sampler: Any,
        verbose: bool = False,
    ) -> str:
        self.generate_calls.append(
            _GenerateCall(model, tokenizer, prompt, max_tokens, sampler, verbose)
        )
        if self._generate_script:
            return self._generate_script.pop(0)
        return '{"it": "default-it", "en": "default-en"}'

    def stream_generate(
        self,
        model: Any,
        tokenizer: Any,
        *,
        prompt: Any,
        max_tokens: int,
        sampler: Any,
    ) -> Iterator[_StreamResponse]:
        """Fake ``_stream_generate``: records the call like ``generate`` (so the
        refine max_tokens/count assertions keep working) then streams the next
        scripted output one character per token, so ``refine_steps`` yields more
        than once and the joined text round-trips through ``parse_translation_json``."""
        self.generate_calls.append(
            _GenerateCall(model, tokenizer, prompt, max_tokens, sampler, False)
        )
        output = self._generate_script.pop(0) if self._generate_script else (
            '{"it": "default-it", "en": "default-en"}'
        )
        for ch in output:
            yield _StreamResponse(text=ch)


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _EngineFakes:
    f = _EngineFakes()
    monkeypatch.setattr(engine_module, "_load", f.load)
    monkeypatch.setattr(engine_module, "_generate", f.generate)
    monkeypatch.setattr(engine_module, "_stream_generate", f.stream_generate)
    monkeypatch.setattr(engine_module, "_make_sampler", f.make_sampler)
    monkeypatch.setattr(engine_module, "_clear_cache", f.clear_cache)
    monkeypatch.setattr(engine_module, "models_dir", lambda: tmp_path)
    return f


def _make_glossary(tmp_path: Path, entries: list[dict[str, object]], name: str = "g") -> Glossary:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    return Glossary(path)


# A path that can never exist, for tests that need an empty Glossary but don't
# otherwise need tmp_path — mirrors engine.py's own _WARMUP_GLOSSARY_PATH trick.
_EMPTY_GLOSSARY_PATH = Path(__file__).parent / ".empty-glossary-fixture.json"


def _empty_glossary() -> Glossary:
    return Glossary(_EMPTY_GLOSSARY_PATH)


# ---------------------------------------------------------------------------
# __init__ / model path resolution / active_model
# ---------------------------------------------------------------------------


def test_init_eagerly_loads_primary_model_by_repo_id_when_no_local_dir(
    fakes: _EngineFakes,
) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    assert fakes.load_calls == ["primary-repo"]
    assert engine.active_model == "primary-repo"


def test_init_resolves_local_dir_when_it_exists(fakes: _EngineFakes, tmp_path: Path) -> None:
    (tmp_path / "primary-repo").mkdir()
    engine = LLMEngine("org/primary-repo", "org/fallback-repo")
    expected = str(tmp_path / "primary-repo")
    assert fakes.load_calls == [expected]
    assert engine.active_model == expected


def test_init_uses_explicit_directory_path_verbatim_over_default_dir_copy(
    fakes: _EngineFakes, tmp_path: Path
) -> None:
    """A fully resolved path (as the pipeline passes, keyed to --models-dir)
    must be used as given -- never re-resolved against the default models_dir(),
    which would silently load a stale same-basename copy there."""
    (tmp_path / "primary-repo").mkdir()  # stale copy under the default models_dir()
    custom = tmp_path / "custom" / "primary-repo"
    custom.mkdir(parents=True)

    engine = LLMEngine(str(custom), "org/fallback-repo")

    assert fakes.load_calls == [str(custom)]
    assert engine.active_model == str(custom)


# ---------------------------------------------------------------------------
# translate_fast: sampler, max_tokens math, empty-output fallback
# ---------------------------------------------------------------------------


def test_translate_fast_constructs_temp_zero_sampler_and_uses_it(fakes: _EngineFakes) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    fakes.script_generate("Ciao translated")
    engine.translate_fast("Ciao", _empty_glossary())
    assert fakes.sampler_calls == [0.0]
    assert fakes.generate_calls[-1].sampler == "sampler(temp=0.0)"


def test_translate_fast_max_tokens_math(fakes: _EngineFakes) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    fakes.script_generate("Ciao translated")
    engine.translate_fast("Ciao", _empty_glossary())  # encode("Ciao") -> 4 tokens
    assert fakes.generate_calls[-1].max_tokens == min(256, 2 * 4 + 32)


def test_translate_fast_max_tokens_capped_at_256(fakes: _EngineFakes) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    fakes.script_generate("output")
    engine.translate_fast("x" * 200, _empty_glossary())  # 2*200+32 = 432 > 256
    assert fakes.generate_calls[-1].max_tokens == 256


def test_translate_fast_strips_generated_text(fakes: _EngineFakes) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    fakes.script_generate("  Hello there  \n")
    assert engine.translate_fast("Ciao", _empty_glossary()) == "Hello there"


def test_translate_fast_empty_output_falls_back_to_it_text(fakes: _EngineFakes) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    fakes.script_generate("   ")
    assert engine.translate_fast("Ciao", _empty_glossary()) == "Ciao"


def test_translate_fast_generate_called_with_verbose_false(fakes: _EngineFakes) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    fakes.script_generate("out")
    engine.translate_fast("Ciao", _empty_glossary())
    assert fakes.generate_calls[-1].verbose is False


def test_token_count_falls_back_to_char_estimate_when_encode_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _NoEncodeTokenizer:
        def apply_chat_template(
            self, messages: list[dict[str, str]], add_generation_prompt: bool = True
        ) -> list[int]:
            return [1]

    calls: list[int] = []

    def fake_load(path: str) -> tuple[Any, Any]:
        return object(), _NoEncodeTokenizer()

    def fake_generate(
        model: Any,
        tokenizer: Any,
        *,
        prompt: Any,
        max_tokens: int,
        sampler: Any,
        verbose: bool = False,
    ) -> str:
        calls.append(max_tokens)
        return "output"

    monkeypatch.setattr(engine_module, "_load", fake_load)
    monkeypatch.setattr(engine_module, "_generate", fake_generate)
    monkeypatch.setattr(engine_module, "_make_sampler", lambda *, temp: "sampler")
    monkeypatch.setattr(engine_module, "_clear_cache", lambda: None)
    monkeypatch.setattr(engine_module, "models_dir", lambda: tmp_path)

    engine = LLMEngine("primary-repo", "fallback-repo")
    glossary = _make_glossary(tmp_path, [])
    # no encode() -> len//3 == 3 -> max_tokens = min(256, 2*3+32)
    engine.translate_fast("x" * 9, glossary)
    assert calls[-1] == 38


# ---------------------------------------------------------------------------
# refine: max_tokens math, JSON parsing, parse-failure fallback, clear_cache
# ---------------------------------------------------------------------------


def test_refine_max_tokens_math(fakes: _EngineFakes, tmp_path: Path) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    glossary = _make_glossary(tmp_path, [])
    fakes.script_generate('{"it": "Ciao", "en": "Hi"}')
    engine.refine("Ciao!", glossary)  # 5 chars -> 5 tokens
    assert fakes.generate_calls[-1].max_tokens == min(512, 3 * 5 + 64)


def test_refine_max_tokens_capped_at_512(fakes: _EngineFakes, tmp_path: Path) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    glossary = _make_glossary(tmp_path, [])
    fakes.script_generate('{"it": "x", "en": "y"}')
    engine.refine("x" * 300, glossary)  # 3*300+64 = 964 > 512
    assert fakes.generate_calls[-1].max_tokens == 512


def test_refine_success_returns_parsed_pair_and_does_not_call_translate_fast(
    fakes: _EngineFakes, tmp_path: Path
) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    glossary = _make_glossary(tmp_path, [])
    fakes.script_generate('{"it": "Ciao", "en": "Hi"}')
    result = engine.refine("Ciao", glossary)
    assert result == TranslationPair(it="Ciao", en="Hi")
    assert len(fakes.generate_calls) == 1


def test_refine_parse_failure_falls_back_to_translate_fast(
    fakes: _EngineFakes, tmp_path: Path
) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    glossary = _make_glossary(tmp_path, [])
    fakes.script_generate("this is not valid JSON at all", "Hi there")
    result = engine.refine("Ciao", glossary)
    assert result == TranslationPair(it="Ciao", en="Hi there")
    assert len(fakes.generate_calls) == 2


def test_refine_clears_cache_exactly_once_regardless_of_parse_outcome(
    fakes: _EngineFakes, tmp_path: Path
) -> None:
    glossary = _make_glossary(tmp_path, [])

    engine = LLMEngine("primary-repo", "fallback-repo")
    fakes.script_generate('{"it": "Ciao", "en": "Hi"}')
    engine.refine("Ciao", glossary)
    assert fakes.clear_cache_calls == 1

    fakes.script_generate("not json", "fallback output")
    engine.refine("Ciao", glossary)
    assert fakes.clear_cache_calls == 2  # +1 for the second refine call only


def test_refine_steps_yields_once_per_token_and_returns_parsed_pair(
    fakes: _EngineFakes, tmp_path: Path
) -> None:
    """ADR-7 preemption: refine_steps yields None per streamed token (so the
    worker can preempt between them) and returns the parsed pair on completion."""
    engine = LLMEngine("primary-repo", "fallback-repo")
    glossary = _make_glossary(tmp_path, [])
    output = '{"it": "Ciao", "en": "Hi"}'
    fakes.script_generate(output)

    gen = engine.refine_steps("Ciao", glossary)
    yields = 0
    pair: TranslationPair | None = None
    try:
        while True:
            assert next(gen) is None
            yields += 1
    except StopIteration as stop:
        pair = stop.value

    assert yields == len(output)  # fake streams one token per character
    assert yields > 1  # ... and there is more than one, so preemption points exist
    assert pair == TranslationPair(it="Ciao", en="Hi")
    assert fakes.clear_cache_calls == 1  # finally ran exactly once on completion


def test_refine_steps_abandoned_midstream_runs_finally_and_clears_cache(
    fakes: _EngineFakes, tmp_path: Path
) -> None:
    """A preempting caller that closes the generator mid-stream still triggers
    refine_steps' finally -> _clear_cache (Metal allocator hygiene on abandon)."""
    engine = LLMEngine("primary-repo", "fallback-repo")
    glossary = _make_glossary(tmp_path, [])
    fakes.script_generate('{"it": "Ciao", "en": "Hi"}')

    gen = engine.refine_steps("Ciao", glossary)
    next(gen)  # begin streaming (first token)
    next(gen)  # a second token
    assert fakes.clear_cache_calls == 0  # not finished yet

    gen.close()  # preempting caller abandons the refine mid-generation
    assert fakes.clear_cache_calls == 1  # finally still ran
    # abandoned before any parse, so the fallback translate_fast never ran
    assert len(fakes.generate_calls) == 1  # only the stream call, no _generate fallback


def test_refine_prompt_includes_context_and_glossary(fakes: _EngineFakes, tmp_path: Path) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    engine.push_context(TranslationPair(it="Buongiorno.", en="Good morning."))
    glossary = _make_glossary(tmp_path, [{"source": "riunione", "target": "meeting"}])
    fakes.script_generate('{"it": "Ciao", "en": "Hi"}')
    engine.refine("Ciao", glossary)
    system_content = fakes.tokenizers["primary-repo"].template_calls[-1][0]["content"]
    assert "Buongiorno." in system_content
    assert "translate riunione as meeting" in system_content


def test_translate_fast_first_call_of_session_applies_glossary_terms(
    fakes: _EngineFakes, tmp_path: Path
) -> None:
    """translate_fast takes glossary explicitly (SPEC §4 amendment), so even the
    very first call of a session — before refine() has ever run — must honor it."""
    engine = LLMEngine("primary-repo", "fallback-repo")
    glossary = _make_glossary(
        tmp_path,
        [
            {"source": "SottoVoce", "target": None},
            {"source": "riunione", "target": "meeting"},
        ],
    )
    fakes.script_generate("output")
    engine.translate_fast("Un'altra riunione.", glossary)
    system_content = fakes.tokenizers["primary-repo"].template_calls[-1][0]["content"]
    assert "keep verbatim: SottoVoce" in system_content
    assert "translate riunione as meeting" in system_content


def test_translate_fast_with_empty_glossary_omits_glossary_section(fakes: _EngineFakes) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    fakes.script_generate("output")
    engine.translate_fast("Ciao", _empty_glossary())
    system_content = fakes.tokenizers["primary-repo"].template_calls[-1][0]["content"]
    assert "Glossary" not in system_content


def test_translate_fast_glossary_is_independent_per_call(
    fakes: _EngineFakes, tmp_path: Path
) -> None:
    """Each translate_fast call uses only the glossary passed to it — no residual
    state carried over from a previous call (there is no engine-level cache)."""
    engine = LLMEngine("primary-repo", "fallback-repo")
    with_terms = _make_glossary(tmp_path, [{"source": "riunione", "target": "meeting"}], name="a")
    fakes.script_generate("output-1", "output-2")
    engine.translate_fast("Prima riunione.", with_terms)
    engine.translate_fast("Seconda riunione.", _empty_glossary())
    second_call_content = fakes.tokenizers["primary-repo"].template_calls[-1][0]["content"]
    assert "Glossary" not in second_call_content


# ---------------------------------------------------------------------------
# push_context / set_context_limit
# ---------------------------------------------------------------------------


def test_push_context_trims_to_context_segments_maxlen(
    monkeypatch: pytest.MonkeyPatch, fakes: _EngineFakes, tmp_path: Path
) -> None:
    monkeypatch.setattr(engine_module, "CONTEXT_SEGMENTS", 3)
    engine = LLMEngine("primary-repo", "fallback-repo")
    for i in range(5):
        engine.push_context(TranslationPair(it=f"it{i}", en=f"en{i}"))
    glossary = _make_glossary(tmp_path, [])
    fakes.script_generate('{"it": "x", "en": "y"}')
    engine.refine("test", glossary)
    system_content = fakes.tokenizers["primary-repo"].template_calls[-1][0]["content"]
    assert "it0" not in system_content
    assert "it1" not in system_content
    assert "it2" in system_content
    assert "it3" in system_content
    assert "it4" in system_content


def test_set_context_limit_keeps_newest_n_and_applies_to_future_pushes(
    fakes: _EngineFakes, tmp_path: Path
) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    for i in range(6):
        engine.push_context(TranslationPair(it=f"it{i}", en=f"en{i}"))
    engine.set_context_limit(4)

    glossary = _make_glossary(tmp_path, [])
    fakes.script_generate('{"it": "x", "en": "y"}')
    engine.refine("test", glossary)
    system_content = fakes.tokenizers["primary-repo"].template_calls[-1][0]["content"]
    assert "it0" not in system_content
    assert "it1" not in system_content
    for kept in ("it2", "it3", "it4", "it5"):
        assert kept in system_content

    # the new maxlen must also govern subsequent pushes, not just the resize itself
    engine.push_context(TranslationPair(it="it6", en="en6"))
    fakes.script_generate('{"it": "x", "en": "y"}')
    engine.refine("test2", glossary)
    system_content_2 = fakes.tokenizers["primary-repo"].template_calls[-1][0]["content"]
    assert "it2" not in system_content_2
    for kept in ("it3", "it4", "it5", "it6"):
        assert kept in system_content_2


# ---------------------------------------------------------------------------
# switch_to_fallback
# ---------------------------------------------------------------------------


def test_switch_to_fallback_swaps_active_model_reloads_and_clears_cache(
    fakes: _EngineFakes,
) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    assert fakes.load_calls == ["primary-repo"]
    cache_calls_before = fakes.clear_cache_calls

    engine.switch_to_fallback()

    assert engine.active_model == "fallback-repo"
    assert fakes.load_calls == ["primary-repo", "fallback-repo"]
    assert fakes.clear_cache_calls == cache_calls_before + 1


def test_after_switch_to_fallback_generation_uses_the_new_model_and_tokenizer(
    fakes: _EngineFakes,
) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    engine.switch_to_fallback()
    fakes.script_generate("translated with fallback")
    result = engine.translate_fast("Ciao", _empty_glossary())
    assert result == "translated with fallback"
    call = fakes.generate_calls[-1]
    assert call.model.label == "fallback-repo"
    assert call.tokenizer is fakes.tokenizers["fallback-repo"]


def test_switch_to_fallback_load_failure_leaves_primary_model_working(
    fakes: _EngineFakes,
) -> None:
    """ADR-13 regression: the fallback is loaded BEFORE the primary is freed, so
    a failed load (it runs precisely under RSS pressure) leaves the engine
    translating on the intact primary instead of bricking every later job."""
    engine = LLMEngine("primary-repo", "fallback-repo")
    cache_calls_before = fakes.clear_cache_calls
    fakes.raise_on_load = RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        engine.switch_to_fallback()

    assert engine.active_model == "primary-repo"
    assert fakes.clear_cache_calls == cache_calls_before  # primary was never freed

    fakes.raise_on_load = None
    fakes.script_generate("still translated")
    assert engine.translate_fast("Ciao", _empty_glossary()) == "still translated"
    call = fakes.generate_calls[-1]
    assert call.model.label == "primary-repo"
    assert call.tokenizer is fakes.tokenizers["primary-repo"]


# ---------------------------------------------------------------------------
# warmup
# ---------------------------------------------------------------------------


def test_warmup_runs_one_fast_generation(fakes: _EngineFakes) -> None:
    engine = LLMEngine("primary-repo", "fallback-repo")
    fakes.script_generate("ok")
    engine.warmup()
    assert len(fakes.generate_calls) == 1


# ---------------------------------------------------------------------------
# integration: exercises the real downloaded MLX model (auto-skipped if absent)
# ---------------------------------------------------------------------------

_PRIMARY_MODEL_PATH = models_dir() / LLM_REPO.rsplit("/", 1)[-1]


@pytest.mark.integration
@pytest.mark.skipif(not _PRIMARY_MODEL_PATH.exists(), reason="LLM primary model not downloaded")
def test_translate_fast_produces_nonempty_english_with_real_model() -> None:
    engine = LLMEngine(LLM_REPO, LLM_FALLBACK_REPO)
    result = engine.translate_fast("Buongiorno a tutti, come va la riunione?", _empty_glossary())
    assert isinstance(result, str)
    assert result.strip() != ""


@pytest.mark.integration
@pytest.mark.skipif(not _PRIMARY_MODEL_PATH.exists(), reason="LLM primary model not downloaded")
def test_refine_produces_valid_pair_with_real_model(tmp_path: Path) -> None:
    engine = LLMEngine(LLM_REPO, LLM_FALLBACK_REPO)
    glossary = _make_glossary(tmp_path, [], name="integration")
    pair = engine.refine("ciao a tutti come va la riunione oggi", glossary)
    assert isinstance(pair, TranslationPair)
    assert pair.it.strip() != ""
    assert pair.en.strip() != ""
