"""LLM package: two-tier translation engine, prompts, and JSON contract (SPEC §4 WP6)."""

from sottovoce.llm.contract import TranslationPair, parse_translation_json
from sottovoce.llm.engine import LLMEngine
from sottovoce.llm.prompts import fast_messages, refine_messages

__all__ = [
    "LLMEngine",
    "TranslationPair",
    "fast_messages",
    "parse_translation_json",
    "refine_messages",
]
