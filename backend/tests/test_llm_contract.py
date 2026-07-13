"""Tests for llm/contract.py (SPEC §4 WP6): recovering TranslationPair from raw LLM output.

Table-driven over the shapes a small instruct model can realistically emit for
a "strict JSON only" instruction: clean JSON, fenced JSON, leading prose,
nested braces inside a value, escaped quotes, trailing chatter, near-miss JSON
recoverable only via the regex fallback, and outright garbage. Every case goes
through the single public entry point, ``parse_translation_json``.
"""

import logging

import pytest

from sottovoce.llm.contract import TranslationPair, parse_translation_json

CASES: list[tuple[str, str, TranslationPair | None]] = [
    (
        "clean_json",
        '{"it": "Ciao, come stai?", "en": "Hi, how are you?"}',
        TranslationPair(it="Ciao, come stai?", en="Hi, how are you?"),
    ),
    (
        "fenced_json_with_language_tag",
        '```json\n{"it": "Ciao", "en": "Hi"}\n```',
        TranslationPair(it="Ciao", en="Hi"),
    ),
    (
        "fenced_json_bare",
        '```\n{"it": "Ciao", "en": "Hi"}\n```',
        TranslationPair(it="Ciao", en="Hi"),
    ),
    (
        "leading_prose_then_json",
        'Sure, here it is: {"it": "Ciao", "en": "Hi"}',
        TranslationPair(it="Ciao", en="Hi"),
    ),
    (
        "nested_object_in_extra_key_ignored",
        '{"it": "Ciao", "en": "Hi", "meta": {"confidence": 0.9, "extra": {"x": 1}}}',
        TranslationPair(it="Ciao", en="Hi"),
    ),
    (
        "escaped_quotes_in_values",
        '{"it": "Lui ha detto \\"ciao\\"", "en": "He said \\"hi\\""}',
        TranslationPair(it='Lui ha detto "ciao"', en='He said "hi"'),
    ),
    (
        "trailing_text_after_object",
        '{"it": "Ciao", "en": "Hi"} - that concludes the translation.',
        TranslationPair(it="Ciao", en="Hi"),
    ),
    (
        "invalid_json_trailing_comma_regex_recoverable",
        '{"it": "Ciao", "en": "Hi",}',
        TranslationPair(it="Ciao", en="Hi"),
    ),
    (
        "invalid_json_with_escaped_quotes_regex_recoverable",
        '{"it": "Lui ha detto \\"ciao\\"", "en": "Hi",}',
        TranslationPair(it='Lui ha detto "ciao"', en="Hi"),
    ),
    (
        "utterly_broken_no_json_at_all",
        "I cannot comply with this request.",
        None,
    ),
    (
        "missing_both_keys",
        '{"foo": "bar", "baz": "qux"}',
        None,
    ),
    (
        "non_string_value_en",
        '{"it": "Ciao", "en": 123}',
        None,
    ),
    (
        "non_string_value_it",
        '{"it": null, "en": "Hi"}',
        None,
    ),
    (
        "empty_string_it",
        '{"it": "", "en": "Hi"}',
        None,
    ),
    (
        "whitespace_only_en",
        '{"it": "Ciao", "en": "   "}',
        None,
    ),
    (
        "empty_input",
        "",
        None,
    ),
    (
        "unbalanced_braces_and_missing_en_field",
        '{"it": "Ciao, come stai?"',
        None,
    ),
    (
        "unbalanced_braces_but_regex_recoverable",
        '{"it": "Ciao", "en": "Hi"',
        TranslationPair(it="Ciao", en="Hi"),
    ),
]


@pytest.mark.parametrize("raw,expected", [(c[1], c[2]) for c in CASES], ids=[c[0] for c in CASES])
def test_parse_translation_json_table(raw: str, expected: TranslationPair | None) -> None:
    assert parse_translation_json(raw) == expected


def test_never_raises_on_pathological_input() -> None:
    pathological = ["{" * 5000, '"it"' * 1000, "\x00\x01{not json}", None]
    for value in pathological:
        if value is None:
            continue
        assert parse_translation_json(value) is None or isinstance(
            parse_translation_json(value), TranslationPair
        )


def test_result_fields_are_stripped_of_surrounding_whitespace() -> None:
    result = parse_translation_json('{"it": "  Ciao  ", "en": "  Hi  "}')
    assert result == TranslationPair(it="Ciao", en="Hi")


def test_does_not_log_above_debug(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    parse_translation_json("garbage, not json, nothing to recover")
    above_debug = [r for r in caplog.records if r.levelno > logging.DEBUG]
    assert above_debug == []
