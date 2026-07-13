"""Tests for asr/dedup.py (SPEC §4 WP5): word-overlap deduplication, pure logic."""

import pytest

from sottovoce.asr.dedup import dedup_overlap

# ---------------------------------------------------------------------------
# exhaustive table: (prev, new, max_overlap_words, expected)
# ---------------------------------------------------------------------------

CASES: dict[str, tuple[str, str, int, str]] = {
    "no_overlap": (
        "Buongiorno a tutti",
        "Come va oggi?",
        12,
        "Come va oggi?",
    ),
    "full_containment": (
        "Oggi voglio parlare del progetto",
        "parlare del progetto",
        12,
        "",
    ),
    "one_word_overlap": (
        "Andiamo al mercato",
        "mercato è chiuso",
        12,
        "è chiuso",
    ),
    "multi_word_overlap_with_punctuation_and_case": (
        "Grazie mille, a presto!",
        "A PRESTO, ci vediamo domani.",
        12,
        "ci vediamo domani.",
    ),
    "empty_prev": (
        "",
        "ciao come stai",
        12,
        "ciao come stai",
    ),
    "empty_new": (
        "ciao come stai",
        "",
        12,
        "",
    ),
    "both_empty": (
        "",
        "",
        12,
        "",
    ),
    "unicode_italian_accents": (
        "Perché è così",
        "È COSÌ molto strano",
        12,
        "molto strano",
    ),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_dedup_overlap_table(case: tuple[str, str, int, str]) -> None:
    prev, new, max_overlap_words, expected = case
    assert dedup_overlap(prev, new, max_overlap_words=max_overlap_words) == expected


def test_overlap_longer_than_cap_is_truncated_at_max_overlap_words() -> None:
    # True overlap is 13 identical "parola" tokens; max_overlap_words=12 must
    # cap removal at 12, leaving exactly one surviving "parola" before "fine".
    prev = "intro " + "parola " * 13
    new = "parola " * 13 + "fine"

    result = dedup_overlap(prev.strip(), new.strip(), max_overlap_words=12)

    assert result == "parola fine"


def test_overlap_capped_at_default_of_12_words() -> None:
    prev = "intro " + "parola " * 13
    new = "parola " * 13 + "fine"

    result = dedup_overlap(prev.strip(), new.strip())  # default max_overlap_words=12

    assert result == "parola fine"


def test_no_cap_removes_full_overlap_when_cap_is_large_enough() -> None:
    prev = "intro " + "parola " * 13
    new = "parola " * 13 + "fine"

    result = dedup_overlap(prev.strip(), new.strip(), max_overlap_words=13)

    assert result == "fine"


def test_internal_apostrophe_is_preserved_not_stripped() -> None:
    prev = "Ho visto dell'auto"
    new = "dell'auto era rossa"

    result = dedup_overlap(prev, new)

    assert result == "era rossa"


def test_result_is_stripped_of_surrounding_whitespace() -> None:
    assert dedup_overlap("uno due", "  due tre  ") == "tre"
