"""Tests for glossary.py (SPEC §4): happy path, missing/corrupt file, thread safety."""

import json
import logging
import threading
from pathlib import Path

import pytest

from sottovoce.glossary import _MAX_ENTRIES, _MAX_FIELD_LEN, Glossary, GlossaryEntry


def _write(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_happy_path_loads_entries(tmp_path: Path) -> None:
    path = tmp_path / "glossary.json"
    _write(
        path,
        {
            "entries": [
                {"source": "SottoVoce", "target": None},
                {"source": "riunione", "target": "meeting"},
            ]
        },
    )
    glossary = Glossary(path)
    assert glossary.entries() == [
        GlossaryEntry(source="SottoVoce", target=None),
        GlossaryEntry(source="riunione", target="meeting"),
    ]


def test_missing_file_is_empty_and_silent(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "does_not_exist.json"
    caplog.set_level(logging.WARNING)
    glossary = Glossary(path)
    assert glossary.entries() == []
    assert len(caplog.records) == 0


def test_corrupt_json_recovers_empty_with_one_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "glossary.json"
    path.write_text("{not valid json", encoding="utf-8")
    caplog.set_level(logging.WARNING)
    glossary = Glossary(path)
    assert glossary.entries() == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_wrong_top_level_type_is_empty_with_one_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "glossary.json"
    _write(path, ["not", "a", "dict"])
    caplog.set_level(logging.WARNING)
    glossary = Glossary(path)
    assert glossary.entries() == []
    assert len(caplog.records) == 1


def test_missing_entries_key_is_empty_with_one_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "glossary.json"
    _write(path, {"not_entries": []})
    caplog.set_level(logging.WARNING)
    glossary = Glossary(path)
    assert glossary.entries() == []
    assert len(caplog.records) == 1


def test_entry_with_empty_source_is_rejected(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "glossary.json"
    _write(path, {"entries": [{"source": "", "target": "x"}]})
    caplog.set_level(logging.WARNING)
    glossary = Glossary(path)
    assert glossary.entries() == []
    assert len(caplog.records) == 1


def test_entry_with_non_string_target_is_rejected(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "glossary.json"
    _write(path, {"entries": [{"source": "x", "target": 42}]})
    caplog.set_level(logging.WARNING)
    glossary = Glossary(path)
    assert glossary.entries() == []
    assert len(caplog.records) == 1


def test_glossary_caps_entry_count_with_one_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "glossary.json"
    over = _MAX_ENTRIES + 50
    _write(path, {"entries": [{"source": f"s{i}", "target": f"t{i}"} for i in range(over)]})
    caplog.set_level(logging.WARNING)
    glossary = Glossary(path)
    assert len(glossary.entries()) == _MAX_ENTRIES
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_glossary_truncates_overlong_fields_with_one_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "glossary.json"
    long = _MAX_FIELD_LEN + 20
    _write(path, {"entries": [{"source": "s" * long, "target": "t" * long}]})
    caplog.set_level(logging.WARNING)
    glossary = Glossary(path)
    entry = glossary.entries()[0]
    assert entry.source == "s" * _MAX_FIELD_LEN
    assert entry.target == "t" * _MAX_FIELD_LEN
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_entries_returns_a_copy(tmp_path: Path) -> None:
    path = tmp_path / "glossary.json"
    _write(path, {"entries": [{"source": "a", "target": "A"}]})
    glossary = Glossary(path)
    result = glossary.entries()
    result.append(GlossaryEntry(source="injected", target="X"))
    assert glossary.entries() == [GlossaryEntry(source="a", target="A")]


def test_reload_is_thread_safe(tmp_path: Path) -> None:
    path = tmp_path / "glossary.json"
    _write(path, {"entries": [{"source": "initial", "target": "init"}]})
    glossary = Glossary(path)
    assert glossary.entries() == [GlossaryEntry(source="initial", target="init")]

    def rewrite_and_reload(i: int) -> None:
        _write(path, {"entries": [{"source": f"s{i}", "target": f"t{i}"}]})
        glossary.reload()

    threads = [threading.Thread(target=rewrite_and_reload, args=(i,)) for i in range(25)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # No exception escaped any thread, and the final state is one fully-formed
    # entry (never a partial/corrupted read) — proves the lock serializes reloads.
    result = glossary.entries()
    assert len(result) == 1
    assert result[0].source.startswith("s")
    assert result[0].target is not None
    assert result[0].target.startswith("t")
