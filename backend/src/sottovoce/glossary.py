"""User glossary: forced/blocked translation terms (SPEC §4).

The glossary file is written by the frontend and read by the backend. A
missing or corrupt file must never crash the daemon — it degrades to an
empty glossary and logs a single warning.
"""

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Caps applied at parse time so a large glossary can never blow the LLM prompt's
# latency/token budget (translate_fast re-serializes every entry ~2x/sec during
# speech). SPEC states no explicit limits, so these are conservative defaults.
_MAX_ENTRIES = 200
_MAX_FIELD_LEN = 64


@dataclass(frozen=True)
class GlossaryEntry:
    """One glossary term. ``target=None`` means "never translate"."""

    source: str
    target: str | None


class Glossary:
    """Loads and hot-reloads ``glossary.json`` (schema in SPEC §4)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._entries: list[GlossaryEntry] = []
        self.reload()

    def reload(self) -> None:
        """Re-read the glossary file from disk. Thread-safe."""
        with self._lock:
            self._entries = self._load()

    def entries(self) -> list[GlossaryEntry]:
        """Return a copy of the current entries."""
        with self._lock:
            return list(self._entries)

    def _load(self) -> list[GlossaryEntry]:
        if not self._path.exists():
            return []
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            logger.warning("Glossary file %s is corrupt; using empty glossary", self._path)
            return []
        entries = self._parse(data)
        if entries is None:
            logger.warning("Glossary file %s has invalid schema; using empty glossary", self._path)
            return []
        return entries

    @staticmethod
    def _parse(data: object) -> list[GlossaryEntry] | None:
        if not isinstance(data, dict):
            return None
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            return None
        if len(raw_entries) > _MAX_ENTRIES:
            logger.warning(
                "Glossary has %d entries; keeping the first %d and dropping the rest",
                len(raw_entries),
                _MAX_ENTRIES,
            )
            raw_entries = raw_entries[:_MAX_ENTRIES]
        parsed: list[GlossaryEntry] = []
        truncated = False
        for item in raw_entries:
            if not isinstance(item, dict):
                return None
            source = item.get("source")
            target = item.get("target")
            if not isinstance(source, str) or not source:
                return None
            if target is not None and not isinstance(target, str):
                return None
            if len(source) > _MAX_FIELD_LEN:
                source = source[:_MAX_FIELD_LEN]
                truncated = True
            if target is not None and len(target) > _MAX_FIELD_LEN:
                target = target[:_MAX_FIELD_LEN]
                truncated = True
            parsed.append(GlossaryEntry(source=source, target=target))
        if truncated:
            logger.warning("Glossary field(s) exceeded %d chars; truncated", _MAX_FIELD_LEN)
        return parsed
