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
        parsed: list[GlossaryEntry] = []
        for item in raw_entries:
            if not isinstance(item, dict):
                return None
            source = item.get("source")
            target = item.get("target")
            if not isinstance(source, str) or not source:
                return None
            if target is not None and not isinstance(target, str):
                return None
            parsed.append(GlossaryEntry(source=source, target=target))
        return parsed
