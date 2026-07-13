"""RSS memory pressure escalation logic (SPEC §4, ADR-13).

Decision logic is pure and unit-testable; ``rss_mb()`` is the only side
effect (reads the process RSS via psutil). Escalation has hysteresis: a
``MemoryGuard`` instance never de-escalates during its lifetime.
"""

import enum

import psutil

from sottovoce.config import RSS_HARD_MB, RSS_SOFT_MB

_BYTES_PER_MB = 1024 * 1024


class Level(enum.Enum):
    """Memory pressure level, monotonically increasing per ADR-13."""

    OK = "ok"
    DEGRADED_CONTEXT = "degraded_context"
    DEGRADED_MODEL = "degraded_model"


class MemoryGuard:
    """Tracks memory pressure level with hysteresis (never de-escalates)."""

    def __init__(self, *, soft_mb: int = RSS_SOFT_MB, hard_mb: int = RSS_HARD_MB) -> None:
        self._soft_mb = soft_mb
        self._hard_mb = hard_mb
        self._level = Level.OK

    def evaluate(self, rss_mb: int) -> Level:
        """Update and return the current level for the given RSS reading."""
        if rss_mb >= self._hard_mb:
            self._level = Level.DEGRADED_MODEL
        elif rss_mb >= self._soft_mb and self._level is Level.OK:
            self._level = Level.DEGRADED_CONTEXT
        return self._level

    @staticmethod
    def rss_mb() -> int:
        """Return the current process RSS in MiB."""
        return int(psutil.Process().memory_info().rss) // _BYTES_PER_MB
