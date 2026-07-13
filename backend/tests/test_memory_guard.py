"""Tests for memory_guard.py (SPEC §4, ADR-13): thresholds and hysteresis."""

from typing import NamedTuple

import pytest

from sottovoce import config
from sottovoce.memory_guard import Level, MemoryGuard


class _Step(NamedTuple):
    rss_mb: int
    expected: Level


# Each case is a sequence of (rss_mb, expected_level_after_this_reading) applied
# in order to a single MemoryGuard(soft_mb=100, hard_mb=200). Covers boundaries
# (soft-1, soft, hard-1, hard) and de-escalation attempts (must never go back down).
CASES: list[tuple[str, list[_Step]]] = [
    (
        "stays_ok_below_soft",
        [
            _Step(0, Level.OK),
            _Step(99, Level.OK),
        ],
    ),
    (
        "escalates_at_exact_soft_boundary",
        [
            _Step(99, Level.OK),
            _Step(100, Level.DEGRADED_CONTEXT),
        ],
    ),
    (
        "stays_degraded_context_below_hard",
        [
            _Step(100, Level.DEGRADED_CONTEXT),
            _Step(199, Level.DEGRADED_CONTEXT),
        ],
    ),
    (
        "escalates_to_model_at_exact_hard_boundary",
        [
            _Step(100, Level.DEGRADED_CONTEXT),
            _Step(200, Level.DEGRADED_MODEL),
        ],
    ),
    (
        "jumps_straight_from_ok_to_degraded_model",
        [
            _Step(200, Level.DEGRADED_MODEL),
        ],
    ),
    (
        "never_deescalates_from_degraded_context",
        [
            _Step(150, Level.DEGRADED_CONTEXT),
            _Step(0, Level.DEGRADED_CONTEXT),
            _Step(50, Level.DEGRADED_CONTEXT),
        ],
    ),
    (
        "never_deescalates_from_degraded_model",
        [
            _Step(200, Level.DEGRADED_MODEL),
            _Step(0, Level.DEGRADED_MODEL),
            _Step(150, Level.DEGRADED_MODEL),
        ],
    ),
    (
        "never_deescalates_model_back_to_context",
        [
            _Step(300, Level.DEGRADED_MODEL),
            _Step(120, Level.DEGRADED_MODEL),
        ],
    ),
]


@pytest.mark.parametrize("steps", [c[1] for c in CASES], ids=[c[0] for c in CASES])
def test_evaluate_threshold_and_hysteresis_table(steps: list[_Step]) -> None:
    guard = MemoryGuard(soft_mb=100, hard_mb=200)
    for step in steps:
        assert guard.evaluate(step.rss_mb) == step.expected


def test_default_thresholds_match_config_constants() -> None:
    guard = MemoryGuard()
    assert guard.evaluate(config.RSS_SOFT_MB - 1) == Level.OK
    assert guard.evaluate(config.RSS_SOFT_MB) == Level.DEGRADED_CONTEXT
    assert guard.evaluate(config.RSS_HARD_MB) == Level.DEGRADED_MODEL


def test_each_instance_has_independent_state() -> None:
    a = MemoryGuard(soft_mb=100, hard_mb=200)
    b = MemoryGuard(soft_mb=100, hard_mb=200)
    assert a.evaluate(250) == Level.DEGRADED_MODEL
    assert b.evaluate(0) == Level.OK


def test_rss_mb_reads_psutil_rss_in_mib(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeMemInfo(NamedTuple):
        rss: int
        vms: int

    class _FakeProcess:
        def memory_info(self) -> _FakeMemInfo:
            return _FakeMemInfo(rss=42 * 1024 * 1024, vms=0)

    monkeypatch.setattr("sottovoce.memory_guard.psutil.Process", _FakeProcess)
    assert MemoryGuard.rss_mb() == 42
