"""Tests for trend reading, weakness and the H1/M15 agreement rule."""

from __future__ import annotations

import pytest

from gbpjpy_bot.models import CheckResult
from gbpjpy_bot.strategy.trend import (
    TrendReading,
    Weakness,
    detect_weakness,
    evaluate_agreement,
    read_trend,
)

from conftest import override, zigzag_candles

N = 2

UP = [100, 110, 104, 114, 108, 118]  # HH + HL (last leg unconfirmed)
DOWN = [120, 110, 116, 106, 112, 102]  # LH + LL
AMBIGUOUS = [100, 110, 104, 115, 98, 112]  # HH but LL


def test_uptrend_from_structure() -> None:
    reading = read_trend(zigzag_candles(UP), N, close_decides_when_ambiguous=False)
    assert reading.direction == "long"
    assert reading.method == "structure"
    assert "HH+HL" in reading.reason


def test_downtrend_from_structure() -> None:
    reading = read_trend(zigzag_candles(DOWN), N, close_decides_when_ambiguous=False)
    assert (reading.direction, reading.method) == ("short", "structure")


def test_ambiguous_structure_is_undefined_without_close_rule() -> None:
    reading = read_trend(zigzag_candles(AMBIGUOUS), N, close_decides_when_ambiguous=False)
    assert reading.direction is None and reading.method == "none"


def test_ambiguous_structure_close_above_last_swing_high_is_long() -> None:
    frame = zigzag_candles(AMBIGUOUS + [120])
    reading = read_trend(frame, N, close_decides_when_ambiguous=True)
    assert (reading.direction, reading.method) == ("long", "close")


def test_ambiguous_structure_close_below_last_swing_low_is_short() -> None:
    frame = zigzag_candles([100, 110, 104, 115, 98, 90])  # only one confirmed swing low (104)
    reading = read_trend(frame, N, close_decides_when_ambiguous=True)
    assert (reading.direction, reading.method) == ("short", "close")


def test_ambiguous_structure_close_inside_range_stays_undefined() -> None:
    reading = read_trend(zigzag_candles(AMBIGUOUS), N, close_decides_when_ambiguous=True)
    assert reading.direction is None
    assert "inside swing range" in reading.reason


def test_too_few_swings_is_undefined() -> None:
    reading = read_trend(zigzag_candles([100, 110, 104]), N, close_decides_when_ambiguous=True)
    assert reading.direction is None
    assert "no clear structure" in reading.reason


# --------------------------------------------------------------------------- weakness
LOWER_HIGH = [100, 108, 102, 120, 110, 117, 108, 114]  # impulse into 120, then lower high 117
HIGHER_LOW = [220 - x for x in LOWER_HIGH]


def _weak(levels, direction, *, min_impulse=15.0):
    return detect_weakness(
        zigzag_candles(levels), "M15", direction, pivot_bars=N, min_impulse_pips=min_impulse, pip_size=1.0
    )


def test_lower_high_after_impulse_is_weakness_for_longs() -> None:
    weakness = _weak(LOWER_HIGH, "long")
    assert weakness.active and "lower high 117" in weakness.reason


def test_higher_low_after_impulse_is_weakness_for_shorts() -> None:
    weakness = _weak(HIGHER_LOW, "short")
    assert weakness.active and "higher low 103" in weakness.reason


def test_close_beyond_the_lower_high_repairs_the_weakness() -> None:
    weakness = _weak(LOWER_HIGH[:-1] + [119], "long")
    assert not weakness.active and "repaired" in weakness.reason


def test_small_impulse_is_not_weakness() -> None:
    weakness = _weak(LOWER_HIGH, "long", min_impulse=25.0)
    assert not weakness.active and "impulse" in weakness.reason


def test_higher_high_is_not_weakness() -> None:
    assert not _weak(UP, "long").active


def test_not_enough_swings_is_not_weakness() -> None:
    assert not _weak([100, 110, 104], "long").active


# --------------------------------------------------------------------------- agreement rule
def _reading(direction, method="structure") -> TrendReading:
    return TrendReading(direction, method, "stub")


NO_WEAKNESS: tuple[Weakness, ...] = ()
ACTIVE = (Weakness(True, "M5", "M5: lower high 189.747 vs 189.902 after a 75-pip impulse"),)


def _agree(cfg, direction, h1, m15, weaknesses=NO_WEAKNESS) -> CheckResult:
    return evaluate_agreement(direction, _reading(h1), _reading(m15), weaknesses, cfg.trend)


def test_m15_agreeing_passes(base_cfg) -> None:
    assert _agree(base_cfg, "long", "long", "long").passed


def test_m15_neutral_passes_in_default_mode(base_cfg) -> None:
    result = _agree(base_cfg, "long", "long", None)
    assert result.passed and "does not contradict" in result.reason


def test_m15_contradiction_fails_in_default_mode(base_cfg) -> None:
    result = _agree(base_cfg, "long", "long", "short")
    assert not result.passed and "contradicts" in result.reason


def test_m15_contradiction_passes_if_contradiction_is_allowed(base_cfg) -> None:
    cfg = override(base_cfg, trend__m15_must_not_contradict_h1=False)
    assert _agree(cfg, "long", "long", "short").passed


def test_strict_mode_requires_agreement(base_cfg) -> None:
    cfg = override(base_cfg, trend__agreement_mode="strict_agree")
    assert _agree(cfg, "long", "long", "long").passed
    assert not _agree(cfg, "long", "long", None).passed


def test_undefined_h1_fails(base_cfg) -> None:
    assert not _agree(base_cfg, None, None, "long").passed
    assert not _agree(base_cfg, "long", None, "long").passed


def test_h1_must_match_trade_direction(base_cfg) -> None:
    result = _agree(base_cfg, "short", "long", "short")
    assert not result.passed and "H1 trend is long" in result.reason


def test_active_weakness_blocks_even_when_m15_agrees(base_cfg) -> None:
    result = _agree(base_cfg, "long", "long", "long", ACTIVE)
    assert not result.passed and "weakness" in result.reason


def test_weakness_ignored_when_blocking_is_off(base_cfg) -> None:
    cfg = override(base_cfg, trend__weakness__weakness_blocks_entry=False)
    assert _agree(cfg, "long", "long", "long", ACTIVE).passed
    cfg2 = override(base_cfg, trend__weakness__enabled=False)
    assert _agree(cfg2, "long", "long", "long", ACTIVE).passed


@pytest.mark.parametrize("direction", ["long", "short"])
def test_mirror_symmetry(base_cfg, direction) -> None:
    other = "short" if direction == "long" else "long"
    assert _agree(base_cfg, direction, direction, direction).passed
    assert not _agree(base_cfg, direction, direction, other).passed
