"""Tests for the no-chase rule."""

from __future__ import annotations

from gbpjpy_bot.strategy.no_chase import evaluate_chase
from gbpjpy_bot.strategy.structure import Structure

from conftest import override

PIP = 0.01


def _structure(direction="long", extreme=190.00, pct=20.0, valid=True) -> Structure:
    return Structure(
        valid=valid,
        reason="stub" if valid else "no impulse",
        direction=direction,
        timeframe="M5",
        extreme_price=extreme,
        impulse_pips=40.0,
        pullback_pct=pct,
    )


def _eval(cfg, entry, **kw):
    direction = kw.get("direction", "long")
    return evaluate_chase(_structure(**kw), entry, direction, cfg.no_chase_rule, pip_size=PIP)


def test_entry_far_from_the_extreme_is_fine(base_cfg) -> None:
    assert not _eval(base_cfg, 189.85).is_chase  # 15 pips below the high


def test_entry_close_to_the_extreme_after_a_shallow_pullback_is_a_chase(base_cfg) -> None:
    result = _eval(base_cfg, 189.95, pct=20.0)  # 5 pips below the high, 20% pullback
    assert result.is_chase and "chase" in result.reason


def test_deep_pullback_allows_a_close_entry(base_cfg) -> None:
    assert not _eval(base_cfg, 189.95, pct=45.0).is_chase


def test_boundaries_are_inclusive_in_favour_of_the_trade(base_cfg) -> None:
    assert not _eval(base_cfg, 189.90).is_chase  # exactly 10 pips away
    assert not _eval(base_cfg, 189.95, pct=30.0).is_chase  # exactly 30%
    assert _eval(base_cfg, 189.95, pct=29.9).is_chase


def test_short_mirror(base_cfg) -> None:
    assert _eval(base_cfg, 190.05, direction="short", extreme=190.00, pct=10.0).is_chase
    assert not _eval(base_cfg, 190.15, direction="short", extreme=190.00, pct=10.0).is_chase


def test_entry_beyond_the_extreme_counts_as_chasing(base_cfg) -> None:
    assert _eval(base_cfg, 190.02, pct=10.0).is_chase  # negative distance < 10


def test_disabled_rule_never_blocks(base_cfg) -> None:
    cfg = override(base_cfg, no_chase_rule__enabled=False)
    assert not _eval(cfg, 189.99, pct=0.0).is_chase


def test_no_impulse_means_nothing_to_chase(base_cfg) -> None:
    result = _eval(base_cfg, 189.99, valid=False)
    assert not result.is_chase and "no impulse" in result.reason


def test_thresholds_come_from_config(base_cfg) -> None:
    cfg = override(base_cfg, no_chase_rule__min_distance_from_extreme_pips=20, no_chase_rule__min_pullback_pct_of_impulse=60)
    assert _eval(cfg, 189.85, pct=50.0).is_chase
    assert not _eval(cfg, 189.85, pct=60.0).is_chase
    assert not _eval(cfg, 189.70, pct=10.0).is_chase


def test_reason_mentions_numbers(base_cfg) -> None:
    result = _eval(base_cfg, 189.95, pct=20.0)
    assert "5.0 pips" in result.reason and "20%" in result.reason
