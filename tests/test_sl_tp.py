"""Tests for SL / TP / R:R planning."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.strategy.sl_tp import build_plan
from gbpjpy_bot.strategy.structure import Structure
from gbpjpy_bot.strategy.zones import Zone

from conftest import override

PIP = 0.01
T = pd.Timestamp("2024-03-04 08:20", tz="UTC")

PSY_UP = Zone("psy", "PSY 190.000", 190.00, 189.95, 190.05)
PSY_FAR = Zone("psy", "PSY 190.250", 190.25, 190.20, 190.30)
POC_NEAR = Zone("poc", "POC daily 189.880", 189.88, 189.85, 189.91)
PSY_DOWN = Zone("psy", "PSY 189.500", 189.50, 189.45, 189.55)


def _structure(direction="long", pullback=189.70) -> Structure:
    return Structure(
        valid=True,
        reason="stub",
        direction=direction,
        timeframe="M5",
        extreme_price=189.90 if direction == "long" else 190.10,
        impulse_pips=40.0,
        window_start=T,
        pullback_price=pullback,
        pullback_time=T,
        pullback_pips=20.0,
        pullback_pct=50.0,
    )


def _plan(cfg, *, direction="long", entry=189.765, spread=1.5, zones=(PSY_UP,), structure="default", estimate=False):
    return build_plan(
        direction,
        entry,
        entry_is_estimate=estimate,
        structure=_structure(direction, 189.70 if direction == "long" else 190.30) if structure == "default" else structure,
        spread_pips=spread,
        zones=zones,
        sl_cfg=cfg.stop_loss,
        tp_cfg=cfg.take_profit,
        pip_size=PIP,
    )


def test_long_sl_is_beyond_the_swing_by_buffer_plus_spread(base_cfg) -> None:
    plan = _plan(base_cfg)
    assert plan.sl == pytest.approx(189.70 - 0.035)  # 2 pips buffer + 1.5 pips spread
    assert plan.sl_pips == pytest.approx(10.0)  # 189.765 - 189.665


def test_spread_is_not_added_when_configured_off(base_cfg) -> None:
    cfg = override(base_cfg, stop_loss__add_current_spread=False)
    assert _plan(cfg).sl == pytest.approx(189.68)


def test_short_sl_is_above_the_swing(base_cfg) -> None:
    plan = _plan(base_cfg, direction="short", entry=190.235, zones=(PSY_DOWN,))
    assert plan.sl == pytest.approx(190.30 + 0.035)
    assert plan.sl_pips == pytest.approx((190.335 - 190.235) / PIP)


def test_tp_is_the_near_edge_of_the_next_zone_and_rr_follows(base_cfg) -> None:
    plan = _plan(base_cfg)
    assert plan.tp == pytest.approx(189.95)
    assert plan.tp_zone is PSY_UP
    assert plan.tp_pips == pytest.approx(18.5)
    assert plan.rr == pytest.approx(18.5 / plan.sl_pips)


def test_nearest_zone_ahead_wins_and_zones_behind_are_ignored(base_cfg) -> None:
    plan = _plan(base_cfg, zones=(PSY_FAR, PSY_UP, POC_NEAR, PSY_DOWN))
    assert plan.tp_zone is POC_NEAR and plan.tp == pytest.approx(189.85)


def test_target_source_filters_zones(base_cfg) -> None:
    cfg = override(base_cfg, take_profit__target_source=["psy"])
    assert _plan(cfg, zones=(POC_NEAR, PSY_UP)).tp_zone is PSY_UP
    cfg_poc = override(base_cfg, take_profit__target_source=["poc"])
    assert _plan(cfg_poc, zones=(PSY_UP,)).tp is None


def test_zone_edge_mode(base_cfg) -> None:
    far = override(base_cfg, take_profit__zone_edge="far")
    assert _plan(far).tp == pytest.approx(190.05)
    center = override(base_cfg, take_profit__zone_edge="center")
    assert _plan(center).tp == pytest.approx(190.00)


def test_short_target_is_below_entry(base_cfg) -> None:
    plan = _plan(base_cfg, direction="short", entry=190.235, zones=(PSY_UP, PSY_DOWN))
    assert plan.tp_zone is PSY_UP  # 190.05 is the first zone edge below 190.235
    assert plan.tp == pytest.approx(190.05)


def test_no_zone_ahead_gives_no_tp_and_no_rr(base_cfg) -> None:
    plan = _plan(base_cfg, zones=(PSY_DOWN,))
    assert plan.tp is None and plan.rr is None and "no psy/poc zone ahead" in plan.tp_reason


def test_entry_beyond_the_stop_level_has_no_valid_sl(base_cfg) -> None:
    plan = _plan(base_cfg, entry=189.60)
    assert plan.sl is None and plan.sl_pips is None and plan.rr is None
    assert "beyond the invalidation level" in plan.sl_reason


def test_missing_structure_has_no_sl(base_cfg) -> None:
    plan = _plan(base_cfg, structure=None)
    assert plan.sl is None and "no pullback swing" in plan.sl_reason
    assert plan.tp is not None  # the target is still known


def test_estimate_flag_is_carried(base_cfg) -> None:
    assert _plan(base_cfg, estimate=True).entry_is_estimate


# --------------------------------------------------------------------------- TP modes
def test_default_tp_mode_is_the_current_behaviour(base_cfg) -> None:
    assert base_cfg.take_profit.mode == "next_zone_edge"


@pytest.mark.parametrize("r", [1.0, 1.5])
def test_fixed_r_target_is_r_times_the_stop_distance_whatever_the_zones(base_cfg, r) -> None:
    cfg = override(base_cfg, take_profit__mode="fixed_r", take_profit__fixed_r=r)
    plan = _plan(cfg, zones=(PSY_UP, PSY_FAR))
    assert plan.sl_pips == pytest.approx(10.0)
    assert plan.tp == pytest.approx(189.765 + r * 0.10)
    assert plan.tp_pips == pytest.approx(r * 10.0)
    assert plan.rr == pytest.approx(r)
    assert plan.tp_zone is None and "fixed" in plan.tp_reason
    assert _plan(cfg, zones=()).tp == pytest.approx(plan.tp)  # no zone needed


def test_fixed_r_short_target_is_below_the_entry(base_cfg) -> None:
    cfg = override(base_cfg, take_profit__mode="fixed_r", take_profit__fixed_r=1.5)
    plan = _plan(cfg, direction="short", entry=190.235, zones=())
    assert plan.tp == pytest.approx(190.235 - 1.5 * plan.sl_pips * PIP)
    assert plan.rr == pytest.approx(1.5)


def test_fixed_r_must_be_positive(base_cfg) -> None:
    with pytest.raises(ValueError):
        override(base_cfg, take_profit__fixed_r=0.0)
    with pytest.raises(ValueError):
        override(base_cfg, take_profit__mode="halfway")


def test_next_zone_far_takes_the_zone_after_the_nearest_one(base_cfg) -> None:
    cfg = override(base_cfg, take_profit__mode="next_zone_far")
    plan = _plan(cfg, zones=(PSY_FAR, PSY_UP, POC_NEAR))
    assert plan.tp_zone is PSY_UP and plan.tp == pytest.approx(189.95)  # POC (189.85) is the nearest, PSY_UP the next
    nearest = _plan(base_cfg, zones=(PSY_FAR, PSY_UP, POC_NEAR))
    assert nearest.tp_zone is POC_NEAR and plan.tp > nearest.tp
    assert plan.rr > nearest.rr


def test_next_zone_far_without_a_second_zone_has_no_target(base_cfg) -> None:
    cfg = override(base_cfg, take_profit__mode="next_zone_far")
    plan = _plan(cfg, zones=(PSY_UP,))
    assert plan.tp is None and plan.rr is None and "second" in plan.tp_reason


def test_next_zone_far_short_mirror(base_cfg) -> None:
    cfg = override(base_cfg, take_profit__mode="next_zone_far")
    plan = _plan(cfg, direction="short", entry=190.235, zones=(PSY_UP, PSY_DOWN, POC_NEAR))
    assert plan.tp_zone is POC_NEAR  # below 190.235: PSY_UP 190.05 is nearest, POC 189.91 is the second
    assert plan.tp == pytest.approx(189.91)
