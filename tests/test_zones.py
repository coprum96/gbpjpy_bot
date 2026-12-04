"""Tests for PSY / POC zones, zone touches and the worked-off state."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.strategy.zones import (
    Zone,
    build_poc_zones,
    build_psy_zones,
    select_entry_zone,
    worked_off_before,
    worked_off_episodes,
    worked_off_with_tolerance,
)

from conftest import flat_minutes, make_candles, override

ZONE = Zone("psy", "PSY 189.750", 189.75, 189.70, 189.80)


# --------------------------------------------------------------------------- PSY zones
def test_psy_zones_are_every_quarter_with_five_pip_width(base_cfg) -> None:
    zones = build_psy_zones(189.60, 190.10, base_cfg)
    assert [z.center for z in zones] == [189.5, 189.75, 190.0, 190.25]
    mid = zones[1]
    assert (mid.low, mid.high) == pytest.approx((189.70, 189.80))
    assert mid.source == "psy" and mid.label == "PSY 189.750"


def test_psy_level_exactly_on_the_range_edge_is_not_duplicated(base_cfg) -> None:
    zones = build_psy_zones(189.75, 190.0, base_cfg)
    assert [z.center for z in zones] == [189.75, 190.0]


def test_psy_disabled_returns_nothing(base_cfg) -> None:
    assert build_psy_zones(189.0, 190.0, override(base_cfg, psy_zones__enabled=False)) == []


# --------------------------------------------------------------------------- POC zones
def _poc_history() -> pd.DataFrame:
    prices = {
        "2024-03-04": 150.005,
        "2024-03-05": 151.005,
        "2024-03-06": 152.005,
        "2024-03-07": 153.005,
        "2024-03-08": 154.005,
    }
    return pd.concat([flat_minutes(f"{d} 08:00", 120, p) for d, p in prices.items()])


AS_OF = pd.Timestamp("2024-03-08 10:00", tz="UTC")


def test_daily_poc_zone_is_previous_day_with_three_pip_width(base_cfg) -> None:
    cfg = override(base_cfg, poc__day_timezone="UTC", poc__secondary__enabled=False)
    zones = build_poc_zones(_poc_history(), AS_OF, cfg)
    assert len(zones) == 1
    zone = zones[0]
    assert zone.source == "poc" and zone.label.startswith("POC daily")
    assert zone.center == pytest.approx(153.005)
    assert (zone.low, zone.high) == pytest.approx((152.975, 153.035))


def test_secondary_poc_needs_enough_completed_days(base_cfg) -> None:
    cfg = override(base_cfg, poc__day_timezone="UTC", poc__daily__enabled=False)
    assert build_poc_zones(_poc_history(), AS_OF, cfg) == []  # 10 days required, 4 exist
    cfg3 = override(cfg, poc__secondary__lookback_days=3)
    zones = build_poc_zones(_poc_history(), AS_OF, cfg3)
    assert len(zones) == 1 and zones[0].label.startswith("POC 3d")


def test_current_day_poc_when_previous_day_is_not_required(base_cfg) -> None:
    cfg = override(base_cfg, poc__day_timezone="UTC", poc__secondary__enabled=False, poc__daily__use_previous_day=False)
    zones = build_poc_zones(_poc_history(), AS_OF, cfg)
    assert zones[0].center == pytest.approx(154.005)


def test_poc_disabled(base_cfg) -> None:
    assert build_poc_zones(_poc_history(), AS_OF, override(base_cfg, poc__enabled=False)) == []


# --------------------------------------------------------------------------- zone geometry
def test_overlap_and_tolerance() -> None:
    assert ZONE.overlaps(189.79, 189.90)
    assert ZONE.overlaps(189.60, 189.71)
    assert not ZONE.overlaps(189.81, 189.90)
    assert ZONE.overlaps(189.805, 189.90, tolerance=0.01)


@pytest.mark.parametrize(
    "direction,mode,expected",
    [
        ("long", "near", 189.70),
        ("long", "far", 189.80),
        ("short", "near", 189.80),
        ("short", "far", 189.70),
        ("long", "center", 189.75),
        ("short", "center", 189.75),
    ],
)
def test_tp_edge(direction, mode, expected) -> None:
    assert ZONE.tp_edge(direction, mode) == pytest.approx(expected)


# --------------------------------------------------------------------------- touch selection
def _window(rows) -> pd.DataFrame:
    return make_candles("2024-03-04 08:00", rows)


def test_select_zone_touched_closest_to_the_pullback_extreme() -> None:
    upper = Zone("psy", "PSY 190.000", 190.0, 189.95, 190.05)
    window = _window([(189.99, 190.00, 189.90, 189.92), (189.92, 189.93, 189.68, 189.70)])
    touch = select_entry_zone([upper, ZONE], window, pullback_price=189.68, tolerance=0.0)
    assert touch is not None and touch.zone is ZONE  # both touched, ZONE is nearer to 189.68
    assert touch.first_touch_time == pd.Timestamp("2024-03-04 08:01", tz="UTC")


def test_first_touch_time_is_the_first_overlapping_candle() -> None:
    window = _window([(189.95, 189.96, 189.90, 189.91), (189.91, 189.92, 189.79, 189.80), (189.80, 189.81, 189.70, 189.71)])
    touch = select_entry_zone([ZONE], window, 189.70, 0.0)
    assert touch is not None and touch.first_touch_time == window.index[1]


def test_no_touch_returns_none_and_tolerance_can_create_one() -> None:
    window = _window([(189.95, 189.96, 189.83, 189.84)])
    assert select_entry_zone([ZONE], window, 189.83, 0.0) is None
    assert select_entry_zone([ZONE], window, 189.83, 0.04) is not None
    assert select_entry_zone([ZONE], window.iloc[0:0], 189.83, 0.0) is None


# --------------------------------------------------------------------------- worked off
def _m5(rows) -> pd.DataFrame:
    return make_candles("2024-03-04 08:00", rows, minutes=5)


def test_touch_from_above_and_close_back_above_is_worked_off(base_cfg) -> None:
    candles = _m5(
        [
            (189.95, 189.96, 189.88, 189.90),  # above the zone
            (189.90, 189.91, 189.74, 189.78),  # touches, closes inside
            (189.78, 189.86, 189.77, 189.85),  # closes back above -> worked off
        ]
    )
    when = worked_off_before(ZONE, "long", candles, base_cfg.psy_zones.worked_off)
    assert when == candles.index[2]


def test_single_candle_touch_and_close_back_counts(base_cfg) -> None:
    candles = _m5([(189.95, 189.96, 189.88, 189.90), (189.90, 189.91, 189.72, 189.85)])
    assert worked_off_before(ZONE, "long", candles, base_cfg.psy_zones.worked_off) == candles.index[1]


def test_passing_through_from_below_does_not_work_the_zone_off(base_cfg) -> None:
    candles = _m5(
        [
            (189.60, 189.66, 189.58, 189.65),  # below the zone
            (189.65, 189.78, 189.64, 189.77),  # enters it
            (189.77, 189.90, 189.76, 189.88),  # leaves through the top
        ]
    )
    assert worked_off_before(ZONE, "long", candles, base_cfg.psy_zones.worked_off) is None


def test_touch_without_close_back_is_not_worked_off(base_cfg) -> None:
    candles = _m5(
        [
            (189.95, 189.96, 189.88, 189.90),
            (189.90, 189.91, 189.74, 189.76),
            (189.76, 189.78, 189.66, 189.68),  # closes below the zone
        ]
    )
    assert worked_off_before(ZONE, "long", candles, base_cfg.psy_zones.worked_off) is None


def test_zone_never_touched(base_cfg) -> None:
    candles = _m5([(190.0, 190.1, 189.9, 190.05)] * 4)
    assert worked_off_before(ZONE, "long", candles, base_cfg.psy_zones.worked_off) is None
    assert worked_off_before(ZONE, "long", candles.iloc[0:0], base_cfg.psy_zones.worked_off) is None


def test_short_mirror(base_cfg) -> None:
    candles = _m5(
        [
            (189.55, 189.60, 189.50, 189.52),  # below the zone
            (189.52, 189.74, 189.51, 189.72),  # touches from below, closes inside
            (189.72, 189.73, 189.60, 189.62),  # closes back below -> worked off
        ]
    )
    assert worked_off_before(ZONE, "short", candles, base_cfg.psy_zones.worked_off) == candles.index[2]


def test_touch_alone_suffices_when_close_is_not_required(base_cfg) -> None:
    cfg = override(base_cfg, psy_zones__worked_off__confirm_close_on_trade_side=False)
    candles = _m5([(189.95, 189.96, 189.88, 189.90), (189.90, 189.91, 189.74, 189.76)])
    assert worked_off_before(ZONE, "long", candles, cfg.psy_zones.worked_off) == candles.index[1]


# --------------------------------------------------------------------------- repeated touches (max_prior_touches)
def _two_episodes() -> pd.DataFrame:
    return _m5(
        [
            (189.95, 189.96, 189.88, 189.90),  # above the zone
            (189.90, 189.91, 189.72, 189.85),  # episode 1: touch and close back above
            (189.85, 189.87, 189.72, 189.86),  # episode 2: touched again from above and rejected again
            (189.86, 189.90, 189.84, 189.88),  # stays above
        ]
    )


def test_episodes_are_listed_in_order_and_the_search_restarts_after_each(base_cfg) -> None:
    candles = _two_episodes()
    cfg = base_cfg.psy_zones.worked_off
    assert worked_off_episodes(ZONE, "long", candles, cfg) == [candles.index[1], candles.index[2]]
    assert worked_off_episodes(ZONE, "long", candles, cfg, limit=1) == [candles.index[1]]
    assert worked_off_before(ZONE, "long", candles, cfg) == candles.index[1]  # unchanged: the first episode


def test_strict_tolerates_no_earlier_touch_and_each_extra_touch_allows_one_more_episode(base_cfg) -> None:
    candles = _two_episodes()
    assert base_cfg.psy_zones.worked_off.max_prior_touches == 0
    at = lambda n: worked_off_with_tolerance(  # noqa: E731
        ZONE, "long", candles, override(base_cfg, psy_zones__worked_off__max_prior_touches=n).psy_zones.worked_off
    )
    assert at(0) == candles.index[1]  # strict: the first episode blocks the zone (the original rule)
    assert at(1) == candles.index[2]  # one earlier touch tolerated: the second blocks it
    assert at(2) is None  # two tolerated, only two happened: the zone may be used
    one_touch = candles.iloc[:2]
    assert worked_off_with_tolerance(ZONE, "long", one_touch, override(base_cfg, psy_zones__worked_off__max_prior_touches=1).psy_zones.worked_off) is None


def test_max_prior_touches_cannot_be_negative(base_cfg) -> None:
    with pytest.raises(ValueError):
        override(base_cfg, psy_zones__worked_off__max_prior_touches=-1)
