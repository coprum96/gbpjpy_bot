"""Tests for the 10-point checklist, on the synthetic long/short scenarios."""

from __future__ import annotations

import dataclasses
import logging

import pandas as pd
import pytest

from gbpjpy_bot.sample_data import (
    SCENARIO_AS_OF,
    build_long_scenario,
    build_short_scenario,
)
from gbpjpy_bot.strategy.checklist import (
    CHECKS,
    check_01_h1_trend,
    check_02_m15_agrees,
    check_03_at_zone,
    check_04_zone_not_worked_off,
    check_05_m5_confirmation,
    check_06_m1_trigger,
    check_07_sl_distance,
    check_08_risk_reward,
    check_09_spread_and_session,
    check_10_news_and_chase,
    evaluate_checklist,
    format_report,
)
from gbpjpy_bot.strategy.context import build_context, spread_pips_from_candles
from gbpjpy_bot.strategy.liquidity_sweep import SweepResult
from gbpjpy_bot.strategy.news import NewsCalendar, NewsEvent
from gbpjpy_bot.strategy.trend import TrendReading, Weakness

from conftest import flat_minutes, override

LONG = build_long_scenario()


def _report(cfg, m1=LONG, as_of=SCENARIO_AS_OF, *, log=False, **kwargs):
    return evaluate_checklist(build_context(cfg, m1, as_of, **kwargs), log=log)


def _passed(report) -> dict[int, bool]:
    return {item.number: item.result.passed for item in report.items}


def _failed_numbers(report) -> list[int]:
    return [n for n, ok in _passed(report).items() if not ok]


# --------------------------------------------------------------------------- the happy path
def test_long_scenario_passes_all_ten(base_cfg) -> None:
    report = _report(base_cfg)
    assert _failed_numbers(report) == []
    assert report.passed_count == 10 and report.all_passed
    assert report.direction == "long"
    plan = report.ctx.plan
    assert plan is not None
    assert plan.entry == pytest.approx(189.765)
    assert plan.sl == pytest.approx(189.668)
    assert plan.tp == pytest.approx(189.95)
    assert plan.rr == pytest.approx(1.907, abs=0.01)


def test_short_scenario_passes_all_ten(base_cfg) -> None:
    report = _report(base_cfg, build_short_scenario())
    assert _failed_numbers(report) == []
    assert report.direction == "short"
    assert report.ctx.plan.tp == pytest.approx(190.05)  # type: ignore[union-attr]


def test_ten_checks_are_registered_in_order_with_separate_functions() -> None:
    assert [number for number, _, _ in CHECKS] == list(range(1, 11))
    names = [function.__name__ for _, _, function in CHECKS]
    assert len(set(names)) == 10
    assert all(name.startswith(f"check_{i:02d}_") for i, name in enumerate(names, start=1))


def test_every_check_returns_passed_and_a_reason(base_cfg) -> None:
    for item in _report(base_cfg).items:
        assert isinstance(item.result.passed, bool)
        assert item.result.reason.strip()


# --------------------------------------------------------------------------- no short-circuit, logging
def test_all_ten_are_evaluated_even_when_early_ones_fail(base_cfg) -> None:
    report = _report(base_cfg, LONG.loc[LONG.index >= "2024-01-16 06:00"])  # too little history for H1
    assert len(report.items) == 10
    assert not report.items[0].result.passed
    assert report.direction is None and not report.all_passed


def test_every_signal_logs_all_ten_checks(base_cfg, caplog) -> None:
    with caplog.at_level(logging.INFO, logger="gbpjpy_bot.checklist"):
        _report(base_cfg, log=True)
    lines = [r.getMessage() for r in caplog.records if r.name == "gbpjpy_bot.checklist"]
    check_lines = [line for line in lines if " check " in line]
    assert len(check_lines) == 10
    assert [f"check {i:02d}" in line for i, line in enumerate(check_lines, start=1)] == [True] * 10
    assert all("PASS" in line for line in check_lines)
    assert any("checklist 10/10 -> ENTRY ALLOWED" in line for line in lines)


def test_failures_are_logged_too(base_cfg, caplog) -> None:
    with caplog.at_level(logging.INFO, logger="gbpjpy_bot.checklist"):
        _report(base_cfg, build_long_scenario(earlier_reaction=True), log=True)
    messages = [r.getMessage() for r in caplog.records]
    assert any("check 04" in m and "FAIL" in m for m in messages)
    assert any("9/10 -> NO ENTRY" in m for m in messages)


def test_logging_can_be_disabled_in_config(base_cfg, caplog) -> None:
    cfg = override(base_cfg, checklist__log_all_checks=False)
    with caplog.at_level(logging.INFO, logger="gbpjpy_bot.checklist"):
        _report(cfg, log=True)
    assert not caplog.records


def test_report_as_dict_has_all_columns(base_cfg) -> None:
    record = _report(base_cfg).as_dict()
    assert record["passed_count"] == 10 and record["all_passed"] is True
    assert record["direction"] == "long" and record["bonus_sweep"] is False
    for i in range(1, 11):
        assert record[f"check_{i:02d}"] is True
        assert record[f"check_{i:02d}_reason"]


def test_format_report_prints_all_ten_lines(base_cfg) -> None:
    text = format_report(_report(base_cfg))
    for i in range(1, 11):
        assert f"{i:>2}. " in text
    assert text.count("[PASS]") == 10
    assert "RESULT: 10/10 passed -> ENTRY ALLOWED" in text
    assert "Plan [long]" in text


# --------------------------------------------------------------------------- one failing check at a time
def test_check_01_fails_without_h1_trend(base_cfg) -> None:
    ctx = build_context(base_cfg, LONG.loc[LONG.index >= "2024-01-16 06:00"], SCENARIO_AS_OF)
    result = check_01_h1_trend(ctx)
    assert not result.passed and "undefined" in result.reason


def test_check_02_fails_when_m15_contradicts_or_weakness_is_active(base_cfg) -> None:
    ctx = build_context(base_cfg, LONG, SCENARIO_AS_OF)
    contradicting = dataclasses.replace(ctx, m15=TrendReading("short", "structure", "stub"))
    assert not check_02_m15_agrees(contradicting).passed
    weak = dataclasses.replace(ctx, weaknesses=(Weakness(True, "M15", "M15: lower high"),))
    result = check_02_m15_agrees(weak)
    assert not result.passed and "weakness" in result.reason
    assert check_02_m15_agrees(ctx).passed


def test_check_03_fails_when_no_zone_exists(base_cfg) -> None:
    cfg = override(base_cfg, psy_zones__enabled=False, poc__enabled=False)
    report = _report(cfg)
    assert not _passed(report)[3] and not _passed(report)[4]
    assert "did not touch any PSY/POC zone" in report.items[2].result.reason


def test_check_03_fails_when_pullback_never_reaches_the_zone(base_cfg) -> None:
    ctx = build_context(base_cfg, LONG, SCENARIO_AS_OF)
    assert check_03_at_zone(dataclasses.replace(ctx, entry_zone=None)).passed is False


def test_check_04_fails_when_zone_was_worked_off_earlier(base_cfg) -> None:
    report = _report(base_cfg, build_long_scenario(earlier_reaction=True))
    assert _failed_numbers(report) == [4]
    assert "already worked off at 2024-01-16 07:40" in report.items[3].result.reason


def test_check_04_is_per_zone_not_global(base_cfg) -> None:
    ctx = build_context(base_cfg, build_long_scenario(earlier_reaction=True), SCENARIO_AS_OF)
    assert not check_04_zone_not_worked_off(ctx).passed
    assert check_04_zone_not_worked_off(dataclasses.replace(ctx, worked_off_at=None)).passed


def test_checks_05_and_06_fail_before_the_breakout_candle_exists(base_cfg) -> None:
    earlier = pd.Timestamp("2024-01-16 09:10", tz="UTC")
    report = _report(base_cfg, as_of=earlier)
    failed = _failed_numbers(report)
    assert 5 in failed and 6 in failed
    assert "no bullish engulfing" in report.items[5].result.reason


def test_check_06_passes_while_the_stop_entry_is_still_pending(base_cfg) -> None:
    as_of = pd.Timestamp("2024-01-16 09:17", tz="UTC")  # engulfing (09:16) closed, not yet broken
    ctx = build_context(base_cfg, LONG, as_of)
    result = check_06_m1_trigger(ctx)
    assert result.passed and "pending" in result.reason
    assert ctx.trigger is not None and not ctx.trigger.triggered


def test_check_06_fails_after_the_trigger_expired(base_cfg) -> None:
    quiet = flat_minutes("2024-01-16 09:20", 10, 189.78, spread=15.0)
    m1 = pd.concat([LONG, quiet])
    as_of = pd.Timestamp("2024-01-16 09:30", tz="UTC")
    ctx = build_context(base_cfg, m1, as_of)
    assert not check_06_m1_trigger(ctx).passed


def test_check_07_fails_when_sl_is_too_far(base_cfg) -> None:
    cfg = override(base_cfg, stop_loss__max_distance_pips=5)
    report = _report(cfg)
    assert 7 in _failed_numbers(report)
    assert "SL 9.7 > 5 pips" in report.items[6].result.reason


def test_check_07_boundary_is_inclusive(base_cfg) -> None:
    ctx = build_context(base_cfg, LONG, SCENARIO_AS_OF)
    assert ctx.plan is not None and ctx.plan.sl_pips is not None
    exactly = override(base_cfg, stop_loss__max_distance_pips=round(ctx.plan.sl_pips, 6))
    assert check_07_sl_distance(dataclasses.replace(build_context(exactly, LONG, SCENARIO_AS_OF))).passed


def test_check_08_fails_below_minimum_rr_or_without_a_target(base_cfg) -> None:
    low_rr = _report(override(base_cfg, take_profit__min_rr=3.0))
    assert 8 in _failed_numbers(low_rr) and "R:R 1.91 < 3" in low_rr.items[7].result.reason
    no_target = _report(override(base_cfg, take_profit__target_source=["poc"]))
    assert 8 in _failed_numbers(no_target) and "no poc zone ahead" in no_target.items[7].result.reason


def test_checks_07_08_use_an_estimate_before_the_trigger(base_cfg) -> None:
    earlier = pd.Timestamp("2024-01-16 09:10", tz="UTC")
    ctx = build_context(base_cfg, LONG, earlier)
    assert "estimated from the last close" in check_07_sl_distance(ctx).reason


def test_check_09_fails_on_wide_spread(base_cfg) -> None:
    wide = build_long_scenario(spread_points=50.0)  # 5 pips
    report = _report(base_cfg, wide)
    assert _failed_numbers(report) == [9]
    assert "spread 5.0 > 4 pips" in report.items[8].result.reason
    # the wider spread also widens the stop; with a stricter min_rr that fails check 8 as well
    strict = _report(override(base_cfg, take_profit__min_rr=1.5), wide)
    assert _failed_numbers(strict) == [8, 9]
    assert check_09_spread_and_session(build_context(base_cfg, LONG, SCENARIO_AS_OF, spread_pips=4.0)).passed
    assert not check_09_spread_and_session(build_context(base_cfg, LONG, SCENARIO_AS_OF, spread_pips=4.01)).passed


def test_check_09_fails_outside_the_session_window(base_cfg) -> None:
    cfg = override(base_cfg, session__windows=[{"start": "12:00", "end": "13:00"}])
    report = _report(cfg)
    assert _failed_numbers(report) == [9]
    assert "outside windows 12:00-13:00" in report.items[8].result.reason
    # any_time mode has no time-of-day filter, so the same instant passes
    assert _failed_numbers(_report(override(cfg, session__mode="any_time"))) == []
    weekend = override(base_cfg, session__trading_days=[0])  # Monday only; scenario is a Tuesday
    assert 9 in _failed_numbers(_report(weekend))


def test_check_10_fails_in_a_news_blackout(base_cfg) -> None:
    calendar = NewsCalendar((NewsEvent(pd.Timestamp("2024-01-16 09:30", tz="UTC"), "GBP", "high", "UK CPI"),))
    report = _report(base_cfg, news=calendar)
    assert _failed_numbers(report) == [10]
    assert "news blackout" in report.items[9].result.reason


def test_check_10_blocks_when_the_calendar_is_unreadable(base_cfg) -> None:
    report = _report(base_cfg, news=NewsCalendar(error="news file not found: news.csv"))
    assert _failed_numbers(report) == [10]


def test_check_10_fails_on_a_chase_entry(base_cfg) -> None:
    cfg = override(
        base_cfg,
        no_chase_rule__min_distance_from_extreme_pips=20,
        no_chase_rule__min_pullback_pct_of_impulse=90,
    )
    report = _report(cfg)
    assert _failed_numbers(report) == [10]
    assert "chase" in report.items[9].result.reason


# --------------------------------------------------------------------------- sweep bonus, direction, purity
def test_sweep_is_only_a_bonus_flag(base_cfg) -> None:
    ctx = build_context(base_cfg, LONG, SCENARIO_AS_OF)
    swept = dataclasses.replace(ctx, sweep=SweepResult(True, "stub sweep", "M1", ctx.as_of, 3.0))
    bonus = evaluate_checklist(swept, log=False)
    assert bonus.bonus_sweep and bonus.all_passed and bonus.passed_count == 10
    assert bonus.as_dict()["bonus_sweep"] is True
    # a sweep can never rescue a failing setup
    failing = build_context(base_cfg, build_long_scenario(earlier_reaction=True), SCENARIO_AS_OF)
    rescued = evaluate_checklist(dataclasses.replace(failing, sweep=SweepResult(True, "stub", "M1", ctx.as_of, 3.0)), log=False)
    assert rescued.bonus_sweep and not rescued.all_passed


def test_forced_direction_against_h1_fails_check_02(base_cfg) -> None:
    report = _report(base_cfg, direction="short")
    assert report.ctx.direction_source == "override" and report.direction == "short"
    assert _passed(report)[1] is True  # H1 itself is still defined (long)
    assert _passed(report)[2] is False
    assert not report.all_passed


def test_decision_does_not_depend_on_future_candles(base_cfg) -> None:
    future = flat_minutes("2024-01-16 09:20", 60, 250.0, volume=999.0, spread=500.0)
    with_future = pd.concat([LONG, future])
    a = _report(base_cfg, LONG).as_dict()
    b = _report(base_cfg, with_future).as_dict()
    assert a == b


def test_spread_comes_from_the_last_candle_or_the_simulated_value(base_cfg) -> None:
    assert spread_pips_from_candles(LONG, base_cfg) == pytest.approx(1.5)  # 15 points
    unknown = build_long_scenario(spread_points=0.0)
    assert spread_pips_from_candles(unknown, base_cfg) == base_cfg.csv_data.simulated_spread_pips


def test_no_closed_candle_before_as_of_is_an_error(base_cfg) -> None:
    with pytest.raises(ValueError, match="no closed M1 candles"):
        build_context(base_cfg, LONG, pd.Timestamp("2024-01-15 00:00", tz="UTC"))


def test_all_ten_functions_exist_and_are_callable(base_cfg) -> None:
    ctx = build_context(base_cfg, LONG, SCENARIO_AS_OF)
    functions = [
        check_01_h1_trend, check_02_m15_agrees, check_03_at_zone, check_04_zone_not_worked_off,
        check_05_m5_confirmation, check_06_m1_trigger, check_07_sl_distance, check_08_risk_reward,
        check_09_spread_and_session, check_10_news_and_chase,
    ]
    assert [f(ctx).passed for f in functions] == [True] * 10
