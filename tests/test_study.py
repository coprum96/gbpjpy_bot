"""Step 6 study: R calculation, metrics, range days, split, and an end-to-end run on the synthetic scenario."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from gbpjpy_bot.backtest.engine import collect_candidates, run_variant, trade_money
from gbpjpy_bot.backtest.metrics import longest_losing_streak, max_drawdown, mean_confidence_interval, r_stats
from gbpjpy_bot.backtest.range_days import classify_range_days
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.backtest.study import _verdict, run_study, scopes_for, split_boundary, write_study_outputs
from gbpjpy_bot.models import Trade
from gbpjpy_bot.sample_data import build_pending_long_scenario

from conftest import flat_minutes, override

PIP_VALUE = 6.5  # config broker.pip_value_fallback_usd_per_lot


# ===================================================================================== R calculation
def test_trade_money_formula() -> None:
    pnl, risk, r = trade_money(lot=0.10, pnl_pips=15.0, sl_pips=10.0, pip_value_per_lot=6.5, commission_usd_per_lot=0.0)
    assert pnl == pytest.approx(0.10 * 15.0 * 6.5)  # 9.75 USD
    assert risk == pytest.approx(0.10 * 10.0 * 6.5)  # 6.50 USD
    assert r == pytest.approx(1.5)  # 15 pips won on a 10 pip stop


def test_a_stopped_trade_is_minus_one_r_before_costs_and_commission_lowers_r() -> None:
    _, _, r = trade_money(0.2, -10.0, 10.0, 6.5, 0.0)
    assert r == pytest.approx(-1.0)
    _, risk, r_costs = trade_money(0.2, -10.0, 10.0, 6.5, 7.0)  # 7 USD round turn per lot
    assert r_costs == pytest.approx(-1.0 - 7.0 / (10.0 * 6.5))  # commission per lot / risk per lot, risk itself unchanged
    assert risk == pytest.approx(0.2 * 10.0 * 6.5)


def test_zero_risk_gives_zero_r() -> None:
    assert trade_money(0.1, 5.0, 0.0, 6.5, 0.0)[2] == 0.0


def _scenario_trade(cfg, outcome: str, *, spread_zero: bool = False, commission: float = 0.0):
    frame = build_pending_long_scenario(outcome=outcome)
    cfg = override(cfg, backtest__commission_usd_per_lot=commission)
    cs = collect_candidates(cfg, frame)
    arrays = MarketArrays.from_frame(frame, cfg)
    if spread_zero:
        arrays = dataclasses.replace(arrays, spread=np.zeros_like(arrays.spread))
    result = run_variant(cfg, cs, arrays)
    assert len(result.trades) == 1
    return result.trades[0], cfg


def test_booked_trade_r_equals_the_price_move_over_the_stop_distance(base_cfg) -> None:
    for outcome in ("win", "loss"):
        trade, cfg = _scenario_trade(base_cfg, outcome)
        expected = trade.pnl_pips / trade.sl_pips  # no commission: lot and pip value cancel
        assert trade.r_multiple == pytest.approx(expected)
        assert trade.sl_pips == pytest.approx(abs(trade.entry - trade.sl) / cfg.instrument.pip_size)  # stop measured from the real fill
    win, _ = _scenario_trade(base_cfg, "win")
    loss, _ = _scenario_trade(base_cfg, "loss")
    assert win.r_multiple > 1.0 and win.outcome == "win"
    assert loss.r_multiple == pytest.approx(-1.0)  # stopped at the stop level, risk measured from the real fill: exactly -1R


def test_commission_lowers_r_by_commission_over_risk_per_lot(base_cfg) -> None:
    free, _ = _scenario_trade(base_cfg, "win")
    paid, cfg = _scenario_trade(base_cfg, "win", commission=7.0)
    drop = free.r_multiple - paid.r_multiple
    assert drop == pytest.approx(7.0 / (free.sl_pips * cfg.broker.pip_value_fallback_usd_per_lot))


def test_zero_spread_gives_a_better_fill_than_the_spread_column(base_cfg) -> None:
    gross, _ = _scenario_trade(base_cfg, "win", spread_zero=True)
    net, _ = _scenario_trade(base_cfg, "win")
    assert gross.entry < net.entry  # a long pays the ask: level + spread
    assert gross.r_multiple > net.r_multiple


def test_daily_stop_rule_is_recorded_as_a_day_end(base_cfg) -> None:
    cfg = override(base_cfg, risk__max_consecutive_stops=1)  # one stopped trade ends the day
    frame = build_pending_long_scenario(outcome="loss")
    result = run_variant(cfg, collect_candidates(cfg, frame), MarketArrays.from_frame(frame, cfg))
    assert len(result.trades) == 1
    assert [day for day, _ in result.day_ends] == ["2024-01-16"]
    assert "stopped trade" in result.day_ends[0][1]
    quiet = run_variant(base_cfg, collect_candidates(base_cfg, frame), MarketArrays.from_frame(frame, base_cfg))
    assert quiet.day_ends == []  # a single stop does not end the day under the real rule (2 in a row)


# ========================================================================================= metrics
def test_longest_losing_streak() -> None:
    assert longest_losing_streak([]) == 0
    assert longest_losing_streak([1.0, 1.0]) == 0
    assert longest_losing_streak([-1, -1, 2, -1, -1, -1, 0.0, -1]) == 3  # a 0R breakeven ends the run
    assert longest_losing_streak([-0.5] * 4) == 4


def test_max_drawdown_in_r() -> None:
    curve = np.concatenate([[0.0], np.cumsum([1.0, -1.0, -1.0, 2.0, -3.0])])  # 0 1 0 -1 1 -2
    assert max_drawdown(curve) == pytest.approx(3.0)  # from the peak 1 down to -2
    assert max_drawdown([0.0, 1.0, 2.0]) == 0.0


def test_confidence_interval() -> None:
    low, high = mean_confidence_interval([1.0, -1.0, 1.0, -1.0], z=2.0)
    assert (low + high) / 2 == pytest.approx(0.0)
    assert high == pytest.approx(2.0 * math.sqrt(4 / 3) / 2)  # z * std(ddof=1) / sqrt(n)
    assert all(math.isnan(v) for v in mean_confidence_interval([1.0], 1.96))


def _trade(number: int, r: float, outcome: str = "") -> Trade:
    t0 = pd.Timestamp("2024-01-16 09:00", tz="UTC") + pd.Timedelta(hours=number)
    return Trade(number, "long", t0, t0, t0 + pd.Timedelta(minutes=5), 190.0, 189.9, 190.2, 190.0, outcome or ("win" if r > 0 else "loss"),
                 False, 0.01, 10.0, 20.0, 2.0, 0.0, r * 1.0, 1.0, r, "10:00-13:00", 11, False, "")


def test_r_stats_on_known_trades() -> None:
    stats = r_stats([_trade(1, 2.0), _trade(2, -1.0), _trade(3, -1.0), _trade(4, 1.5)], z=1.96)
    assert stats.trades == 4 and stats.win_rate == 50.0
    assert stats.avg_r == pytest.approx(0.375) and stats.total_r == pytest.approx(1.5)
    assert stats.max_dd_r == pytest.approx(2.0) and stats.losing_streak == 2
    assert stats.ci_low < stats.avg_r < stats.ci_high
    empty = r_stats([], 1.96)
    assert empty.trades == 0 and math.isnan(empty.avg_r) and empty.losing_streak == 0


# ====================================================================================== range days
def _days(ranges: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    """One flat-ish day per entry with the requested high-low range (Israel days; 1440 candles each)."""
    pieces = []
    day = pd.Timestamp(start, tz="Asia/Jerusalem")
    for r in ranges:
        index = pd.date_range(day, periods=1440, freq="1min", name="time").tz_convert("UTC")
        price = np.full(1440, 190.0)
        high, low = price.copy(), price.copy()
        high[100], low[200] = 190.0 + r / 2, 190.0 - r / 2
        pieces.append(pd.DataFrame({"open": 190.0, "high": high, "low": low, "close": 190.0, "tick_volume": 10.0, "spread": 10.0}, index=index))
        day += pd.Timedelta(days=1)
        while day.weekday() > 4:  # skip the weekend
            day += pd.Timedelta(days=1)
    return pd.concat(pieces)


def test_range_days_use_the_atr_of_previous_days_only(base_cfg) -> None:
    cfg = override(base_cfg, study__range_days__atr_period=3, study__range_days__max_range_to_atr=1.0)
    frame = _days([1.0, 1.0, 1.0, 0.4, 2.0, 1.0])  # Mon..Mon: ATR(3) of the first three days = 1.0
    result = classify_range_days(frame, cfg)
    days = result.table
    assert pd.isna(days["atr"].iloc[2]) and days["atr"].iloc[3] == pytest.approx(1.0)
    assert days.index[3] in result.range_days  # 0.4 < 1.0 x ATR (days 0-2)
    assert days.index[4] in result.other_days  # 2.0 > ATR (days 1-3 = (1.0 + 1.0 + 0.4) / 3 = 0.8); the day is not in its own ATR
    assert days.index[5] in result.range_days  # 1.0 < ATR (days 2-4 = (1.0 + 0.4 + 2.0) / 3 = 1.13)
    assert result.unclassified_days >= 3  # warm-up days


def test_incomplete_days_are_not_classified(base_cfg) -> None:
    cfg = override(base_cfg, study__range_days__atr_period=2)
    frame = _days([1.0, 1.0, 1.0, 0.1])
    short = frame.iloc[: -1000]  # last day keeps only 440 candles (< min_day_candles)
    result = classify_range_days(short, cfg)
    assert len(result.table) == 3


# ======================================================================================== the split
def test_split_boundary_is_an_israel_midnight_at_the_requested_fraction(base_cfg) -> None:
    frame = flat_minutes("2024-01-01 00:00", 10 * 1440, 190.0)  # ten days in UTC
    boundary = split_boundary(frame, base_cfg)
    local = boundary.tz_convert("Asia/Jerusalem")
    assert (local.hour, local.minute) == (0, 0)
    assert pd.Timestamp("2024-01-07 22:00", tz="UTC") <= boundary <= pd.Timestamp("2024-01-08 00:00", tz="UTC")  # ~70% of 10 days
    with pytest.raises(ValueError, match="too short"):
        split_boundary(flat_minutes("2024-01-01 00:00", 60, 190.0), base_cfg)


# =================================================================================== end to end
@pytest.fixture(scope="module")
def study_result(base_cfg):
    return run_study(base_cfg, build_pending_long_scenario(outcome="win"))


def test_scopes_follow_the_configured_windows(base_cfg) -> None:
    assert [s.label for s in scopes_for(base_cfg)] == ["10:00-13:00", "16:00-19:00", "both windows"]


def test_study_attributes_the_trade_to_the_right_window_and_hour(study_result) -> None:
    rows = {(r.section, r.group): r for r in study_result.rows}
    assert rows[("Window", "10:00-13:00")].net.trades == 1  # signal 09:20 UTC = 11:20 Israel
    assert rows[("Window", "16:00-19:00")].net.trades == 0
    assert rows[("Window", "both windows")].net.trades == 1
    assert rows[("Hour", "11:00-12:00")].net.trades == 1
    assert sum(r.net.trades for (section, _), r in rows.items() if section == "Hour") == 1
    assert [r.group for r in study_result.rows if r.section == "Hour"] == [
        "10:00-11:00", "11:00-12:00", "12:00-13:00", "16:00-17:00", "17:00-18:00", "18:00-19:00"
    ]


def test_study_gross_is_better_than_net_and_the_trade_is_a_win(study_result) -> None:
    row = next(r for r in study_result.rows if (r.section, r.group) == ("Window", "10:00-13:00"))
    assert row.gross is not None and row.gross.avg_r > row.net.avg_r > 1.0
    assert row.net.win_rate == 100.0


def test_study_time_split_puts_the_trade_into_the_hold_out(study_result) -> None:
    split_rows = [r for r in study_result.rows if r.section == "Time split" and r.group.startswith("10:00-13:00")]
    first, last = split_rows
    assert "first 70%" in first.group and "hold-out" in last.group
    assert (first.net.trades, last.net.trades) == (0, 1)


def test_study_flags_small_samples_and_summarises(study_result) -> None:
    text = study_result.render()
    assert "1*" in study_result.table_text and "fewer than 30 trades" in study_result.table_text
    assert "NOT ENOUGH TRADES (1 < 30)" in text
    assert "rules exactly as in config.yaml (nothing tuned)" in text
    assert "no news calendar" in text.lower() or "NEWS" in text


def test_study_daily_stop_rows_are_present(study_result) -> None:
    rows = [r for r in study_result.rows if r.section == "Daily stop"]
    assert len(rows) == 3 and all("rule effect" in r.note for r in rows)
    assert "rule ended 0 day(s)" in rows[0].note


def test_study_outputs_are_written(study_result, tmp_path) -> None:
    written = write_study_outputs(tmp_path, study_result, "DATA REPORT TEXT")
    names = {p.name for p in written}
    assert {"study_table.csv", "study_report.txt", "data_report.txt", "trades_w0_full_net.csv", "trades_both_full_gross.csv"} <= names
    table = pd.read_csv(tmp_path / "study_table.csv")
    assert {"section", "group", "trades", "avg_r_net", "avg_r_gross", "longest_losing_streak"} <= set(table.columns)
    assert (tmp_path / "data_report.txt").read_text().startswith("DATA REPORT TEXT")


# ======================================================================================== verdicts
def _stats(n: int, avg: float, half: float) -> object:
    from gbpjpy_bot.backtest.metrics import RStats

    return RStats(n, 50.0, avg, avg * n, 1.0, 1, avg - half, avg + half)


def test_verdict_needs_enough_trades() -> None:
    assert _verdict(_stats(12, 0.5, 0.1), _stats(8, 0.5, 0.1), _stats(4, 0.5, 0.1), 30).startswith("NOT ENOUGH TRADES")


def test_verdict_edge_only_when_interval_and_both_parts_agree() -> None:
    strong = _verdict(_stats(120, 0.3, 0.1), _stats(80, 0.3, 0.1), _stats(40, 0.3, 0.1), 30)
    assert strong.startswith("EDGE INDICATED")
    disagree = _verdict(_stats(120, 0.3, 0.1), _stats(80, 0.5, 0.1), _stats(40, -0.1, 0.1), 30)
    assert disagree.startswith("NO DEMONSTRABLE EDGE") and "do not agree" in disagree
    includes_zero = _verdict(_stats(60, 0.1, 0.3), _stats(40, 0.1, 0.3), _stats(20, 0.1, 0.3), 30)
    assert includes_zero.startswith("NO DEMONSTRABLE EDGE") and "includes 0" in includes_zero and "hold-out has only 20" in includes_zero
    negative = _verdict(_stats(100, -0.3, 0.1), _stats(70, -0.3, 0.1), _stats(30, -0.3, 0.1), 30)
    assert negative.startswith("NO EDGE")
