"""Backtest engine, metrics, sweep and reports (on the synthetic 'pending' scenarios)."""

from __future__ import annotations

import dataclasses
import math

import pandas as pd
import pytest

from gbpjpy_bot.backtest.engine import (
    CandidateSet,
    Trade,
    collect_candidates,
    run_variant,
    variant_config,
)
from gbpjpy_bot.backtest.metrics import compute_metrics, max_drawdown
from gbpjpy_bot.backtest.report import by_hour_table, by_window_table, side_by_side, sweep_table
from gbpjpy_bot.backtest.runner import run_backtest
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.backtest.sweep import one_factor_tables, run_sweep
from gbpjpy_bot.sample_data import build_long_scenario, build_pending_long_scenario, mirror_scenario
from conftest import override


def _run(cfg, frame, **variant):
    candidates = collect_candidates(cfg, frame)
    arrays = MarketArrays.from_frame(frame, cfg)
    return run_variant(variant_config(cfg, **variant), candidates, arrays), candidates, arrays


def _trade(number: int, r: float, usd: float, outcome: str, hour: int = 10, window: str = "10:00-13:00") -> Trade:
    t = pd.Timestamp("2024-01-16 08:00", tz="UTC")
    return Trade(number, "long", t, t, t, 100.0, 99.9, 100.2, 100.0, outcome, False, 0.01, 10.0, 20.0, 2.0, 0.0, usd, 1.0, r, window, hour, False, "")


# --------------------------------------------------------------------------- metrics
def test_max_drawdown() -> None:
    assert max_drawdown([0, 1, 3, 2, 0, 4]) == 3
    assert max_drawdown([]) == 0.0


def test_metrics_basic_values() -> None:
    trades = [_trade(1, 2.0, 10.0, "win"), _trade(2, -1.0, -5.0, "loss"), _trade(3, 0.0, 0.0, "be"), _trade(4, -1.0, -5.0, "loss")]
    m = compute_metrics(trades, 1000.0)
    assert (m.trades, m.wins, m.losses, m.breakevens) == (4, 1, 2, 1)
    assert m.win_rate == pytest.approx(25.0)
    assert m.avg_r == pytest.approx(0.0) and m.total_r == pytest.approx(0.0)
    assert m.expectancy_usd == pytest.approx(0.0) and m.profit_factor == pytest.approx(1.0)
    assert m.max_dd_r == pytest.approx(2.0)  # cumulative R: 2, 1, 1, 0 -> peak 2, trough 0
    assert m.max_dd_pct == pytest.approx(10.0 / 1010.0 * 100.0)


def test_metrics_without_trades_or_losses() -> None:
    empty = compute_metrics([], 1000.0)
    assert empty.trades == 0 and math.isnan(empty.win_rate) and empty.max_dd_r == 0.0
    assert compute_metrics([_trade(1, 1.0, 5.0, "win")], 1000.0).profit_factor == math.inf


# --------------------------------------------------------------------------- candidates and trades
def test_setup_already_broken_before_the_m5_close_is_a_missed_entry(base_cfg) -> None:
    candidates = collect_candidates(base_cfg, build_long_scenario())
    assert candidates.candidates == ()  # the stop level broke at 09:17, M5 confirmation came at 09:20


@pytest.mark.parametrize("outcome,expected", [("win", "win"), ("loss", "loss"), ("be", "be")])
def test_pending_setup_is_traded_to_its_outcome(base_cfg, outcome, expected) -> None:
    result, candidates, _ = _run(base_cfg, build_pending_long_scenario(outcome=outcome))
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.outcome == expected and trade.direction == "long"
    assert trade.signal_time == pd.Timestamp("2024-01-16 09:20", tz="UTC")
    assert trade.window == "10:00-13:00" and trade.hour_israel == 11
    assert trade.lot == pytest.approx(0.06) and trade.risk_usd <= 5.0 + 1e-9  # <= 0.5% of 1000 USD
    assert result.final_balance == pytest.approx(1000.0 + trade.pnl_usd)


def test_win_and_loss_r_multiples(base_cfg) -> None:
    win, _, _ = _run(base_cfg, build_pending_long_scenario(outcome="win"))
    loss, _, _ = _run(base_cfg, build_pending_long_scenario(outcome="loss"))
    assert win.trades[0].r_multiple == pytest.approx(1.52, abs=0.05) and win.trades[0].pnl_usd > 0
    assert loss.trades[0].r_multiple == pytest.approx(-1.0, abs=0.001)


def test_breakeven_setting_changes_the_outcome(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="be")
    with_be, _, _ = _run(base_cfg, frame)
    without, _, _ = _run(base_cfg, frame, breakeven_off=True)
    assert with_be.trades[0].outcome == "be" and with_be.trades[0].r_multiple == pytest.approx(0.0, abs=0.001)
    assert without.trades[0].outcome == "loss"


def test_min_rr_and_max_sl_variants_filter_the_setup(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="win")  # planned R:R 1.91, SL 9.7 pips
    assert len(_run(base_cfg, frame, min_rr=1.5)[0].trades) == 1
    assert len(_run(base_cfg, frame, min_rr=2.0)[0].trades) == 0
    assert len(_run(base_cfg, frame, max_sl_pips=10)[0].trades) == 1
    assert len(_run(base_cfg, frame, max_sl_pips=9)[0].trades) == 0


def test_session_mode_variants(base_cfg) -> None:
    cfg = override(base_cfg, session__windows=[{"start": "12:00", "end": "13:00"}])  # setup is at 11:20 Israel
    frame = build_pending_long_scenario(outcome="win")
    assert len(_run(cfg, frame, mode="windows")[0].trades) == 0
    any_time, _, _ = _run(cfg, frame, mode="any_time")
    assert len(any_time.trades) == 1 and any_time.trades[0].window == "outside windows"


def test_short_setup_is_traded_too(base_cfg) -> None:
    result, _, _ = _run(base_cfg, mirror_scenario(build_pending_long_scenario(outcome="win")))
    assert len(result.trades) == 1 and result.trades[0].direction == "short" and result.trades[0].outcome == "win"


def test_a_forbidden_direction_is_not_traded(base_cfg) -> None:
    cfg = override(base_cfg, trading__allowed_directions=["short"])
    assert _run(cfg, build_pending_long_scenario(outcome="win"))[0].trades == []


def test_risk_limits_are_shared_by_all_windows(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="win")
    first_part = frame.loc[frame.index < pd.Timestamp("2024-01-16 09:40", tz="UTC")]
    later = frame.loc[frame.index >= pd.Timestamp("2024-01-16 05:00", tz="UTC")].copy()
    later.index = later.index + pd.Timedelta(hours=5)  # the same setup again, 16:20 Israel = second window
    combined = pd.concat([first_part, later])
    base = collect_candidates(base_cfg, first_part).candidates[0]
    engulf_time = combined.index[base.engulf_index] + pd.Timedelta(hours=5)
    again = dataclasses.replace(
        base,
        as_of=base.as_of + pd.Timedelta(hours=5),
        engulf_index=int(combined.index.get_loc(engulf_time)),
        ctx=dataclasses.replace(base.ctx, as_of=base.ctx.as_of + pd.Timedelta(hours=5)),
    )
    candidates = CandidateSet((base, again), 2, 2, combined.index[0], combined.index[-1])
    arrays = MarketArrays.from_frame(combined, base_cfg)

    both = run_variant(base_cfg, candidates, arrays)
    assert [t.window for t in both.trades] == ["10:00-13:00", "16:00-19:00"]

    capped = run_variant(override(base_cfg, risk__max_trades_per_day=1), candidates, arrays)
    assert [t.window for t in capped.trades] == ["10:00-13:00"]  # the daily cap spans both windows
    assert capped.refusals and "trades today" in next(iter(capped.refusals))


def test_trade_log_has_israel_hour_and_window_for_reports(base_cfg) -> None:
    result, _, _ = _run(base_cfg, build_pending_long_scenario(outcome="win"))
    assert "10:00-13:00" in by_window_table(result, base_cfg)
    assert "11:00" in by_hour_table(result, base_cfg)


# --------------------------------------------------------------------------- sweep and runner
def test_sweep_covers_the_configured_grid(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="win")
    candidates = collect_candidates(base_cfg, frame)
    arrays = MarketArrays.from_frame(frame, base_cfg)
    points = run_sweep(base_cfg, candidates, arrays)
    assert len(points) == 2 * 4 * 3 * 3  # modes x min_rr x max_sl x breakeven
    by_key = {(p.mode, p.min_rr, p.max_sl_pips, p.breakeven): p for p in points}
    assert by_key[("windows", 1.2, 20.0, 1.0)].metrics.trades == 1
    assert by_key[("windows", 2.0, 20.0, 1.0)].metrics.trades == 0
    assert by_key[("windows", 1.2, 10.0, None)].metrics.trades == 1
    tables = one_factor_tables(base_cfg, candidates, arrays)
    assert [len(tables[k]) for k in ("min_rr", "max_sl_pips", "breakeven")] == [8, 6, 6]
    assert "min R:R" in sweep_table(tables["min_rr"], base_cfg)


def test_run_backtest_report_text(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="win")
    text = run_backtest(base_cfg, frame, sweep=True, out_dir=tmp_path)
    for expected in (
        "windows vs any_time",
        "by entry window",
        "by hour of day",
        "sweep: min R:R",
        "sweep: max SL",
        "sweep: breakeven trigger",
        "low sample",
    ):
        assert expected in text
    assert (tmp_path / "trades_windows.csv").exists() and (tmp_path / "sweep.csv").exists()
    assert "windows" in side_by_side({"windows": _run(base_cfg, frame)[0]}, base_cfg)


def test_variant_config_breakeven_options(base_cfg) -> None:
    off = variant_config(base_cfg, breakeven_off=True)
    assert off.take_profit.breakeven.enabled is False
    on = variant_config(off, breakeven_trigger_r=0.8)
    assert on.take_profit.breakeven.enabled and on.take_profit.breakeven.trigger_r == 0.8
