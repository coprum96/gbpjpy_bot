"""Range-breakout lab: synthetic day with a known London breakout, presets, first-70% only."""

from __future__ import annotations

from datetime import time

import pandas as pd
import pytest

from gbpjpy_bot.backtest.range_breakout_study import (
    apply_range_preset,
    range_preset_names,
    run_range_breakout,
    simulate_market_position,
)
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.strategy.range_breakout import collect_signals, plan_levels, scan_day_session

from conftest import make_candles


def _london_breakout_day() -> pd.DataFrame:
    """One Israel Tuesday with a 20-pip London range 07:00-09:00 and a long breakout at 09:05 M5 close.

    Israel is UTC+2 in mid-January? Actually Asia/Jerusalem in March: check - use a summer date for UTC+3
    or winter UTC+2. 2024-03-12 is after DST start in Israel (Friday before last Sunday of March... 
    Israel DST 2024 started March 29. So 2024-03-12 is still UTC+2.

    Israel local 07:00 = 05:00 UTC; 09:00 = 07:00 UTC; 09:05 close of 09:00-09:05 M5 = 07:05 UTC.
    """
    # Build from UTC so DST is explicit: winter day 2024-02-06 (Tue), Israel = UTC+2
    # Range 07:00-09:00 Israel = 05:00-07:00 UTC: price oscillates 190.00-190.20 (20 pips)
    range_rows = []
    start = pd.Timestamp("2024-02-06 05:00", tz="UTC")
    for i in range(120):  # 05:00..06:59
        # wave between 190.00 and 190.20
        mid = 190.10 + (0.10 if (i // 10) % 2 == 0 else -0.10)
        range_rows.append((mid, max(mid, 190.20), min(mid, 190.00), mid, 10.0, 15.0))
    range_part = make_candles("2024-02-06 05:00", range_rows, minutes=1)

    # 07:00-07:04 UTC = 09:00-09:04 Israel: still inside range, then 07:00-07:05 M5 closes above
    # M5 bucket 07:00 UTC: minutes 07:00..07:04. Close of that M5 is at 07:05.
    entry_rows = []
    for i in range(5):  # 07:00..07:04
        # climb through the high; last close 190.25
        close = 190.10 + 0.03 * (i + 1)
        entry_rows.append((190.10, max(190.20, close), 190.05, close, 10.0, 15.0))
    entry_part = make_candles("2024-02-06 07:00", entry_rows, minutes=1)

    # After entry: go to TP (1.5R). Entry ask ≈ 190.25 + 1.5*point? spread 15 points = 1.5 pips = 0.015
    # entry = 190.25 + 0.015 = 190.265; range low 190.00; raw SL pips = 26.5; capped? 26.5 < 30 so SL=190.00
    # risk = 26.5 pips; TP = entry + 1.5*26.5*0.01 = 190.265 + 0.3975 = 190.6625
    after = []
    for i in range(60):  # 07:05 .. 08:04 UTC
        close = 190.30 + 0.01 * i
        after.append((close, close + 0.02, close - 0.01, close, 10.0, 15.0))
    after_part = make_candles("2024-02-06 07:05", after, minutes=1)

    # Pad history before the day and a few days after so the 70/30 split keeps this day in the first part.
    pre = make_candles("2024-02-05 00:00", [(190.1, 190.12, 190.08, 190.1, 5.0, 15.0)] * (24 * 60), minutes=1)
    post = make_candles("2024-02-07 00:00", [(190.5, 190.52, 190.48, 190.5, 5.0, 15.0)] * (10 * 24 * 60), minutes=1)
    return pd.concat([pre, range_part, entry_part, after_part, post])


def test_plan_levels_cap_stop_and_fixed_r(base_cfg) -> None:
    sl, tp, sl_pips, tp_pips, rr = plan_levels(
        "long", 190.40, 190.50, 190.00, max_sl_pips=30.0, fixed_r=1.5, pip_size=0.01
    )
    assert sl_pips == pytest.approx(30.0)  # raw 40 pips capped
    assert sl == pytest.approx(190.10)
    assert tp == pytest.approx(190.40 + 1.5 * 0.30)
    assert rr == 1.5 and tp_pips == pytest.approx(45.0)


def test_synthetic_london_day_gives_expected_entry_sl_tp(base_cfg) -> None:
    frame = _london_breakout_day()
    rb = base_cfg.range_breakout
    session = rb.sessions["london"]
    from gbpjpy_bot.data.resample import resample_ohlcv

    m5 = resample_ohlcv(frame, "M5")
    signal = scan_day_session(
        frame,
        m5,
        None,
        __import__("datetime").date(2024, 2, 6),
        session,
        rb,
        pip_size=base_cfg.instrument.pip_size,
        point_size=base_cfg.instrument.point_size,
        simulated_spread_pips=base_cfg.csv_data.simulated_spread_pips,
    )
    assert signal is not None
    assert signal.direction == "long"
    assert signal.session == "london"
    assert signal.range_pips == pytest.approx(20.0)
    # entry = M1 close of last minute of breaking M5 + spread
    assert signal.entry == pytest.approx(190.25 + 15 * base_cfg.instrument.point_size)
    assert signal.sl == pytest.approx(signal.range_low)
    assert signal.rr == pytest.approx(1.5)
    assert signal.tp == pytest.approx(signal.entry + 1.5 * (signal.entry - signal.sl))


def test_simulate_market_hits_tp(base_cfg) -> None:
    frame = _london_breakout_day()
    rb = base_cfg.range_breakout
    signals = collect_signals(
        frame,
        rb,
        pip_size=base_cfg.instrument.pip_size,
        point_size=base_cfg.instrument.point_size,
        simulated_spread_pips=base_cfg.csv_data.simulated_spread_pips,
    )
    assert len(signals) == 1
    signal = signals[0]
    arrays = MarketArrays.from_frame(frame, base_cfg)
    force = int(arrays.index.searchsorted(signal.close_at, side="left"))
    finished, exit_index, exit_price, outcome = simulate_market_position(
        arrays, signal.m1_index, signal.direction, signal.entry, signal.sl, signal.tp, force_exit_index=force
    )
    assert finished and outcome == "win"
    assert exit_price == pytest.approx(signal.tp)


def test_range_presets_exist_and_base_is_clean(base_cfg) -> None:
    names = range_preset_names(base_cfg)
    assert names[0] == "base"
    for needed in ("rr_1_0", "rr_2_0", "window_08_09", "window_06_09", "trend_m15_ema50", "asian", "london", "new_york", "multi_session"):
        assert needed in names
    assert base_cfg.range_breakout.presets["base"].overrides == {}
    assert apply_range_preset(base_cfg, "rr_1_0").range_breakout.fixed_r == 1.0
    assert apply_range_preset(base_cfg, "rr_2_0").range_breakout.fixed_r == 2.0
    assert apply_range_preset(base_cfg, "window_08_09").range_breakout.sessions["london"].range_start == time(8, 0)
    assert apply_range_preset(base_cfg, "window_06_09").range_breakout.sessions["london"].range_start == time(6, 0)
    assert apply_range_preset(base_cfg, "trend_m15_ema50").range_breakout.trend_filter.enabled is True
    multi = apply_range_preset(base_cfg, "multi_session").range_breakout
    assert multi.sessions_enabled == ["asian", "london", "new_york"]
    assert multi.max_trades_per_day == 3


def test_run_range_breakout_first_part_only_and_reports_stats(base_cfg, tmp_path) -> None:
    frame = _london_breakout_day()
    result = run_range_breakout(
        base_cfg,
        frame,
        ["base", "rr_1_0"],
        jobs=1,
        batch_size=2,
        use_cache=False,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )
    assert "FIRST 70%" in result.text and "hold-out" in result.text.lower()
    assert "LAST 30%" not in result.text
    assert result.runs["base"].trades >= 1
    assert result.runs["base"].trades_per_week > 0
    assert "win_rate" in result.text or "win%" in result.text
    assert (tmp_path / "results").exists()
    if result.runs["base"].trades < base_cfg.backtest.min_trades_for_confidence:
        assert "fewer than 30 trades" in result.text


def test_demo_guard_untouched_by_range_breakout() -> None:
    import inspect

    from gbpjpy_bot.broker import mt5_broker

    assert mt5_broker.DEMO_TRADE_MODE == 0
    source = inspect.getsource(mt5_broker.MT5Broker._require_demo)
    assert "cfg" not in source and "config" not in source


def test_holdout_lock_refuses_a_second_run(base_cfg, tmp_path) -> None:
    from gbpjpy_bot.backtest.range_breakout_study import HoldoutLockError, run_range_breakout_holdout, write_holdout_lock

    frame = _london_breakout_day()
    results = tmp_path / "results"
    write_holdout_lock(results, preset="trend_m15_ema50", config_hash_value="abc", data_fingerprint="def")
    with pytest.raises(HoldoutLockError, match="hold-out already used"):
        run_range_breakout_holdout(base_cfg, frame, "trend_m15_ema50", results_dir=results)
    # and a completed first run locks out the next
    results2 = tmp_path / "results2"
    first = run_range_breakout_holdout(base_cfg, frame, "trend_m15_ema50", results_dir=results2)
    assert first.lock_path.is_file()
    assert first.results_path.name == "holdout_trend_m15_ema50.csv"
    assert first.results_path.is_file()
    with pytest.raises(HoldoutLockError):
        run_range_breakout_holdout(base_cfg, frame, "trend_m15_ema50", results_dir=results2)


def test_holdout_slice_does_not_overlap_first_70(base_cfg, tmp_path) -> None:
    from gbpjpy_bot.backtest.range_breakout_study import run_range_breakout_holdout
    from gbpjpy_bot.backtest.study import split_boundary

    frame = _london_breakout_day()
    boundary = split_boundary(frame, base_cfg)
    result = run_range_breakout_holdout(
        base_cfg, frame, "trend_m15_ema50", results_dir=tmp_path / "results"
    )
    for trade in result.first_trades:
        assert trade.signal_time < boundary, trade.signal_time
    for trade in result.last_trades:
        assert trade.signal_time >= boundary, trade.signal_time
    assert "LAST 30%" in result.text or "hold-out" in result.text.lower()
    assert "POSITIVE" in result.text or "NOT positive" in result.text
    assert "at least 30" in result.text or "BELOW 30" in result.text
