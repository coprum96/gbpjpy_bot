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
    from gbpjpy_bot.backtest.range_breakout_study import ny_lab_preset_names

    names = range_preset_names(base_cfg)
    assert names[0] == "base"
    for needed in ("rr_1_0", "rr_2_0", "window_08_09", "window_06_09", "trend_m15_ema50", "asian", "london", "new_york", "multi_session"):
        assert needed in names
    ny_needed = (
        "ny_open_range_15",
        "ny_open_range_15_rr_1_0",
        "ny_open_range_30",
        "ny_open_range_30_rr_1_0",
        "ny_fade",
        "ny_fade_rr_1_0",
        "ny_retest",
        "ny_retest_rr_1_0",
        "ny_trend",
        "ny_trend_rr_1_0",
        "ny_trend_london_dir",
        "ny_trend_london_dir_rr_1_0",
    )
    for needed in ny_needed:
        assert needed in names
    assert ny_lab_preset_names(base_cfg) == list(ny_needed)
    # Frozen London hold-out candidate must stay untouched.
    assert base_cfg.range_breakout.presets["trend_m15_ema50"].overrides == {"trend_filter.enabled": True}
    assert base_cfg.range_breakout.presets["base"].overrides == {}
    assert apply_range_preset(base_cfg, "rr_1_0").range_breakout.fixed_r == 1.0
    assert apply_range_preset(base_cfg, "rr_2_0").range_breakout.fixed_r == 2.0
    assert apply_range_preset(base_cfg, "window_08_09").range_breakout.sessions["london"].range_start == time(8, 0)
    assert apply_range_preset(base_cfg, "window_06_09").range_breakout.sessions["london"].range_start == time(6, 0)
    assert apply_range_preset(base_cfg, "trend_m15_ema50").range_breakout.trend_filter.enabled is True
    multi = apply_range_preset(base_cfg, "multi_session").range_breakout
    assert multi.sessions_enabled == ["asian", "london", "new_york"]
    assert multi.max_trades_per_day == 3
    ny15 = apply_range_preset(base_cfg, "ny_open_range_15").range_breakout
    assert ny15.sessions_enabled == ["ny_cash_15"]
    assert ny15.sessions["ny_cash_15"].timezone == "America/New_York"
    assert ny15.sessions["ny_cash_15"].range_start == time(9, 30)
    assert ny15.sessions["ny_cash_15"].range_end == time(10, 0)
    fade = apply_range_preset(base_cfg, "ny_fade").range_breakout
    assert fade.entry_style == "fade" and fade.fade_max_bars == 3
    retest = apply_range_preset(base_cfg, "ny_retest").range_breakout
    assert retest.entry_style == "retest" and retest.retest_max_bars == 6
    london_dir = apply_range_preset(base_cfg, "ny_trend_london_dir").range_breakout
    assert london_dir.require_london_same_direction is True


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


def _ny_cash_day(*, style: str) -> pd.DataFrame:
    """Synthetic Tuesday with a 20-pip US cash-open range and a known post-open path.

    Winter EST (UTC-5): range 09:30-10:00 NY = 14:30-15:00 UTC; entry from 15:00 UTC.
    ``style``:
      * ``fade`` — breakout long on first M5, then close back inside on the 2nd following M5.
      * ``retest`` — breakout long, touch the high on next M5, close beyond again on the M5 after that.
      * ``breakout_only`` — breakout long and stay above (no fade / no retest).
    """
    from datetime import date as date_cls

    assert date_cls(2024, 2, 6).weekday() == 1  # Tuesday
    # Range 14:30-14:59 UTC: 190.00-190.20
    range_rows = []
    for i in range(30):
        mid = 190.10 + (0.10 if (i // 5) % 2 == 0 else -0.10)
        range_rows.append((mid, max(mid, 190.20), min(mid, 190.00), mid, 10.0, 15.0))
    range_part = make_candles("2024-02-06 14:30", range_rows, minutes=1)

    # First entry M5 15:00-15:04 UTC: close above range high (long breakout).
    breakout = []
    for i in range(5):
        close = 190.15 + 0.03 * (i + 1)  # ends at 190.30
        breakout.append((190.20, max(190.25, close), 190.15, close, 10.0, 15.0))
    breakout_part = make_candles("2024-02-06 15:00", breakout, minutes=1)

    if style == "fade":
        # Next M5 15:05-15:09: still outside (extends extreme).
        still_out = []
        for i in range(5):
            close = 190.32 + 0.01 * i
            still_out.append((190.30, close + 0.02, 190.28, close, 10.0, 15.0))
        still_part = make_candles("2024-02-06 15:05", still_out, minutes=1)
        # M5 15:10-15:14: closes back inside the range (fade trigger). Closed-candle only.
        fade_rows = []
        for i in range(5):
            close = 190.28 - 0.04 * (i + 1)  # ends at 190.08 (inside 190.00-190.20)
            fade_rows.append((190.30, 190.32, min(190.05, close), close, 10.0, 15.0))
        fade_part = make_candles("2024-02-06 15:10", fade_rows, minutes=1)
        tail = make_candles(
            "2024-02-06 15:15",
            [(190.08, 190.10, 190.06, 190.08, 5.0, 15.0)] * 45,
            minutes=1,
        )
        entry_block = pd.concat([breakout_part, still_part, fade_part, tail])
    elif style == "retest":
        # M5 15:05-15:09: dips to the broken level (retest) but closes still above? or inside then beyond.
        # Retest: low touches 190.20; close can be above or below — then next M5 closes beyond again.
        retest_rows = []
        for i in range(5):
            # Touch the broken level on the low; M5 close stays inside (not beyond yet).
            close = 190.18
            retest_rows.append((190.22, 190.24, 190.17, close, 10.0, 15.0))  # low 190.17 <= 190.20
        retest_part = make_candles("2024-02-06 15:05", retest_rows, minutes=1)
        # M5 15:10-15:14: closes back beyond the level (entry).
        beyond = []
        for i in range(5):
            close = 190.22 + 0.02 * (i + 1)  # ends 190.32
            beyond.append((190.20, max(190.25, close), 190.18, close, 10.0, 15.0))
        beyond_part = make_candles("2024-02-06 15:10", beyond, minutes=1)
        tail = make_candles(
            "2024-02-06 15:15",
            [(190.32, 190.34, 190.30, 190.32, 5.0, 15.0)] * 45,
            minutes=1,
        )
        entry_block = pd.concat([breakout_part, retest_part, beyond_part, tail])
    else:
        # Stay above the range — no fade / no qualifying retest+beyond sequence required.
        stay = []
        for i in range(60):
            close = 190.30 + 0.005 * i
            stay.append((close, close + 0.02, close - 0.01, close, 10.0, 15.0))
        entry_block = pd.concat([breakout_part, make_candles("2024-02-06 15:05", stay, minutes=1)])

    pre = make_candles("2024-02-05 00:00", [(190.1, 190.12, 190.08, 190.1, 5.0, 15.0)] * (24 * 60), minutes=1)
    post = make_candles("2024-02-07 00:00", [(190.3, 190.32, 190.28, 190.3, 5.0, 15.0)] * (10 * 24 * 60), minutes=1)
    return pd.concat([pre, range_part, entry_block, post])


def test_ny_fade_enters_against_breakout_on_closed_m5_only(base_cfg) -> None:
    from datetime import date as date_cls

    from gbpjpy_bot.data.resample import resample_ohlcv

    frame = _ny_cash_day(style="fade")
    rb = apply_range_preset(base_cfg, "ny_fade").range_breakout
    session = rb.sessions["ny_cash_15"]
    m5 = resample_ohlcv(frame, "M5")
    signal = scan_day_session(
        frame,
        m5,
        None,
        date_cls(2024, 2, 6),
        session,
        rb,
        pip_size=base_cfg.instrument.pip_size,
        point_size=base_cfg.instrument.point_size,
        simulated_spread_pips=base_cfg.csv_data.simulated_spread_pips,
    )
    assert signal is not None
    assert signal.style == "fade"
    assert signal.direction == "short"  # against the long breakout
    assert signal.session == "ny_cash_15"
    # Stop beyond the breakout extreme (above the post-breakout highs), not the range high alone.
    assert signal.sl >= signal.range_high
    # Entry uses only a closed M5: signal_time is an M5 close instant.
    assert signal.signal_time.minute % 5 == 0
    # No look-ahead: the fade close is the 15:15 UTC close of the 15:10 M5.
    assert signal.signal_time == pd.Timestamp("2024-02-06 15:15", tz="UTC")


def test_ny_fade_skips_when_price_never_returns_inside(base_cfg) -> None:
    from datetime import date as date_cls

    from gbpjpy_bot.data.resample import resample_ohlcv

    frame = _ny_cash_day(style="breakout_only")
    rb = apply_range_preset(base_cfg, "ny_fade").range_breakout
    m5 = resample_ohlcv(frame, "M5")
    signal = scan_day_session(
        frame,
        m5,
        None,
        date_cls(2024, 2, 6),
        rb.sessions["ny_cash_15"],
        rb,
        pip_size=base_cfg.instrument.pip_size,
        point_size=base_cfg.instrument.point_size,
        simulated_spread_pips=base_cfg.csv_data.simulated_spread_pips,
    )
    assert signal is None


def test_ny_retest_enters_after_touch_then_close_beyond(base_cfg) -> None:
    from datetime import date as date_cls

    from gbpjpy_bot.data.resample import resample_ohlcv

    frame = _ny_cash_day(style="retest")
    rb = apply_range_preset(base_cfg, "ny_retest").range_breakout
    m5 = resample_ohlcv(frame, "M5")
    signal = scan_day_session(
        frame,
        m5,
        None,
        date_cls(2024, 2, 6),
        rb.sessions["ny_cash_15"],
        rb,
        pip_size=base_cfg.instrument.pip_size,
        point_size=base_cfg.instrument.point_size,
        simulated_spread_pips=base_cfg.csv_data.simulated_spread_pips,
    )
    assert signal is not None
    assert signal.style == "retest"
    assert signal.direction == "long"
    assert signal.signal_time == pd.Timestamp("2024-02-06 15:15", tz="UTC")
    assert signal.sl < signal.entry
    assert signal.rr == pytest.approx(1.5)


def test_ny_retest_skips_without_retest_within_window(base_cfg) -> None:
    from datetime import date as date_cls

    from gbpjpy_bot.data.resample import resample_ohlcv

    frame = _ny_cash_day(style="breakout_only")
    rb = apply_range_preset(base_cfg, "ny_retest").range_breakout
    m5 = resample_ohlcv(frame, "M5")
    signal = scan_day_session(
        frame,
        m5,
        None,
        date_cls(2024, 2, 6),
        rb.sessions["ny_cash_15"],
        rb,
        pip_size=base_cfg.instrument.pip_size,
        point_size=base_cfg.instrument.point_size,
        simulated_spread_pips=base_cfg.csv_data.simulated_spread_pips,
    )
    assert signal is None


def test_trend_filter_skips_first_breakout_and_keeps_scanning(base_cfg, monkeypatch) -> None:
    """Frozen London behaviour: a trend miss must ``continue``, not reject the whole day.

    Regression for 3e01155 which took only the first breakout and returned None when the
    M15 EMA slope disagreed, cutting trend_m15_ema50 from 444 to 314 trades.
    """
    from datetime import date as date_cls

    import gbpjpy_bot.strategy.range_breakout as rb_mod
    from gbpjpy_bot.config import RangeBreakoutTrendFilterCfg
    from gbpjpy_bot.data.resample import resample_ohlcv

    # Allow only longs (simulates a rising M15 EMA50 slope).
    monkeypatch.setattr(
        rb_mod,
        "_trend_allows",
        lambda direction, m15, as_of, period: direction == "long",
    )

    # Range 07:00-09:00 Israel = 05:00-07:00 UTC: 190.00-190.20
    range_rows = []
    for i in range(120):
        mid = 190.10 + (0.10 if (i // 10) % 2 == 0 else -0.10)
        range_rows.append((mid, max(mid, 190.20), min(mid, 190.00), mid, 10.0, 15.0))
    range_part = make_candles("2024-02-06 05:00", range_rows, minutes=1)

    # First M5: short breakout (trend rejects → must keep scanning).
    short_rows = []
    for i in range(5):
        close = 190.05 - 0.02 * (i + 1)
        short_rows.append((190.05, 190.08, min(189.90, close), close, 10.0, 15.0))
    short_part = make_candles("2024-02-06 07:00", short_rows, minutes=1)

    inside = make_candles(
        "2024-02-06 07:05",
        [(190.10, 190.12, 190.08, 190.10, 10.0, 15.0)] * 5,
        minutes=1,
    )

    # Later M5: long breakout (trend accepts).
    long_rows = []
    for i in range(5):
        close = 190.15 + 0.03 * (i + 1)
        long_rows.append((190.15, max(190.20, close), 190.10, close, 10.0, 15.0))
    long_part = make_candles("2024-02-06 07:10", long_rows, minutes=1)

    tail = make_candles(
        "2024-02-06 07:15",
        [(190.30, 190.32, 190.28, 190.30, 5.0, 15.0)] * 60,
        minutes=1,
    )
    pre = make_candles("2024-02-05 00:00", [(190.1, 190.12, 190.08, 190.1, 5.0, 15.0)] * (24 * 60), minutes=1)
    frame = pd.concat([pre, range_part, short_part, inside, long_part, tail])

    rb = base_cfg.range_breakout.model_copy(
        update={"trend_filter": RangeBreakoutTrendFilterCfg(enabled=True, timeframe="M15", ema_period=50)}
    )
    m5 = resample_ohlcv(frame, "M5")
    m15 = resample_ohlcv(frame, "M15")
    signal = scan_day_session(
        frame,
        m5,
        m15,
        date_cls(2024, 2, 6),
        rb.sessions["london"],
        rb,
        pip_size=base_cfg.instrument.pip_size,
        point_size=base_cfg.instrument.point_size,
        simulated_spread_pips=base_cfg.csv_data.simulated_spread_pips,
    )
    assert signal is not None
    assert signal.direction == "long"
    assert signal.signal_time == pd.Timestamp("2024-02-06 07:15", tz="UTC")


def test_ny_lab_combined_row_uses_london_trend_and_best_ny(base_cfg, tmp_path) -> None:
    """Combined report row appears when NY presets run; hold-out never scanned."""
    frame = _london_breakout_day()
    # Pad enough that London trend can run; NY cash window on this frame has no range bars → 0 NY trades.
    result = run_range_breakout(
        base_cfg,
        frame,
        ["ny_open_range_15", "ny_open_range_15_rr_1_0"],
        jobs=1,
        batch_size=3,
        use_cache=False,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )
    assert "FIRST 70%" in result.text
    assert "LAST 30%" not in result.text
    assert "trend_m15_ema50" in result.runs
    assert any(name.startswith("london_trend+") for name in result.runs)
    assert "combined:" in result.text
