"""Dry-run paper trading: virtual open, M5 SL/TP, session flat, restart."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from gbpjpy_bot.config import Config
from gbpjpy_bot.live.demo_report import format_demo_report, load_demo_closes
from gbpjpy_bot.live.demo_run import (
    DemoDayState,
    DemoRunner,
    signal_key,
    virtual_m5_exit,
    virtual_r_multiple,
)
from gbpjpy_bot.risk.manager import SymbolSpec
from gbpjpy_bot.strategy.range_breakout import RangeBreakoutSignal
from tests.test_mt5_broker import make_broker


def _runner(base_cfg, tmp_path, *, dry_run: bool = True) -> DemoRunner:
    payload = base_cfg.model_dump(mode="python")
    payload.setdefault("demo_run", {})
    payload["demo_run"]["dry_run_spread_pips"] = 0.0
    payload["demo_run"]["dry_run_slippage_pips"] = 0.0
    cfg = Config.model_validate(payload)
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _ = make_broker(cfg)
    broker.connect()
    return DemoRunner(cfg, broker, dry_run=dry_run, preset_name="trend_m15_ema50")


def _signal(signal_time: pd.Timestamp) -> RangeBreakoutSignal:
    return RangeBreakoutSignal(
        day=date(2024, 2, 6),
        session="london",
        direction="long",
        range_high=190.2,
        range_low=190.0,
        range_pips=20.0,
        signal_time=signal_time,
        entry=190.25,
        sl=190.0,
        tp=190.625,
        sl_pips=25.0,
        tp_pips=37.5,
        rr=1.5,
        m1_index=0,
        close_at=pd.Timestamp("2024-02-06 14:00", tz="UTC"),
    )


def _m1_window(
    start: pd.Timestamp,
    *,
    minutes: int,
    open_: float,
    high: float,
    low: float,
    close: float,
) -> pd.DataFrame:
    """Build ``minutes`` M1 bars with identical OHLC (enough to close M5 buckets)."""
    idx = pd.date_range(start, periods=minutes, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": 1.0,
            "spread": 0.0,
        },
        index=pd.DatetimeIndex(idx, name="time"),
    )


def _open_virtual(
    runner: DemoRunner,
    *,
    entry_time: pd.Timestamp,
    rr: float = 1.5,
    direction: str = "long",
    entry: float = 190.25,
    sl: float = 190.0,
    tp: float = 190.625,
    risk_usd: float = 250.0,
) -> None:
    runner.state = DemoDayState(
        day="2024-02-06",
        trades=1,
        open_ticket=-1,
        open_risk_usd=risk_usd,
        open_entry=entry,
        open_sl=sl,
        open_tp=tp,
        open_direction=direction,
        open_lot=1.0,
        open_time=entry_time.isoformat(),
        open_rr=rr,
        ticket_risk_usd={"-1": risk_usd},
        ticket_meta={
            "-1": {
                "entry": entry,
                "sl": sl,
                "tp": tp,
                "lot": 1.0,
                "direction": direction,
                "time": entry_time.isoformat(),
                "rr": rr,
                "virtual": True,
            }
        },
    )


def test_virtual_m5_exit_sl_wins_same_candle() -> None:
    assert virtual_m5_exit("long", 190.0, 190.5, [190.6], [189.9]) == (190.0, "sl")
    assert virtual_m5_exit("long", 190.0, 190.5, [190.6], [190.1]) == (190.5, "tp")
    assert virtual_m5_exit("short", 190.5, 190.0, [190.6], [189.9]) == (190.5, "sl")
    # Short TP needs ask (= bid + spread) ≤ TP; bid alone at 189.99 is not enough with 0.02 spread.
    assert virtual_m5_exit("short", 190.5, 190.0, [190.2], [189.99], spread_price=0.02) is None
    assert virtual_m5_exit("short", 190.5, 190.0, [190.2], [189.98], spread_price=0.02) == (190.0, "tp")


def test_virtual_r_multiple_applies_slippage_only_by_default() -> None:
    assert virtual_r_multiple("sl", rr=1.5, sl_pips=25.0, slippage_pips=0.0) == pytest.approx(-1.0)
    assert virtual_r_multiple("tp", rr=1.5, sl_pips=25.0, slippage_pips=0.0) == pytest.approx(1.5)
    # Spread is ignored when already embedded in fill/trigger prices (default).
    assert virtual_r_multiple(
        "sl", rr=1.5, sl_pips=25.0, slippage_pips=0.0, spread_pips=2.5
    ) == pytest.approx(-1.0)
    assert virtual_r_multiple(
        "tp", rr=1.5, sl_pips=25.0, slippage_pips=0.5, spread_pips=2.5
    ) == pytest.approx(1.5 - 0.5 / 25.0)
    # Opt-in only when fill/exit did not include spread.
    assert virtual_r_multiple(
        "sl",
        rr=1.5,
        sl_pips=25.0,
        slippage_pips=0.0,
        spread_pips=2.5,
        spread_already_in_price=False,
    ) == pytest.approx(-1.1)


def test_paper_sl_hit_updates_state_and_telegram(base_cfg, tmp_path, _isolate_telegram) -> None:
    runner = _runner(base_cfg, tmp_path)
    entry = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    _open_virtual(runner, entry_time=entry)
    # Next M5 (07:05–07:10) spikes down through SL.
    m1 = _m1_window(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        minutes=5,
        open_=190.25,
        high=190.30,
        low=189.95,
        close=190.10,
    )
    now = pd.Timestamp("2024-02-06 07:10", tz="UTC")
    runner._resolve_virtual_on_m5(now, m1, 50_000.0)

    assert runner.state.open_ticket == 0
    assert runner.state.realized_r == pytest.approx(-1.0)
    assert runner.state.consecutive_losses == 1
    assert runner.state.lifetime_closes == 1
    assert runner.state.lifetime_wins == 0
    assert runner.state.lifetime_r == pytest.approx(-1.0)
    assert -1 in runner.state.booked_close_tickets
    text = runner.log.trades_csv.read_text(encoding="utf-8")
    assert "close" in text
    assert any("ЗАКРЫТО" in m for m in runner._tg.messages)


def test_paper_tp_hit(base_cfg, tmp_path, _isolate_telegram) -> None:
    runner = _runner(base_cfg, tmp_path)
    entry = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    _open_virtual(runner, entry_time=entry, rr=1.5)
    m1 = _m1_window(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        minutes=5,
        open_=190.25,
        high=190.70,
        low=190.20,
        close=190.60,
    )
    runner._resolve_virtual_on_m5(pd.Timestamp("2024-02-06 07:10", tz="UTC"), m1, 50_000.0)

    assert runner.state.open_ticket == 0
    assert runner.state.realized_r == pytest.approx(1.5)
    assert runner.state.consecutive_losses == 0
    assert runner.state.lifetime_wins == 1
    assert runner.state.lifetime_r == pytest.approx(1.5)


def test_paper_same_candle_sl_before_tp(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    entry = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    _open_virtual(runner, entry_time=entry, rr=1.5)
    m1 = _m1_window(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        minutes=5,
        open_=190.25,
        high=190.70,  # TP touched
        low=189.90,  # SL touched — wins the tie
        close=190.40,
    )
    runner._resolve_virtual_on_m5(pd.Timestamp("2024-02-06 07:10", tz="UTC"), m1, 50_000.0)
    assert runner.state.realized_r == pytest.approx(-1.0)
    assert runner.state.lifetime_wins == 0


def test_paper_end_of_session_close(base_cfg, tmp_path, _isolate_telegram) -> None:
    runner = _runner(base_cfg, tmp_path)
    entry = pd.Timestamp("2024-02-06 10:00", tz="UTC")
    _open_virtual(runner, entry_time=entry)
    # London close_at for trend_m15_ema50 is 16:00 Israel → 14:00 UTC in winter.
    now = pd.Timestamp("2024-02-06 14:00", tz="UTC")
    runner._force_flat_if_needed(now, runner._open_positions(), 50_000.0)

    assert runner.state.open_ticket == 0
    assert -1 in runner.state.booked_close_tickets
    text = runner.log.trades_csv.read_text(encoding="utf-8")
    assert "force_close" in text
    assert "close" in text
    closes = load_demo_closes(runner.log.trades_csv)
    assert len(closes) >= 1
    report = format_demo_report(runner.cfg, runner.log.trades_csv)
    assert "paper closes included" in report


def test_paper_session_flat_prefers_prior_sl_hit(base_cfg, tmp_path) -> None:
    """At session end / restart, walk M5 for SL/TP before market flatten."""
    runner = _runner(base_cfg, tmp_path)
    entry = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    _open_virtual(runner, entry_time=entry)
    m1 = _m1_window(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        minutes=5,
        open_=190.25,
        high=190.30,
        low=189.95,
        close=190.05,
    )
    # Outside London window (after close) — force-flat path with M1 must book SL, not tick price.
    now = pd.Timestamp("2024-02-06 14:00", tz="UTC")
    runner._force_flat_if_needed(now, runner._open_positions(), 50_000.0, m1=m1)
    assert runner.state.open_ticket == 0
    assert runner.state.realized_r == pytest.approx(-1.0)
    assert "force_close" not in runner.log.trades_csv.read_text(encoding="utf-8")


def test_paper_restart_with_open_virtual_resolves_sl(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    entry = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    _open_virtual(runner, entry_time=entry)
    runner.state.last_entry_bar_close = str(entry.value)
    runner._save_state()

    runner2 = _runner(base_cfg, tmp_path)
    runner2._load_state()
    assert runner2.state.open_ticket == -1
    assert runner2.state.open_tp == pytest.approx(190.625)
    assert runner2._virtual_position() is not None

    m1 = _m1_window(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        minutes=5,
        open_=190.25,
        high=190.30,
        low=189.95,
        close=190.05,
    )
    runner2._resolve_virtual_on_m5(pd.Timestamp("2024-02-06 07:10", tz="UTC"), m1, 50_000.0)
    assert runner2.state.open_ticket == 0
    assert runner2.state.realized_r == pytest.approx(-1.0)


def test_dry_run_limits_allow_five_trades_and_use_one_pct_risk(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    assert runner._limit_max_trades() == 5
    assert runner._limit_risk_pct() == pytest.approx(1.0)
    assert runner._limit_max_daily_loss_r() == pytest.approx(5.0)  # 5% / 1%
    runner.state = DemoDayState(day="2024-02-06", trades=4, ended_reason="")
    assert runner._day_blocked() is None
    runner.state.trades = 5
    assert "max 5" in (runner._day_blocked() or "")


def test_dry_run_open_counts_trade_and_blocks_second_entry(base_cfg, tmp_path, _isolate_telegram) -> None:
    runner = _runner(base_cfg, tmp_path)
    signal_time = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    signal = _signal(signal_time)
    runner._positions = lambda: []  # type: ignore[method-assign]
    runner._day_blocked = lambda: None  # type: ignore[method-assign]
    runner._evaluate_signal = lambda m1, now_: (signal, "signal")  # type: ignore[method-assign]
    runner._in_entry_window = lambda now_: True  # type: ignore[method-assign]
    runner._maybe_enter(signal_time, pd.DataFrame(), 50_000.0, SymbolSpec(0.01, 0.01, 100.0, 6.5))

    assert runner.state.trades == 1
    assert runner.state.open_ticket < 0
    assert signal_key(signal) in runner.state.traded_signal_keys
    assert any("ВХОД" in m for m in runner._tg.messages)

    # Second call while virtual is open must not open another paper trade.
    other = _signal(signal_time + pd.Timedelta(minutes=5))
    runner._evaluate_signal = lambda m1, now_: (other, "signal")  # type: ignore[method-assign]
    runner._maybe_enter(signal_time + pd.Timedelta(minutes=5), pd.DataFrame(), 50_000.0, SymbolSpec(0.01, 0.01, 100.0, 6.5))
    assert runner.state.trades == 1
    assert "position already open" in runner.log.trades_csv.read_text(encoding="utf-8")


def test_paper_short_same_candle_sl_wins_with_spread_shift(base_cfg, tmp_path) -> None:
    """Short: same M5 touches SL and TP via ask=bid+spread; SL wins."""
    payload = base_cfg.model_dump(mode="python")
    payload.setdefault("demo_run", {})
    payload["demo_run"]["dry_run_spread_pips"] = 2.0  # 0.02 price
    payload["demo_run"]["dry_run_slippage_pips"] = 0.0
    cfg = Config.model_validate(payload)
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _ = make_broker(cfg)
    broker.connect()
    runner = DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")

    entry = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    # Bid fill 190.25; SL 190.50; TP 190.00; RR 1.0
    _open_virtual(
        runner,
        entry_time=entry,
        direction="short",
        entry=190.25,
        sl=190.50,
        tp=190.00,
        rr=1.0,
    )
    # High 190.49 + 0.02 spread = 190.51 ≥ SL; low 189.98 + 0.02 = 190.00 ≤ TP → both; SL first.
    m1 = _m1_window(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        minutes=5,
        open_=190.25,
        high=190.49,
        low=189.98,
        close=190.20,
    )
    runner._resolve_virtual_on_m5(pd.Timestamp("2024-02-06 07:10", tz="UTC"), m1, 50_000.0)
    assert runner.state.open_ticket == 0
    assert runner.state.realized_r == pytest.approx(-1.0)
    assert runner.state.lifetime_wins == 0


def test_paper_short_tp_exact_r_after_spread_not_double_counted(base_cfg, tmp_path) -> None:
    payload = base_cfg.model_dump(mode="python")
    payload.setdefault("demo_run", {})
    payload["demo_run"]["dry_run_spread_pips"] = 2.0
    payload["demo_run"]["dry_run_slippage_pips"] = 0.0
    cfg = Config.model_validate(payload)
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _ = make_broker(cfg)
    broker.connect()
    runner = DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")

    entry = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    _open_virtual(
        runner,
        entry_time=entry,
        direction="short",
        entry=190.25,
        sl=190.50,
        tp=190.00,
        rr=1.0,
    )
    # Ask low reaches TP only (low + 0.02 ≤ 190.00); high+spread stays below SL.
    m1 = _m1_window(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        minutes=5,
        open_=190.20,
        high=190.30,
        low=189.98,
        close=190.05,
    )
    runner._resolve_virtual_on_m5(pd.Timestamp("2024-02-06 07:10", tz="UTC"), m1, 50_000.0)
    assert runner.state.open_ticket == 0
    # Exact +RR — spread used for trigger only, not subtracted again from R.
    assert runner.state.realized_r == pytest.approx(1.0)


def test_paper_day_roll_keeps_open_virtual_on_new_israel_day(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    entry = pd.Timestamp("2024-02-06 10:00", tz="UTC")
    _open_virtual(runner, entry_time=entry)
    runner.state.trades = 2
    runner.state.realized_r = -1.0
    runner.state.ended_reason = "2 consecutive losses"
    runner.state.traded_signal_keys = ["old-signal"]
    runner.state.booked_close_tickets = [99]
    # 22:00 UTC = midnight Israel (winter UTC+2).
    midnight = pd.Timestamp("2024-02-06 22:00", tz="UTC")
    runner._roll_day(midnight, 50_000.0)

    assert runner.state.day == "2024-02-07"
    assert runner.state.trades == 0
    assert runner.state.realized_r == 0.0
    assert runner.state.ended_reason == ""
    assert runner.state.traded_signal_keys == []
    assert runner.state.booked_close_tickets == [99]
    # Virtual position survives the day boundary for later M5 / session booking.
    assert runner.state.open_ticket == -1
    assert runner.state.open_entry == pytest.approx(190.25)
    assert runner.state.open_sl == pytest.approx(190.0)
    assert runner.state.open_tp == pytest.approx(190.625)
    assert runner.state.open_direction == "long"
    assert runner.state.open_risk_usd == pytest.approx(250.0)


def test_paper_long_sl_r_is_minus_one_minus_slippage_over_sl_only(base_cfg, tmp_path) -> None:
    payload = base_cfg.model_dump(mode="python")
    payload.setdefault("demo_run", {})
    payload["demo_run"]["dry_run_spread_pips"] = 1.5  # must not affect R
    payload["demo_run"]["dry_run_slippage_pips"] = 0.5
    cfg = Config.model_validate(payload)
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _ = make_broker(cfg)
    broker.connect()
    runner = DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")

    entry = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    # entry 190.25 → SL 190.00 = 25 pips
    _open_virtual(runner, entry_time=entry, entry=190.25, sl=190.0, tp=190.625, rr=1.5)
    m1 = _m1_window(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        minutes=5,
        open_=190.25,
        high=190.30,
        low=189.95,
        close=190.10,
    )
    runner._resolve_virtual_on_m5(pd.Timestamp("2024-02-06 07:10", tz="UTC"), m1, 50_000.0)
    expected = -1.0 - (0.5 / 25.0)
    assert runner.state.realized_r == pytest.approx(expected)
    assert runner.state.realized_r == pytest.approx(
        virtual_r_multiple("sl", rr=1.5, sl_pips=25.0, slippage_pips=0.5, spread_pips=1.5)
    )
