"""demo-run entry gate: M5 (entry timeframe) + staleness, matching the backtest."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from gbpjpy_bot.broker.base import OrderResult, Position
from gbpjpy_bot.config import Config
from gbpjpy_bot.live.demo_run import DemoDayState, DemoRunner, signal_key
from gbpjpy_bot.risk.manager import SymbolSpec
from gbpjpy_bot.strategy.range_breakout import RangeBreakoutSignal
from tests.test_mt5_broker import make_broker


def _runner(base_cfg, tmp_path, *, dry_run: bool = True) -> DemoRunner:
    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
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


def test_fresh_m5_signal_is_entered(base_cfg, tmp_path, monkeypatch) -> None:
    """Signal whose signal_time is the latest closed M5 bar is acted on (dry-run books the key)."""
    runner = _runner(base_cfg, tmp_path, dry_run=True)
    signal_time = pd.Timestamp("2024-02-06 07:05", tz="UTC")  # M5 close
    now = signal_time  # evaluate on that close
    signal = _signal(signal_time)
    assert runner._rb.entry_timeframe == "M5"
    assert not runner._signal_is_stale(signal, now)

    runner._positions = lambda: []  # type: ignore[method-assign]
    runner._day_blocked = lambda: None  # type: ignore[method-assign]
    runner._evaluate_signal = lambda m1, now_: (signal, "signal")  # type: ignore[method-assign]
    runner._in_entry_window = lambda now_: True  # type: ignore[method-assign]
    runner._maybe_enter(now, pd.DataFrame(), 50_000.0, SymbolSpec(0.01, 0.01, 100.0, 6.5))
    assert signal_key(signal) in runner.state.traded_signal_keys
    assert runner.state.open_ticket < 0
    assert runner.state.open_entry > 0
    assert runner.state.open_tp == pytest.approx(signal.tp)
    assert runner.state.trades == 1
    text = runner.log.trades_csv.read_text(encoding="utf-8")
    assert "order_dry_run" in text or "signal" in text
    assert "m5_check" in text
    assert "stale signal" not in text


def test_signal_ten_minutes_later_is_rejected_as_stale(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path, dry_run=True)
    signal_time = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    now = signal_time + pd.Timedelta(minutes=10)
    signal = _signal(signal_time)
    assert runner._signal_is_stale(signal, now)

    runner._positions = lambda: []  # type: ignore[method-assign]
    runner._day_blocked = lambda: None  # type: ignore[method-assign]
    runner._evaluate_signal = lambda m1, now_: (signal, "signal")  # type: ignore[method-assign]
    runner._in_entry_window = lambda now_: True  # type: ignore[method-assign]
    runner._maybe_enter(now, pd.DataFrame(), 50_000.0, SymbolSpec(0.01, 0.01, 100.0, 6.5))
    # Registry marks the signal so stale is logged once, not every M5 poll.
    assert signal_key(signal) in runner.state.traded_signal_keys
    text = runner.log.trades_csv.read_text(encoding="utf-8")
    assert text.count("stale signal") == 1
    assert "age=600s" in text
    assert runner.state.trades == 0

    runner._maybe_enter(now + pd.Timedelta(minutes=5), pd.DataFrame(), 50_000.0, SymbolSpec(0.01, 0.01, 100.0, 6.5))
    assert runner.log.trades_csv.read_text(encoding="utf-8").count("stale signal") == 1


def test_no_double_entry_on_restart_same_signal(base_cfg, tmp_path, monkeypatch) -> None:
    runner = _runner(base_cfg, tmp_path, dry_run=True)
    signal_time = pd.Timestamp("2024-02-06 07:05", tz="UTC")
    signal = _signal(signal_time)
    key = signal_key(signal)
    runner.state = DemoDayState(
        day="2024-02-06",
        traded_signal_keys=[key],
        trades=1,
        last_entry_bar_close=str(signal_time.value),
    )
    runner._save_state()

    # Simulate restart: new runner loads state.
    runner2 = _runner(base_cfg, tmp_path, dry_run=True)
    runner2._load_state()
    assert key in runner2.state.traded_signal_keys
    assert runner2.state.last_entry_bar_close == str(signal_time.value)

    runner2._positions = lambda: []  # type: ignore[method-assign]
    runner2._day_blocked = lambda: None  # type: ignore[method-assign]
    runner2._evaluate_signal = lambda m1, now_: (signal, "signal")  # type: ignore[method-assign]
    runner2._in_entry_window = lambda now_: True  # type: ignore[method-assign]
    before = runner2.state.trades
    before_rows = runner2.log.trades_csv.read_text(encoding="utf-8")
    runner2._maybe_enter(signal_time, pd.DataFrame(), 50_000.0, SymbolSpec(0.01, 0.01, 100.0, 6.5))
    assert runner2.state.trades == before
    # Already-processed signals are silent (no lock/stale spam).
    assert runner2.log.trades_csv.read_text(encoding="utf-8") == before_rows


def test_dry_run_m5_check_logs_no_signal(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path, dry_run=True)
    runner._positions = lambda: []  # type: ignore[method-assign]
    runner._day_blocked = lambda: None  # type: ignore[method-assign]
    runner._evaluate_signal = lambda m1, now_: (None, "no London range-breakout signal on closed candles")  # type: ignore[method-assign]
    runner._in_entry_window = lambda now_: True  # type: ignore[method-assign]
    runner._maybe_enter(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        pd.DataFrame(),
        50_000.0,
        SymbolSpec(0.01, 0.01, 100.0, 6.5),
    )
    assert "checked, no signal" in runner.log.trades_csv.read_text(encoding="utf-8")


def test_run_loop_gates_on_entry_timeframe_not_m15(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path, dry_run=True)
    assert runner._rb.entry_timeframe == "M5"
    # State field used by the gate is the entry-bar close key.
    assert hasattr(runner.state, "last_entry_bar_close")
    assert not hasattr(DemoDayState(), "last_m15_close") or "last_m15_close" not in DemoDayState.__dataclass_fields__
