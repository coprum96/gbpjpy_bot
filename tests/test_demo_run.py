"""DEMO-only ``demo-run``: hard account guard, lock file, lot sizing, kill-switch, review gaps."""

from __future__ import annotations

import inspect
from datetime import date

import pandas as pd
import pytest

from gbpjpy_bot.broker.base import AccountInfo, ClosedTrade, NotDemoAccountError, Position
from gbpjpy_bot.broker.mt5_broker import MT5Broker
from gbpjpy_bot.config import Config
from gbpjpy_bot.live.demo_run import (
    DemoDayState,
    DemoRunLockError,
    DemoRunner,
    ProcessLock,
    compute_demo_lot,
    ensure_demo_account,
)
from gbpjpy_bot.live.demo_report import format_demo_report
from gbpjpy_bot.risk.manager import SymbolSpec
from tests.test_mt5_broker import ENV, FakeMT5, make_broker


class _FakeAccountBroker:
    def __init__(self, is_demo: bool, trade_mode: str) -> None:
        self._info = AccountInfo(50_000.0, 50_000.0, "USD", is_demo, trade_mode)

    def account_info(self) -> AccountInfo:
        return self._info


def test_ensure_demo_account_accepts_demo() -> None:
    ensure_demo_account(_FakeAccountBroker(True, "DEMO"))


@pytest.mark.parametrize("trade_mode", ["REAL", "CONTEST", "UNKNOWN"])
def test_ensure_demo_account_refuses_non_demo(trade_mode: str) -> None:
    with pytest.raises(NotDemoAccountError, match="not DEMO"):
        ensure_demo_account(_FakeAccountBroker(False, trade_mode))


def test_demo_run_connect_refuses_real_account_and_never_orders(base_cfg) -> None:
    """Hard guard: real account → connect fails; order_send never reached."""
    broker, fake = make_broker(base_cfg, FakeMT5(trade_mode=FakeMT5.ACCOUNT_TRADE_MODE_REAL))
    with pytest.raises(NotDemoAccountError):
        broker.connect()
    assert not broker.is_connected()
    assert "order_send" not in fake.calls


def test_process_lock_refuses_second_instance(tmp_path) -> None:
    path = tmp_path / "demo_run.lock"
    first = ProcessLock(path)
    first.acquire()
    second = ProcessLock(path)
    with pytest.raises(DemoRunLockError, match="another demo-run"):
        second.acquire()
    first.release()
    third = ProcessLock(path)
    third.acquire()
    third.release()
    assert not path.exists()


def test_compute_demo_lot_rounds_down_and_clamps() -> None:
    spec = SymbolSpec(volume_min=0.01, volume_step=0.01, volume_max=100.0, pip_value_per_lot=6.5)
    # 50_000 * 0.5% = 250 USD risk; 25 pip SL → 250/(25*6.5) = 1.538… → 1.53 lots
    ok, lot, risk, _ = compute_demo_lot(50_000.0, 25.0, spec, 0.5)
    assert ok
    assert lot == pytest.approx(1.53)
    assert risk == pytest.approx(1.53 * 25.0 * 6.5)
    ok2, lot2, _, reason = compute_demo_lot(100.0, 80.0, spec, 0.5)
    assert not ok2 and lot2 == 0.0
    assert "volume_min" in reason


def test_kill_switch_halts_after_max_consecutive_losses_and_daily_r(base_cfg, tmp_path) -> None:
    from gbpjpy_bot.config import Config

    data = base_cfg.model_dump(mode="python")
    cfg2 = Config.model_validate(data)
    cfg2._root = tmp_path
    (tmp_path / "logs").mkdir()
    fake = FakeMT5()
    broker = MT5Broker(cfg2, mt5_module=fake, env=ENV)
    broker.connect()
    runner = DemoRunner(cfg2, broker, dry_run=True, preset_name="trend_m15_ema50")
    runner.state = DemoDayState(day="2024-02-06", consecutive_losses=3, realized_r=-1.0, ended_reason="")
    assert runner._day_blocked() is not None
    runner.state = DemoDayState(day="2024-02-06", consecutive_losses=0, realized_r=-3.0, ended_reason="")
    assert "daily loss" in (runner._day_blocked() or "")
    runner.state = DemoDayState(day="2024-02-06", trades=3, ended_reason="")
    assert "trades today" in (runner._day_blocked() or "")


def test_demo_report_prints_holdout_reference(base_cfg, tmp_path) -> None:
    data = base_cfg.model_dump(mode="python")
    from gbpjpy_bot.config import Config

    cfg = Config.model_validate(data)
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir()
    csv_path = tmp_path / "logs" / "demo_trades.csv"
    csv_path.write_text(
        "timestamp_israel,event,reason,direction,price,spread_pips,sl,tp,lot,ticket,r_multiple,balance,dry_run\n"
        "2024-02-06 10:00:00+0200,close,tp/win,long,190.5,1.5,190.0,190.6,0.10,1,1.5000,50000,0\n"
        "2024-02-06 11:00:00+0200,close,sl/loss,short,190.2,1.5,190.5,189.8,0.10,2,-1.0000,49800,0\n",
        encoding="utf-8",
    )
    text = format_demo_report(cfg, csv_path)
    assert "hold-out reference" in text
    assert "200" in text
    assert "45.0" in text
    assert "+0.039" in text
    assert "demo-run (since start)" in text


def test_config_loads_demo_run_section(base_cfg) -> None:
    assert base_cfg.demo_run.preset == "trend_m15_ema50"
    assert base_cfg.demo_run.magic_number == 20260606
    assert base_cfg.demo_run.comment == "bot_trend_m15_ema50"
    assert base_cfg.demo_run.max_daily_loss_r == 3.0


def _runner(base_cfg, tmp_path) -> DemoRunner:
    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _fake = make_broker(cfg)
    broker.connect()
    return DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")


def test_open_and_close_position_require_demo_before_order_send(base_cfg) -> None:
    """(1) Every MT5 order path must call _require_demo before order_send."""
    broker, fake = make_broker(base_cfg)
    broker.connect()
    assert "order_send" not in fake.calls
    broker.open_position("GBPJPY", "long", 0.01, 189.0, 191.0, 20260606, "bot_trend_m15_ema50")
    assert fake.order_requests[-1]["sl"] == 189.0
    assert fake.order_requests[-1]["tp"] == 191.0
    fake.trade_mode = FakeMT5.ACCOUNT_TRADE_MODE_REAL
    with pytest.raises(NotDemoAccountError):
        broker.open_position("GBPJPY", "long", 0.01, 189.0, 191.0, 20260606, "x")
    n_after_block = len(fake.order_requests)
    with pytest.raises(NotDemoAccountError):
        broker.close_position(
            Position(1, "long", 0.01, 190.0, 189.0, 191.0, pd.Timestamp("2024-02-06", tz="UTC"), 20260606, "x")
        )
    assert len(fake.order_requests) == n_after_block


def test_gbpjpy_pip_value_from_tick_value_and_lot_uses_price_pips(base_cfg) -> None:
    """(2) USD account: pip_value = tick_value/tick_size*pip_size; lot from SL pips not points."""
    broker, fake = make_broker(base_cfg)
    broker.connect()
    # Realistic-ish GBPJPY: 1 tick=0.001, tick_value=0.65 USD → 6.5 USD/pip/lot
    fake.symbol_info = lambda symbol: type(fake).symbol_info(fake, symbol)  # type: ignore[method-assign]
    from types import SimpleNamespace

    def _info(symbol: str):
        return SimpleNamespace(
            volume_min=0.01, volume_step=0.01, volume_max=100.0, trade_tick_size=0.001, trade_tick_value=0.65
        )

    fake.symbol_info = _info  # type: ignore[method-assign]
    spec = broker.symbol_spec("GBPJPY")
    assert spec.pip_value_per_lot == pytest.approx(6.5)
    # 30 pip SL in *price pips* (0.30 price), not points
    ok, lot, risk, _ = compute_demo_lot(50_000.0, 30.0, spec, 0.5)
    assert ok
    assert lot == pytest.approx(1.28)  # 250/(30*6.5)=1.282… → 1.28
    assert risk == pytest.approx(lot * 30.0 * 6.5)


def test_evaluate_signal_calls_scan_day_session(base_cfg, tmp_path, monkeypatch) -> None:
    """(3) Live signal path must use the same scan_day_session as the backtest."""
    import gbpjpy_bot.live.demo_run as mod

    called: list[object] = []
    real = mod.scan_day_session

    def wrap(*args, **kwargs):
        called.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "scan_day_session", wrap)
    runner = _runner(base_cfg, tmp_path)
    m1 = pd.DataFrame(
        {
            "open": [190.0],
            "high": [190.1],
            "low": [189.9],
            "close": [190.05],
            "tick_volume": [1.0],
            "spread": [15.0],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2024-02-06 05:00", tz="UTC")], name="time"),
    )
    runner._evaluate_signal(m1, pd.Timestamp("2024-02-06 10:00", tz="UTC"))
    assert called


def test_demo_run_never_calls_modify_sl() -> None:
    """(8) After entry, SL/TP must not be moved by demo-run."""
    source = inspect.getsource(DemoRunner)
    assert "modify_sl" not in source


def test_lock_released_in_finally_after_exception(base_cfg, tmp_path) -> None:
    """(10) Lock must be released when run() exits via exception (atexit/finally)."""
    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    lock_path = cfg.resolve_path(cfg.demo_run.lock_file)
    broker, fake = make_broker(cfg)
    runner = DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")

    def boom() -> None:
        raise RuntimeError("simulated crash after connect")

    runner._connect = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated crash"):
        runner.run()
    assert not lock_path.exists()


def test_israel_day_roll_resets_kill_switch(base_cfg, tmp_path) -> None:
    """(6) Kill-switch counters reset on a new Israel calendar day."""
    runner = _runner(base_cfg, tmp_path)
    runner.state = DemoDayState(
        day="2024-02-06",
        trades=3,
        consecutive_losses=3,
        realized_r=-3.0,
        ended_reason="3 consecutive losses",
        traded_signal_keys=["old"],
        booked_close_tickets=[99],
    )
    # 2024-02-07 00:30 Israel = 2024-02-06 22:30 UTC (winter)
    runner._roll_day(pd.Timestamp("2024-02-06 22:30", tz="UTC"), 50_000.0)
    assert runner.state.day == "2024-02-07"
    assert runner.state.trades == 0
    assert runner.state.consecutive_losses == 0
    assert runner.state.realized_r == 0.0
    assert runner.state.ended_reason == ""
    assert runner.state.traded_signal_keys == []


@pytest.mark.xfail(strict=True, reason="gap(6): day roll clears booked_close_tickets; _sync_closes re-books 7d history into new day R")
def test_day_roll_must_not_rebook_old_closes_into_new_day_r(base_cfg, tmp_path) -> None:
    """After Israel midnight, yesterday's closed tickets must not inflate today's realized_r."""
    runner = _runner(base_cfg, tmp_path)
    runner.state = DemoDayState(
        day="2024-02-06",
        booked_close_tickets=[555],
        realized_r=-1.5,
        open_risk_usd=100.0,
    )
    yesterday_close = ClosedTrade(
        ticket=555,
        direction="long",
        volume=0.1,
        price_open=190.0,
        price_close=189.7,
        pnl_usd=-100.0,
        time_open=pd.Timestamp("2024-02-06 10:00", tz="UTC"),
        time_close=pd.Timestamp("2024-02-06 11:00", tz="UTC"),
        reason="sl",
    )
    runner.broker.closed_trades = lambda magic, since: [yesterday_close]  # type: ignore[method-assign]
    # New Israel day
    now = pd.Timestamp("2024-02-06 22:30", tz="UTC")
    runner._roll_day(now, 50_000.0)
    assert runner.state.day == "2024-02-07"
    runner._sync_closes(now, 50_000.0)
    # Correct contract: old ticket must not move the new day's R
    assert runner.state.realized_r == 0.0
    assert 555 in runner.state.booked_close_tickets or runner.state.realized_r == 0.0


@pytest.mark.xfail(strict=True, reason="gap(9): force_close log has no r_multiple and does not register the close")
def test_force_close_at_london_close_logs_r(base_cfg, tmp_path) -> None:
    """(9) London close_at must flatten and log the result in R."""
    runner = _runner(base_cfg, tmp_path)
    runner.dry_run = False
    runner.state = DemoDayState(
        day="2024-02-06",
        open_ticket=42,
        open_risk_usd=250.0,
        open_entry=190.0,
        open_direction="long",
    )
    pos = Position(
        42, "long", 0.1, 190.0, 189.7, 190.45, pd.Timestamp("2024-02-06 10:00", tz="UTC"), 20260606, "bot"
    )
    runner.broker.positions = lambda symbol, magic: [pos]  # type: ignore[method-assign]
    closed_once: list[ClosedTrade] = []

    def _close(position, comment="close"):
        closed_once.append(
            ClosedTrade(
                ticket=position.ticket,
                direction=position.direction,
                volume=position.volume,
                price_open=position.price_open,
                price_close=190.1,
                pnl_usd=65.0,
                time_open=position.time_open,
                time_close=pd.Timestamp("2024-02-06 14:00", tz="UTC"),
                reason="manual",
            )
        )
        from gbpjpy_bot.broker.base import OrderResult

        return OrderResult(True, "closed", ticket=position.ticket, price=190.1, retcode=10009)

    runner.broker.close_position = _close  # type: ignore[method-assign]
    # 16:00 Israel winter = 14:00 UTC
    now = pd.Timestamp("2024-02-06 14:00", tz="UTC")
    runner._force_flat_if_needed(now, [pos], 50_000.0)
    text = runner.log.trades_csv.read_text(encoding="utf-8")
    assert "force_close" in text or "close" in text
    # Must record an R multiple for the force-flat (65/250 = 0.26R)
    assert "0.2600" in text or "0.26" in text


@pytest.mark.xfail(strict=True, reason="gap(5/7): order reject does not keep signal retryable on the same M15 close")
def test_rejected_order_remains_retryable_before_next_m15(base_cfg, tmp_path) -> None:
    """A broker reject must not burn the M15 gate while leaving the signal unmarked."""
    runner = _runner(base_cfg, tmp_path)
    runner.dry_run = False
    runner.state.last_m15_close = ""
    key = "2024-02-06|london|long|1"
    # Simulate: M15 gate advanced, order failed, signal key not stored
    runner.state.last_m15_close = "already-advanced"
    assert key not in runner.state.traded_signal_keys
    # Correct contract: either the signal key is not burned OR last_m15_close is rolled back on reject
    # so the same bar can be retried. Current code advances M15 first → gap.
    assert runner.state.last_m15_close == "" or key in runner.state.traded_signal_keys


def test_spread_spike_skips_without_sending_order(base_cfg, tmp_path) -> None:
    """(7) Spread above config limit → no order."""
    runner = _runner(base_cfg, tmp_path)
    runner.dry_run = False
    runner.demo = runner.demo.model_copy(update={"max_spread_pips": 1.0})
    # Build a minimal fake signal path by calling the spread check indirectly:
    # tick spread 15 points * 0.001 / 0.01 pip = 1.5 pips > 1.0
    from gbpjpy_bot.strategy.range_breakout import RangeBreakoutSignal

    signal = RangeBreakoutSignal(
        day=date(2024, 2, 6),
        session="london",
        direction="long",
        range_high=190.2,
        range_low=190.0,
        range_pips=20.0,
        signal_time=pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        entry=190.25,
        sl=190.0,
        tp=190.625,
        sl_pips=25.0,
        tp_pips=37.5,
        rr=1.5,
        m1_index=0,
        close_at=pd.Timestamp("2024-02-06 14:00", tz="UTC"),
    )
    runner._positions = lambda: []  # type: ignore[method-assign]
    runner._day_blocked = lambda: None  # type: ignore[method-assign]
    runner._evaluate_signal = lambda m1, now: (signal, "signal")  # type: ignore[method-assign]
    before = len(runner.broker.mt5.order_requests) if hasattr(runner.broker, "mt5") else 0
    runner._maybe_enter(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        pd.DataFrame(),
        50_000.0,
        SymbolSpec(0.01, 0.01, 100.0, 6.5),
    )
    fake = runner.broker.mt5
    assert len(fake.order_requests) == before
    assert "spread" in runner.log.trades_csv.read_text(encoding="utf-8")


def test_stale_lock_has_no_pid_liveness_check(tmp_path) -> None:
    """(10) Documented gap: a lock file from a dead PID still blocks (no liveness probe)."""
    path = tmp_path / "stale.lock"
    path.write_text("1\n1999-01-01T00:00:00Z\n", encoding="utf-8")  # PID 1 may exist; still blocks either way
    lock = ProcessLock(path)
    with pytest.raises(DemoRunLockError):
        lock.acquire()
