"""DEMO-only ``demo-run``: hard account guard, lock, sizing, kill-switch, QA fixes."""

from __future__ import annotations

import inspect
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from gbpjpy_bot.broker.base import AccountInfo, ClosedTrade, NotDemoAccountError, OrderResult, Position
from gbpjpy_bot.broker.mt5_broker import MT5Broker
from gbpjpy_bot.config import Config
from gbpjpy_bot.live.demo_run import (
    MAX_ORDER_RETRIES,
    DemoDayState,
    DemoRunLockError,
    DemoRunner,
    ProcessLock,
    compute_demo_lot,
    ensure_demo_account,
    sl_pips_from_fill,
)
from gbpjpy_bot.live.demo_report import format_demo_report, load_demo_closes
from gbpjpy_bot.risk.manager import SymbolSpec
from gbpjpy_bot.strategy.range_breakout import RangeBreakoutSignal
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
    broker, fake = make_broker(base_cfg, FakeMT5(trade_mode=FakeMT5.ACCOUNT_TRADE_MODE_REAL))
    with pytest.raises(NotDemoAccountError):
        broker.connect()
    assert not broker.is_connected()
    assert "order_send" not in fake.calls


def test_process_lock_refuses_second_live_instance(tmp_path) -> None:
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


def test_stale_lock_taken_over_when_pid_dead(tmp_path) -> None:
    path = tmp_path / "stale.lock"
    path.write_text("99999999\n1999-01-01T00:00:00Z\n", encoding="utf-8")
    lock = ProcessLock(path)
    lock.acquire()
    assert lock._held
    assert path.is_file()
    body = path.read_text(encoding="utf-8").splitlines()
    assert body[0] != "99999999"
    lock.release()
    assert not path.exists()


def test_compute_demo_lot_rounds_down_and_clamps() -> None:
    spec = SymbolSpec(volume_min=0.01, volume_step=0.01, volume_max=100.0, pip_value_per_lot=6.5)
    ok, lot, risk, _ = compute_demo_lot(50_000.0, 25.0, spec, 0.5)
    assert ok
    assert lot == pytest.approx(1.53)
    assert risk == pytest.approx(1.53 * 25.0 * 6.5)
    ok2, lot2, _, reason = compute_demo_lot(100.0, 80.0, spec, 0.5)
    assert not ok2 and lot2 == 0.0
    assert "volume_min" in reason


def test_sl_pips_from_fill_uses_price_distance() -> None:
    assert sl_pips_from_fill("long", 190.25, 190.00, 0.01) == pytest.approx(25.0)
    assert sl_pips_from_fill("short", 190.00, 190.30, 0.01) == pytest.approx(30.0)


def test_kill_switch_halts_after_max_consecutive_losses_and_daily_r(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    # Live DEMO caps stay on demo_run.max_*; dry-run uses dry_run_* (demo_lab posture).
    assert runner.demo.max_trades_per_day == 6
    assert runner.demo.max_consecutive_losses == 4
    assert runner.demo.max_daily_loss_r == 5.0
    assert runner.dry_run is True
    assert runner._limit_max_trades() == 5
    assert runner._limit_risk_pct() == pytest.approx(1.0)
    assert runner._limit_max_daily_loss_r() == pytest.approx(5.0)
    runner.state = DemoDayState(day="2024-02-06", consecutive_losses=4, realized_r=-1.0, ended_reason="")
    assert runner._day_blocked() is not None
    runner.state = DemoDayState(day="2024-02-06", consecutive_losses=3, realized_r=-1.0, ended_reason="")
    assert runner._day_blocked() is None
    runner.state = DemoDayState(day="2024-02-06", consecutive_losses=0, realized_r=-5.0, ended_reason="")
    assert "daily loss" in (runner._day_blocked() or "")
    runner.state = DemoDayState(day="2024-02-06", consecutive_losses=0, realized_r=-4.9, ended_reason="")
    assert runner._day_blocked() is None
    runner.state = DemoDayState(day="2024-02-06", trades=5, ended_reason="")
    assert "trades today" in (runner._day_blocked() or "")
    runner.state = DemoDayState(day="2024-02-06", trades=4, ended_reason="")
    assert runner._day_blocked() is None


def test_live_demo_limits_unchanged_when_not_dry_run(base_cfg, tmp_path) -> None:
    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _ = make_broker(cfg)
    broker.connect()
    runner = DemoRunner(cfg, broker, dry_run=False, preset_name="trend_m15_ema50")
    assert runner._limit_max_trades() == 6
    assert runner._limit_risk_pct() == pytest.approx(0.5)
    assert runner._limit_max_daily_loss_r() == pytest.approx(5.0)
    runner.state = DemoDayState(day="2024-02-06", trades=5, ended_reason="")
    assert runner._day_blocked() is None
    runner.state = DemoDayState(day="2024-02-06", trades=6, ended_reason="")
    assert "trades today" in (runner._day_blocked() or "")


def test_demo_report_prints_holdout_reference(base_cfg, tmp_path) -> None:
    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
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


def test_config_loads_demo_run_section(base_cfg) -> None:
    assert base_cfg.demo_run.preset == "trend_m15_ema50"
    assert base_cfg.demo_run.magic_number == 20260606
    assert base_cfg.demo_run.comment == "bot_trend_m15_ema50"
    assert base_cfg.demo_run.max_daily_loss_r == 5.0
    assert base_cfg.demo_run.max_trades_per_day == 6
    assert base_cfg.demo_run.max_consecutive_losses == 4
    assert base_cfg.demo_run.disconnect_alert_minutes == 2.0
    assert base_cfg.demo_run.news_label_minutes == 60
    assert base_cfg.demo_run.dry_run_max_trades_per_day == 5
    assert base_cfg.demo_run.dry_run_risk_per_trade_pct == pytest.approx(1.0)
    assert base_cfg.demo_run.dry_run_daily_stop_pct == pytest.approx(5.0)


def _runner(base_cfg, tmp_path) -> DemoRunner:
    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _fake = make_broker(cfg)
    broker.connect()
    return DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")


def test_open_and_close_position_require_demo_before_order_send(base_cfg) -> None:
    broker, fake = make_broker(base_cfg)
    broker.connect()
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
    broker, fake = make_broker(base_cfg)
    broker.connect()

    def _info(symbol: str):
        return SimpleNamespace(
            volume_min=0.01, volume_step=0.01, volume_max=100.0, trade_tick_size=0.001, trade_tick_value=0.65
        )

    fake.symbol_info = _info  # type: ignore[method-assign]
    spec = broker.symbol_spec("GBPJPY")
    assert spec.pip_value_per_lot == pytest.approx(6.5)
    ok, lot, risk, _ = compute_demo_lot(50_000.0, 30.0, spec, 0.5)
    assert ok
    assert lot == pytest.approx(1.28)
    assert risk == pytest.approx(lot * 30.0 * 6.5)


def test_evaluate_signal_calls_scan_day_session(base_cfg, tmp_path, monkeypatch) -> None:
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
    source = inspect.getsource(DemoRunner)
    assert "modify_sl" not in source


def test_lock_released_in_finally_after_exception(base_cfg, tmp_path) -> None:
    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    lock_path = cfg.resolve_path(cfg.demo_run.lock_file)
    broker, _fake = make_broker(cfg)
    runner = DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")

    def boom() -> None:
        raise RuntimeError("simulated crash after connect")

    runner._connect = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated crash"):
        runner.run()
    assert not lock_path.exists()


def test_israel_day_roll_resets_kill_switch_but_keeps_booked_tickets(base_cfg, tmp_path) -> None:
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
    runner._roll_day(pd.Timestamp("2024-02-06 22:30", tz="UTC"), 50_000.0)
    assert runner.state.day == "2024-02-07"
    assert runner.state.trades == 0
    assert runner.state.consecutive_losses == 0
    assert runner.state.realized_r == 0.0
    assert runner.state.ended_reason == ""
    assert runner.state.traded_signal_keys == []
    assert runner.state.booked_close_tickets == [99]


def test_day_roll_must_not_rebook_old_closes_into_new_day_r(base_cfg, tmp_path) -> None:
    """Previous-day closes must not inflate today's realized_r; booked tickets persist."""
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
    now = pd.Timestamp("2024-02-06 22:30", tz="UTC")
    runner._roll_day(now, 50_000.0)
    assert runner.state.day == "2024-02-07"
    runner._sync_closes(now, 50_000.0)
    assert runner.state.realized_r == 0.0
    assert 555 in runner.state.booked_close_tickets


def test_force_close_at_london_close_logs_r_and_registers(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    runner.dry_run = False
    runner.state = DemoDayState(
        day="2024-02-06",
        open_ticket=42,
        open_risk_usd=250.0,
        open_entry=190.0,
        open_sl=189.7,
        open_direction="long",
        open_lot=0.1,
    )
    pos = Position(
        42, "long", 0.1, 190.0, 189.7, 190.45, pd.Timestamp("2024-02-06 10:00", tz="UTC"), 20260606, "bot"
    )

    def _close(position, comment="close"):
        return OrderResult(True, "closed", ticket=position.ticket, price=190.1, retcode=10009)

    runner.broker.close_position = _close  # type: ignore[method-assign]
    runner._pnl_usd = lambda direction, entry, exit_price, lot, spec: 65.0  # type: ignore[method-assign]
    now = pd.Timestamp("2024-02-06 14:00", tz="UTC")  # 16:00 Israel winter
    runner._force_flat_if_needed(now, [pos], 50_000.0)
    text = runner.log.trades_csv.read_text(encoding="utf-8")
    assert "force_close" in text
    assert "0.2600" in text  # 65 USD / 250 risk
    assert "close" in text
    assert 42 in runner.state.booked_close_tickets
    assert runner.state.open_ticket == 0
    closes = load_demo_closes(runner.log.trades_csv)
    assert len(closes) >= 1
    assert float(closes["r_multiple"].dropna().iloc[-1]) == pytest.approx(0.26)


def test_force_close_rechecks_demo_guard(base_cfg, tmp_path, monkeypatch) -> None:
    import gbpjpy_bot.live.demo_run as mod

    runner = _runner(base_cfg, tmp_path)
    runner.dry_run = False
    pos = Position(7, "long", 0.01, 190.0, 189.7, 190.5, pd.Timestamp("2024-02-06 10:00", tz="UTC"), 20260606, "x")
    checked: list[bool] = []

    def wrap(broker):
        checked.append(True)
        raise NotDemoAccountError("not DEMO")

    monkeypatch.setattr(mod, "ensure_demo_account", wrap)
    with pytest.raises(NotDemoAccountError):
        runner._force_flat_if_needed(pd.Timestamp("2024-02-06 14:00", tz="UTC"), [pos], 50_000.0)
    assert checked


def test_rejected_order_retries_within_same_m15(base_cfg, tmp_path, monkeypatch) -> None:
    """Bounded retries on reject; each attempt logged; success on later attempt books the trade."""
    runner = _runner(base_cfg, tmp_path)
    runner.dry_run = False
    monkeypatch.setattr("gbpjpy_bot.live.demo_run.ORDER_RETRY_SLEEP_S", 0)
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
    attempts = {"n": 0}

    def _open(symbol, direction, volume, sl, tp, magic, comment):
        attempts["n"] += 1
        if attempts["n"] <= MAX_ORDER_RETRIES:
            return OrderResult(False, "requote", retcode=10004)
        return OrderResult(True, "done", ticket=777, price=190.26, retcode=10009)

    runner.broker.open_position = _open  # type: ignore[method-assign]
    runner.broker.positions = lambda symbol, magic: [  # type: ignore[method-assign]
        Position(777, "long", 0.1, 190.26, 190.0, 190.625, pd.Timestamp("2024-02-06 07:05", tz="UTC"), magic, "bot")
    ]
    runner.broker.symbol_spec = lambda symbol: SymbolSpec(0.01, 0.01, 100.0, 6.5)  # type: ignore[method-assign]
    runner._maybe_enter(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        pd.DataFrame(),
        50_000.0,
        SymbolSpec(0.01, 0.01, 100.0, 6.5),
    )
    assert attempts["n"] == 1 + MAX_ORDER_RETRIES
    text = runner.log.trades_csv.read_text(encoding="utf-8")
    assert text.count("order_attempt") >= 1 + MAX_ORDER_RETRIES
    assert "order_failed" in text
    assert "fill" in text
    assert runner.state.open_ticket == 777
    assert any("london|long" in k for k in runner.state.traded_signal_keys)


def test_lot_sized_from_expected_fill_to_sl(base_cfg, tmp_path, monkeypatch) -> None:
    runner = _runner(base_cfg, tmp_path)
    runner.dry_run = False
    monkeypatch.setattr("gbpjpy_bot.live.demo_run.ORDER_RETRY_SLEEP_S", 0)
    signal = RangeBreakoutSignal(
        day=date(2024, 2, 6),
        session="london",
        direction="long",
        range_high=190.2,
        range_low=190.0,
        range_pips=20.0,
        signal_time=pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        entry=190.10,  # planned entry differs from live ask
        sl=190.0,
        tp=190.5,
        sl_pips=10.0,
        tp_pips=15.0,
        rr=1.5,
        m1_index=0,
        close_at=pd.Timestamp("2024-02-06 14:00", tz="UTC"),
    )
    # Live ask 190.30 → 30 pip SL to 190.00 (not the planned 10 pips)
    runner.broker.mt5.tick_time = runner.broker.mt5.tick_time
    original_tick = runner.broker.mt5.symbol_info_tick

    def _tick(symbol: str):
        t = original_tick(symbol)
        return SimpleNamespace(bid=190.285, ask=190.30, time=t.time)

    runner.broker.mt5.symbol_info_tick = _tick  # type: ignore[method-assign]
    seen: dict[str, float] = {}

    def _open(symbol, direction, volume, sl, tp, magic, comment):
        seen["volume"] = volume
        return OrderResult(True, "done", ticket=1, price=190.30, retcode=10009)

    runner._positions = lambda: []  # type: ignore[method-assign]
    runner._day_blocked = lambda: None  # type: ignore[method-assign]
    runner._evaluate_signal = lambda m1, now: (signal, "signal")  # type: ignore[method-assign]
    runner.broker.open_position = _open  # type: ignore[method-assign]
    runner.broker.positions = lambda symbol, magic: [  # type: ignore[method-assign]
        Position(1, "long", seen.get("volume", 0.01), 190.30, 190.0, 190.5, pd.Timestamp.now(tz="UTC"), magic, "x")
    ]
    runner.broker.symbol_spec = lambda symbol: SymbolSpec(0.01, 0.01, 100.0, 6.5)  # type: ignore[method-assign]
    runner._maybe_enter(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        pd.DataFrame(),
        50_000.0,
        SymbolSpec(0.01, 0.01, 100.0, 6.5),
    )
    # 250 / (30 * 6.5) = 1.282… → 1.28
    assert seen["volume"] == pytest.approx(1.28)
    assert "fill" in runner.log.trades_csv.read_text(encoding="utf-8")
    assert runner.state.open_entry == pytest.approx(190.30)


def test_spread_spike_skips_without_sending_order(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    runner.dry_run = False
    runner.demo = runner.demo.model_copy(update={"max_spread_pips": 1.0})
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
    before = len(runner.broker.mt5.order_requests)
    runner._maybe_enter(
        pd.Timestamp("2024-02-06 07:05", tz="UTC"),
        pd.DataFrame(),
        50_000.0,
        SymbolSpec(0.01, 0.01, 100.0, 6.5),
    )
    assert len(runner.broker.mt5.order_requests) == before
    assert "spread" in runner.log.trades_csv.read_text(encoding="utf-8")
