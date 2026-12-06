"""DEMO-only ``demo-run``: hard account guard, lock file, lot sizing, kill-switch."""

from __future__ import annotations

import pytest

from gbpjpy_bot.broker.base import AccountInfo, NotDemoAccountError
from gbpjpy_bot.broker.mt5_broker import MT5Broker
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
