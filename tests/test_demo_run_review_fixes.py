"""Failing-then-passing tests for the independent demo-run review findings."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.broker.base import ClosedTrade, OrderResult
from gbpjpy_bot.config import Config
from gbpjpy_bot.live.demo_report import load_demo_closes
from gbpjpy_bot.live.demo_run import (
    DemoDayState,
    DemoRunner,
    _fmt_opt,
)
from gbpjpy_bot.risk.manager import SymbolSpec
from gbpjpy_bot.strategy.range_breakout import RangeBreakoutSignal
from tests.test_mt5_broker import make_broker


def _runner(base_cfg, tmp_path) -> DemoRunner:
    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _ = make_broker(cfg)
    broker.connect()
    return DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")


def test_missing_open_risk_does_not_collapse_loss_to_one_r(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    runner.state = DemoDayState(
        day="2024-02-06",
        open_ticket=0,
        open_risk_usd=0.0,
        ticket_risk_usd={},
        ticket_meta={
            "7": {"entry": 190.0, "sl": 189.5, "lot": 0.5, "direction": "long"},
        },
    )
    # True risk = 50 pips * 6.5 * 0.5 = 162.5; pnl -325 → -2R (not -1R via abs(pnl))
    closed = ClosedTrade(
        ticket=7,
        direction="long",
        volume=0.5,
        price_open=190.0,
        price_close=189.5,
        pnl_usd=-325.0,
        time_open=pd.Timestamp("2024-02-06 10:00", tz="UTC"),
        time_close=pd.Timestamp("2024-02-06 11:00", tz="UTC"),
        reason="sl",
    )
    runner.broker.symbol_spec = lambda _s: SymbolSpec(0.01, 0.01, 100.0, 6.5)  # type: ignore[method-assign]
    risk = runner._risk_usd_for_close(closed)
    assert risk == pytest.approx(162.5)
    runner._register_close(closed, risk, pd.Timestamp("2024-02-06 11:00", tz="UTC"), 50_000.0)
    assert runner.state.realized_r == pytest.approx(-2.0)
    assert runner.state.realized_r != pytest.approx(-1.0)


def test_risk_never_falls_back_to_abs_pnl(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    runner.state = DemoDayState(day="2024-02-06")
    moment = pd.Timestamp("2024-02-06 10:00", tz="UTC")
    runner.log.write(
        moment,
        "fill",
        direction="long",
        planned_entry=190.0,
        fill_price=190.0,
        sl=189.5,
        lot=0.5,
        ticket=9,
    )
    closed = ClosedTrade(
        ticket=9,
        direction="long",
        volume=0.5,
        price_open=190.0,
        price_close=189.5,
        pnl_usd=-325.0,
        time_open=moment,
        time_close=pd.Timestamp("2024-02-06 11:00", tz="UTC"),
        reason="sl",
    )
    runner.broker.symbol_spec = lambda _s: SymbolSpec(0.01, 0.01, 100.0, 6.5)  # type: ignore[method-assign]
    risk = runner._risk_usd_for_close(closed)
    assert abs(risk - abs(closed.pnl_usd)) > 1.0  # must not be abs(pnl)=325
    assert risk == pytest.approx(162.5)


def test_fill_saves_open_risk_to_disk_before_return(base_cfg, tmp_path, monkeypatch) -> None:
    runner = _runner(base_cfg, tmp_path)
    runner.dry_run = False
    saved: list[DemoDayState] = []
    real_save = runner._save_state

    def capture_save() -> None:
        saved.append(
            DemoDayState(
                open_ticket=runner.state.open_ticket,
                open_risk_usd=runner.state.open_risk_usd,
                ticket_risk_usd=dict(runner.state.ticket_risk_usd),
            )
        )
        real_save()

    monkeypatch.setattr(runner, "_save_state", capture_save)
    monkeypatch.setattr(runner, "_spread_pips", lambda: (1.0, 190.0, 190.01))
    monkeypatch.setattr(runner, "_verify_fill", lambda result, lot, direction: (190.01, lot, False, "ok"))
    monkeypatch.setattr(
        runner.broker,
        "open_position",
        lambda *a, **k: OrderResult(True, "done", ticket=42, price=190.01, retcode=10009),
    )
    import gbpjpy_bot.live.demo_run as mod

    monkeypatch.setattr(mod, "ensure_demo_account", lambda _b: None)
    signal = RangeBreakoutSignal(
        day=pd.Timestamp("2024-02-06", tz="UTC").date(),
        session="london",
        direction="long",
        range_high=190.2,
        range_low=189.8,
        range_pips=40.0,
        signal_time=pd.Timestamp("2024-02-06 10:00", tz="UTC"),
        entry=190.0,
        sl=189.5,
        tp=190.75,
        sl_pips=50.0,
        tp_pips=75.0,
        rr=1.5,
        m1_index=0,
        close_at=pd.Timestamp("2024-02-06 14:00", tz="UTC"),
    )
    spec = SymbolSpec(0.01, 0.01, 100.0, 6.5)
    done, status = runner._attempt_order(
        pd.Timestamp("2024-02-06 10:05", tz="UTC"), signal, 50_000.0, spec, 1
    )
    assert done and status == "filled"
    assert saved, "state must be saved inside _attempt_order before return"
    assert saved[0].open_ticket == 42
    assert saved[0].open_risk_usd > 0
    assert "42" in saved[0].ticket_risk_usd
    assert runner.state_path.is_file()


def test_log_write_failure_does_not_stop_kill_switch(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    notes: list[str] = []
    runner._notify = notes.append  # type: ignore[method-assign]
    fail_once = {"n": 0}
    real_open = type(runner.log.trades_csv).open

    def open_flaky(self, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if self == runner.log.trades_csv and "a" in str(mode):
            fail_once["n"] += 1
            if fail_once["n"] <= 2:
                raise OSError("disk full")
        return real_open(self, *args, **kwargs)

    # Patch Path.open for this CSV only via write path — call write_safe directly with on_error.
    ok = runner.log.write(
        pd.Timestamp("2024-02-06 10:00", tz="UTC"),
        "skipped_signal",
        reason="probe",
        on_error=notes.append,
    )
    assert ok is True  # normal path works

    # Force persistent failure: monkeypatch open on the Path instance's class for append.
    from pathlib import Path

    original = Path.open

    def gated_open(self, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if str(self) == str(runner.log.trades_csv) and "a" in str(mode):
            raise OSError("disk full")
        return original(self, *args, **kwargs)

    Path.open = gated_open  # type: ignore[method-assign]
    try:
        failed = runner.log.write_safe(
            pd.Timestamp("2024-02-06 10:01", tz="UTC"),
            "skipped_signal",
            reason="disk",
            on_error=notes.append,
        )
        assert failed is False
        assert any("CSV write failed" in n or "ОШИБКА" in n for n in notes)
        # Kill-switch registration must still apply when logging fails.
        runner.state = DemoDayState(
            day="2024-02-06",
            consecutive_losses=3,
            realized_r=-4.0,
            open_risk_usd=250.0,
            open_ticket=1,
            ticket_risk_usd={"1": 250.0},
        )
        closed = ClosedTrade(
            ticket=1,
            direction="long",
            volume=0.1,
            price_open=190.0,
            price_close=189.7,
            pnl_usd=-250.0,
            time_open=pd.Timestamp("2024-02-06 10:00", tz="UTC"),
            time_close=pd.Timestamp("2024-02-06 11:00", tz="UTC"),
            reason="sl",
        )
        runner._register_close(closed, 250.0, pd.Timestamp("2024-02-06 11:00", tz="UTC"), 50_000.0)
        assert runner.state.ended_reason
        assert runner.state.realized_r == pytest.approx(-5.0)
    finally:
        Path.open = original  # type: ignore[method-assign]


def test_cross_day_offline_close_clears_stale_open_risk(base_cfg, tmp_path) -> None:
    runner = _runner(base_cfg, tmp_path)
    runner.state = DemoDayState(
        day="2024-02-07",
        open_ticket=555,
        open_risk_usd=250.0,
        open_entry=190.0,
        open_sl=189.7,
        open_lot=0.1,
        open_direction="long",
        ticket_risk_usd={"555": 250.0},
    )
    yesterday = ClosedTrade(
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
    runner._register_close(yesterday, 250.0, pd.Timestamp("2024-02-06 22:30", tz="UTC"), 50_000.0)
    assert runner.state.open_ticket == 0
    assert runner.state.open_risk_usd == 0.0
    assert "555" in runner.state.booked_close_tickets or 555 in runner.state.booked_close_tickets


def test_fmt_opt_writes_zero() -> None:
    assert _fmt_opt(0.0, 2) == "0.00"
    assert _fmt_opt(0.0, 5) == "0.00000"


def test_report_does_not_merge_closes_with_empty_ticket(tmp_path) -> None:
    path = tmp_path / "t.csv"
    path.write_text(
        "timestamp_israel,event,reason,direction,price,spread_pips,sl,tp,lot,ticket,r_multiple,balance,dry_run\n"
        "2024-02-06 10:00:00+0200,close,tp/win,long,190.5,,,,0.10,,0.5000,50000,0\n"
        "2024-02-06 11:00:00+0200,close,sl/loss,short,190.2,,,,0.10,,-1.0000,49800,0\n",
        encoding="utf-8",
    )
    closes = load_demo_closes(path)
    assert len(closes) == 2


def test_report_prefers_registered_close_over_force_close(tmp_path) -> None:
    path = tmp_path / "t.csv"
    path.write_text(
        "timestamp_israel,event,reason,direction,price,spread_pips,sl,tp,lot,ticket,r_multiple,balance,dry_run\n"
        "2024-02-06 10:00:00+0200,force_close,session,long,190.1,,,,0.10,42,0.2600,50000,0\n"
        "2024-02-06 10:00:01+0200,close,manual/win,long,190.1,,,,0.10,42,0.5000,50000,0\n",
        encoding="utf-8",
    )
    closes = load_demo_closes(path)
    assert len(closes) == 1
    assert float(closes.iloc[0]["r_multiple"]) == pytest.approx(0.5)


def test_max_daily_loss_is_five_r(base_cfg, tmp_path) -> None:
    assert base_cfg.demo_run.max_daily_loss_r == 5.0
    runner = _runner(base_cfg, tmp_path)
    assert runner.demo.max_daily_loss_r == 5.0
    runner.state = DemoDayState(day="2024-02-06", realized_r=-5.0)
    assert "daily loss" in (runner._day_blocked() or "")
    runner.state = DemoDayState(day="2024-02-06", realized_r=-4.9)
    assert runner._day_blocked() is None
