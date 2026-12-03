"""Live engine on the PaperBroker: entries, breakeven, booking, recovery, connection loss, kill switch, heartbeat."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

import pandas as pd
import pytest

from gbpjpy_bot.broker.base import AccountInfo, BrokerConnectionError, NotDemoAccountError
from gbpjpy_bot.broker.csv_broker import PaperBroker
from gbpjpy_bot.journal.writer import Journal
from gbpjpy_bot.live.engine import Engine
from gbpjpy_bot.risk.manager import DayState, RiskManager
from gbpjpy_bot.sample_data import build_pending_long_scenario

from conftest import override

ENGINE_LOGGER = "gbpjpy_bot.engine"


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


@dataclass
class Rig:
    cfg: object
    broker: PaperBroker
    journal: Journal
    directory: Path
    steps: Iterator[pd.Timestamp]

    @property
    def state_path(self) -> Path:
        return self.directory / "risk_state.json"

    @property
    def stop_path(self) -> Path:
        return self.directory / "STOP"

    def engine(self) -> Engine:
        return Engine(self.cfg, self.broker, self.journal, state_path=self.state_path, stop_path=self.stop_path)

    def play(
        self,
        engine: Engine,
        *,
        until: Optional[Callable[[pd.Timestamp], bool]] = None,
        before: Optional[Callable[[pd.Timestamp], None]] = None,
    ) -> None:
        """Step the engine through the replay until ``until(moment)`` or the end of the data."""
        for moment in self.steps:
            if before is not None:
                before(moment)
            engine.step()
            if until is not None and until(moment):
                return

    def signals(self) -> list[dict]:
        return self.journal.sqlite.fetch_all("signals")  # type: ignore[union-attr]

    def trades(self) -> list[dict]:
        return self.journal.sqlite.fetch_all("trades")  # type: ignore[union-attr]

    def events(self) -> list[str]:
        return [row["kind"] for row in self.journal.sqlite.fetch_all("events")]  # type: ignore[union-attr]


def make_rig(
    cfg, tmp_path: Path, *, outcome: str = "win", start: str = "2024-01-16 09:00", broker_cls=PaperBroker, frame=None
) -> Rig:
    if frame is None:
        frame = build_pending_long_scenario(outcome=outcome)
    broker = broker_cls(cfg, frame, start=ts(start))
    journal = Journal.from_config(cfg, directory=tmp_path, source="test")
    return Rig(cfg, broker, journal, tmp_path, broker.steps())


def started(rig: Rig) -> Engine:
    engine = rig.engine()
    engine.start()
    return engine


def has_position(rig: Rig) -> Callable[[pd.Timestamp], bool]:
    return lambda _m: bool(rig.broker.positions("GBPJPY", rig.cfg.broker.order.magic_number))  # type: ignore[attr-defined]


# ==================================================================== normal operation
def test_setup_is_entered_managed_and_booked(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path)
    engine = started(rig)
    rig.play(engine)
    engine.stop()

    assert rig.broker.orders_sent == 1
    assert len(engine.trades) == 1
    trade = engine.trades[0]
    assert trade.direction == "long" and trade.outcome == "win" and trade.be_moved
    assert trade.pnl_usd > 0 and trade.r_multiple > 1.0
    assert engine.managed == {}

    assert [s["action"] for s in rig.signals()].count("armed") == 1
    rows = rig.trades()
    assert len(rows) == 1 and rows[0]["outcome"] == "win"
    assert (tmp_path / "trades.csv").exists() and (tmp_path / "signals.csv").exists()  # CSV + SQLite both written
    assert {"start", "ready", "stop"} <= set(rig.events())

    saved = json.loads(rig.state_path.read_text())
    assert saved["state"]["trades"] == 1 and saved["state"]["realized_pnl"] > 0
    assert "stop moved to breakeven" in caplog.text


def test_stop_loss_updates_the_loss_counters(base_cfg, tmp_path) -> None:
    rig = make_rig(base_cfg, tmp_path, outcome="loss")
    engine = started(rig)
    rig.play(engine)
    assert len(engine.trades) == 1 and engine.trades[0].outcome == "loss"
    assert engine.risk.state.consecutive_stops == 1
    assert engine.risk.state.realized_pnl < 0


def test_breakeven_exit_is_classified_as_be(base_cfg, tmp_path) -> None:
    # The paper fill is a little worse than the trigger level, so 1R is not quite reached: use 0.8R here.
    # The price then drifts back to the moved stop in small steps (no gap through it).
    cfg = override(base_cfg, take_profit__breakeven__trigger_r=0.8)
    frame = build_pending_long_scenario(outcome="be")
    drift = [(189.905, 189.9055, 189.8545, 189.855), (189.855, 189.8555, 189.8045, 189.805), (189.805, 189.8055, 189.7945, 189.795),
             (189.795, 189.7955, 189.7875, 189.788), (189.788, 189.7885, 189.7775, 189.778), (189.778, 189.7785, 189.7675, 189.768), (189.768, 189.7685, 189.7575, 189.758)]
    tail = frame.index >= ts("2024-01-16 09:28")
    assert tail.sum() == len(drift)
    frame.loc[tail, ["open", "high", "low", "close"]] = drift
    rig = make_rig(cfg, tmp_path, frame=frame)
    engine = started(rig)
    rig.play(engine)
    assert len(engine.trades) == 1
    assert engine.trades[0].outcome == "be" and engine.trades[0].be_moved


def test_engine_refuses_a_non_demo_account(base_cfg, tmp_path) -> None:
    class RealAccountBroker(PaperBroker):
        def account_info(self) -> AccountInfo:
            return AccountInfo(1000.0, 1000.0, "USD", False, "REAL")

    rig = make_rig(base_cfg, tmp_path, broker_cls=RealAccountBroker)
    engine = rig.engine()
    with pytest.raises(NotDemoAccountError):
        engine.start()
    assert rig.broker.orders_sent == 0


# ============================================================================ kill switch
def test_stop_file_blocks_new_entries(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path)
    rig.stop_path.write_text("")
    engine = started(rig)
    rig.play(engine)
    assert rig.broker.orders_sent == 0 and engine.trades == []
    assert "blocked" in [s["action"] for s in rig.signals()]
    assert "kill_switch_on" in rig.events()
    assert "KILL SWITCH ON" in caplog.text and "kill_switch=ON" in caplog.text


def test_stop_file_does_not_abandon_an_open_position(base_cfg, tmp_path) -> None:
    rig = make_rig(base_cfg, tmp_path)
    engine = started(rig)
    rig.play(engine, until=has_position(rig))
    rig.stop_path.write_text("")
    rig.play(engine)
    assert len(engine.trades) == 1 and engine.trades[0].be_moved  # still managed: breakeven, exit, booking
    assert rig.broker.orders_sent == 1


def test_removing_the_stop_file_allows_entries_again(base_cfg, tmp_path) -> None:
    rig = make_rig(base_cfg, tmp_path)
    rig.stop_path.write_text("")
    engine = started(rig)
    rig.play(engine, until=lambda m: m >= ts("2024-01-16 09:18"))
    rig.stop_path.unlink()
    rig.play(engine)
    assert "kill_switch_off" in rig.events()
    assert rig.broker.orders_sent == 1 and len(engine.trades) == 1


# ============================================================================== heartbeat
def test_heartbeat_every_five_minutes(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path, start="2024-01-16 08:00")
    engine = started(rig)
    rig.play(engine, until=lambda m: m >= ts("2024-01-16 08:10:30"))
    beats = [r.getMessage() for r in caplog.records if "HEARTBEAT" in r.getMessage()]
    assert len(beats) == 3  # 08:00, 08:05, 08:10
    first = beats[0]
    assert "2024-01-16 08:00:00 UTC" in first and "Asia/Jerusalem" in first
    assert "connection=OK" in first and "balance=1000.00" in first
    assert "open_positions=0" in first and "trades_today=0" in first


def test_heartbeat_reports_open_position_and_trades_today(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path)
    engine = started(rig)
    rig.play(engine, until=lambda m: m >= ts("2024-01-16 09:25:30"))
    last = [r.getMessage() for r in caplog.records if "HEARTBEAT" in r.getMessage()][-1]
    assert "open_positions=1" in last and "trades_today=1" in last


# =============================================================================== restart
def test_restart_resumes_the_open_position_without_a_duplicate(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path)
    first = started(rig)
    rig.play(first, until=has_position(rig))
    assert len(first.managed) == 1
    ticket = next(iter(first.managed))

    second = started(rig)  # "crash": a brand-new engine on the same broker + state file
    assert list(second.managed) == [ticket]
    assert second.risk.state.trades == 1  # daily counters restored from risk_state.json
    assert second.risk.open_positions == 1
    assert "RECOVERED open long position" in caplog.text

    rig.play(second)
    assert rig.broker.orders_sent == 1  # never a second order
    assert first.trades == [] and len(second.trades) == 1
    assert second.trades[0].be_moved  # breakeven management resumed after the restart
    assert len(rig.trades()) == 1


def test_restart_with_lost_state_adopts_the_position(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path)
    first = started(rig)
    rig.play(first, until=has_position(rig))
    rig.state_path.unlink()

    second = started(rig)
    rig.play(second)
    assert "ADOPTED unknown open long position" in caplog.text
    assert rig.broker.orders_sent == 1
    assert len(second.trades) == 1 and second.trades[0].be_moved


def test_position_closed_while_the_bot_was_down_is_booked_on_restart(base_cfg, tmp_path) -> None:
    rig = make_rig(base_cfg, tmp_path)
    first = started(rig)
    rig.play(first, until=has_position(rig))
    for _ in rig.steps:  # the market keeps moving, nobody is watching
        if not rig.broker.positions("GBPJPY", base_cfg.broker.order.magic_number):
            break
    second = started(rig)
    assert len(second.trades) == 1 and second.trades[0].outcome in {"win", "be"}
    assert second.managed == {}
    assert second.risk.state.trades == 1
    assert rig.trades()[0]["outcome"] == second.trades[0].outcome
    rig.play(second)
    assert rig.broker.orders_sent == 1


class Crash(BaseException):
    """Stands for a process crash (not caught by the engine's error handling)."""


def test_crash_right_after_sending_an_order_is_recognised_from_the_write_ahead_record(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path)
    first = started(rig)
    original = rig.broker.open_position

    def send_then_crash(*args, **kwargs):  # the order reaches the broker, the bot dies before noting the result
        original(*args, **kwargs)
        raise Crash

    rig.broker.open_position = send_then_crash  # type: ignore[method-assign]
    with pytest.raises(Crash):
        rig.play(first)
    assert json.loads(rig.state_path.read_text())["extra"]["pending"] is not None
    assert rig.broker.orders_sent == 1

    rig.broker.open_position = original  # type: ignore[method-assign]
    second = started(rig)
    assert len(second.managed) == 1 and "order confirmed from the broker's position list" in caplog.text
    assert second.risk.state.trades == 1
    rig.play(second)
    assert rig.broker.orders_sent == 1 and len(second.trades) == 1


def test_crash_before_the_order_left_is_discarded_without_resending(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path)
    first = started(rig)
    original = rig.broker.open_position

    def crash(*args, **kwargs):
        raise Crash

    rig.broker.open_position = crash  # type: ignore[method-assign]
    with pytest.raises(Crash):
        rig.play(first)
    rig.broker.open_position = original  # type: ignore[method-assign]

    second = started(rig)
    assert second.managed == {} and second.risk.state.trades == 0
    assert "pending_discarded" in rig.events()
    rig.play(second)
    assert rig.broker.orders_sent == 0  # the broken trigger level is not chased after the restart


def test_order_with_lost_response_is_not_sent_twice(base_cfg, tmp_path) -> None:
    """The connection drops right after order_send: the position is found again after reconnecting."""
    rig = make_rig(base_cfg, tmp_path)
    engine = started(rig)
    original = rig.broker.open_position
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        original(*args, **kwargs)
        raise BrokerConnectionError("response lost")

    rig.broker.open_position = flaky  # type: ignore[method-assign]
    rig.play(engine)
    assert calls["n"] == 1 and rig.broker.orders_sent == 1
    assert len(engine.trades) == 1
    assert "connection_lost" in rig.events() and "entry_confirmed" in rig.events()


def test_existing_position_prevents_a_second_one(base_cfg, tmp_path) -> None:
    rig = make_rig(base_cfg, tmp_path)
    engine = started(rig)
    next(rig.steps)
    magic = base_cfg.broker.order.magic_number
    assert rig.broker.open_position("GBPJPY", "long", 0.01, 180.0, 199.0, magic, "manual").ok
    rig.play(engine)
    assert rig.broker.orders_sent == 1  # only the manual one; the engine adopted it and stayed out of the market
    assert engine.risk.open_positions == 1 and len(engine.managed) == 1


def test_daily_counters_are_restored_from_the_state_file(base_cfg, tmp_path) -> None:
    rig = make_rig(base_cfg, tmp_path)
    probe = rig.engine()
    day = probe._day_key(ts("2024-01-16 09:00"))
    saved = RiskManager(base_cfg.risk)
    saved.state = DayState(day=day, start_balance=1000.0, trades=2, consecutive_stops=2, realized_pnl=-20.0, ended_reason="2 stops in a row")
    saved.save(rig.state_path)

    engine = started(rig)
    assert engine.risk.state.consecutive_stops == 2 and engine.risk.state.trades == 2
    rig.play(engine)
    assert rig.broker.orders_sent == 0
    assert "risk_refused" in [s["action"] for s in rig.signals()]


# ========================================================================= connection loss
def test_no_entries_while_disconnected(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path)
    engine = started(rig)

    def outage(moment: pd.Timestamp) -> None:
        rig.broker.available = not (ts("2024-01-16 09:14") <= moment < ts("2024-01-16 09:22"))

    rig.play(engine, before=outage)
    assert rig.broker.orders_sent == 0 and engine.trades == []
    assert "CONNECTION LOST" in caplog.text and "no new entries" in caplog.text
    assert "CONNECTION RESTORED" in caplog.text
    assert {"connection_lost", "reconnect_failed", "connection_restored"} <= set(rig.events())


def test_armed_order_is_cancelled_when_the_connection_drops(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path)
    engine = started(rig)

    def outage(moment: pd.Timestamp) -> None:  # armed at 09:20:00, the level breaks at 09:20:30
        rig.broker.available = not (ts("2024-01-16 09:20:15") <= moment < ts("2024-01-16 09:20:45"))

    rig.play(engine, before=outage)
    assert "cancelled because the connection was lost" in caplog.text
    assert rig.broker.orders_sent == 0


def test_position_that_closed_during_an_outage_is_booked_after_reconnecting(base_cfg, tmp_path) -> None:
    rig = make_rig(base_cfg, tmp_path)
    engine = started(rig)

    def outage(moment: pd.Timestamp) -> None:  # take profit is reached at 09:31:30 - the outage covers it
        rig.broker.available = not (ts("2024-01-16 09:22") <= moment < ts("2024-01-16 09:31:45"))

    rig.play(engine, before=outage)
    assert rig.broker.orders_sent == 1
    assert len(engine.trades) == 1 and engine.managed == {}
    assert len(rig.trades()) == 1  # booked exactly once
    assert engine.risk.state.trades == 1


def test_reconnect_uses_exponential_backoff_and_logs_clearly(base_cfg, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    rig = make_rig(base_cfg, tmp_path)
    clock = {"now": ts("2024-01-16 09:00")}
    engine = Engine(base_cfg, rig.broker, rig.journal, state_path=rig.state_path, stop_path=rig.stop_path, clock=lambda: clock["now"])
    rig.broker.available = False
    engine.start()
    assert not engine.connected
    for _ in range(300):
        clock["now"] += pd.Timedelta(seconds=1)
        engine.step()
    rig.broker.available = True
    while not engine.connected:
        clock["now"] += pd.Timedelta(seconds=1)
        engine.step()

    messages = [r.getMessage() for r in caplog.records]
    assert any("CONNECTION LOST" in m and "retrying in 2s" in m for m in messages)
    delays = [int(m.rsplit("next try in ", 1)[1].rstrip("s")) for m in messages if "reconnect attempt" in m]
    assert delays[:6] == [4, 8, 16, 32, 60, 60]  # initial 2 s, factor 2, capped at max_delay_seconds
    assert any("CONNECTION RESTORED" in m for m in messages)
    assert any("HEARTBEAT" in m and "connection=DISCONNECTED" in m for m in messages)
