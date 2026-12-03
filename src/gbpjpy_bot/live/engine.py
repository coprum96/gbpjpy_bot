"""The live engine: one loop that works on any :class:`~gbpjpy_bot.broker.base.BrokerBase`.

Per step (``engine.poll_interval_seconds`` in live mode, every simulated tick in paper mode):

1. heartbeat log line every ``engine.heartbeat_minutes``;
2. if disconnected: retry with exponential backoff, **no new entries** meanwhile;
3. otherwise: sync positions with the broker, manage breakeven, on every new closed M1 candle evaluate
   the 10-point checklist (while an engulfing trigger is valid), arm a stop-style entry, and fire it when
   the bid breaks the trigger level.

Safety properties (all tested):

* **DEMO only**: the engine refuses a broker whose account is not DEMO (the MT5 broker additionally
  refuses to send any order on such an account).
* **Crash/restart recovery**: open positions are read from the broker by magic number and resumed
  (breakeven state, journal data); daily risk counters come from ``risk_state.json``; positions that
  closed while the bot was down are booked; an order whose result was unknown (crash or connection loss
  right after sending) is recognised from a write-ahead record - a duplicate is never opened.
* **Connection loss**: clear log line, backoff, no entries until reconnected and re-synced.
* **Kill switch**: while the ``engine.stop_file`` exists, no new entries (open positions keep being managed).
* **One position at a time**, enforced against the broker's own position list before every order.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from gbpjpy_bot.broker.base import (
    BrokerBase,
    BrokerConnectionError,
    ClosedTrade,
    NotDemoAccountError,
    Position,
    Tick,
)
from gbpjpy_bot.config import Config
from gbpjpy_bot.journal.writer import Journal
from gbpjpy_bot.models import Direction, Trade
from gbpjpy_bot.risk.manager import RiskManager, SymbolSpec
from gbpjpy_bot.strategy.checklist import ChecklistReport, evaluate_checklist
from gbpjpy_bot.strategy.context import build_context
from gbpjpy_bot.strategy.m1_trigger import engulfing_flags
from gbpjpy_bot.strategy.news import load_news
from gbpjpy_bot.strategy.session import window_label
from gbpjpy_bot.timeutils import get_zoneinfo, timeframe_delta, timeframe_minutes

logger = logging.getLogger("gbpjpy_bot.engine")

_MINUTE = timeframe_delta("M1")
_EPS = 1e-9


@dataclass
class ManagedTrade:
    """An open position the engine manages; persisted in the state file (survives restarts)."""

    ticket: int
    direction: str
    entry: float
    initial_sl: float
    tp: float
    lot: float
    risk_usd: float
    planned_rr: float
    tp_pips: float
    opened_at: str
    signal_time: str
    window: str
    sweep_bonus: bool
    zone: str
    number: int
    be_done: bool = False


@dataclass
class ArmedOrder:
    """A 10/10 setup waiting for the bid to break the trigger level."""

    engulf_time: pd.Timestamp
    direction: Direction
    level: float
    sl: float
    tp: float
    sl_pips: float
    tp_pips: float
    planned_rr: float
    expires_at: pd.Timestamp
    signal_time: pd.Timestamp
    window: str
    sweep_bonus: bool
    zone: str
    report: ChecklistReport


class Engine:
    """Live engine; see the module docstring.

    Args:
        cfg: configuration.
        broker: a connected-on-start broker (paper or MT5).
        journal: signal/trade/event journal.
        state_path: ``risk_state.json`` location (daily counters + managed positions + pending-order record).
        stop_path: kill-switch file (default ``engine.stop_file`` under the project root).
        news_path: news CSV (default from the config).
        clock: ``() -> UTC timestamp``; default ``broker.now``.
    """

    def __init__(
        self,
        cfg: Config,
        broker: BrokerBase,
        journal: Journal,
        *,
        state_path: Optional[Path] = None,
        stop_path: Optional[Path] = None,
        news_path: Optional[Path] = None,
        clock: Optional[Callable[[], pd.Timestamp]] = None,
    ) -> None:
        self.cfg = cfg
        self.broker = broker
        self.journal = journal
        self.state_path = state_path or cfg.resolve_path(cfg.risk.state_file)
        self.stop_path = stop_path or cfg.resolve_path(cfg.engine.stop_file)
        self.news_path = news_path or cfg.resolve_path(cfg.news_blackout.file)
        self.clock = clock or broker.now
        self.risk = RiskManager(cfg.risk)
        self.managed: dict[int, ManagedTrade] = {}
        self.trades: list[Trade] = []
        """Trades closed (and booked) during this run."""
        self.armed: Optional[ArmedOrder] = None
        self.pending: Optional[dict[str, Any]] = None
        self.connected = False
        self.stop_active = False
        self._trade_counter = 0
        self._used: set[pd.Timestamp] = set()
        self._candles: Optional[pd.DataFrame] = None
        self._last_closed: Optional[pd.Timestamp] = None
        self._balance = 0.0
        self._last_heartbeat: Optional[pd.Timestamp] = None
        self._lost_since: Optional[pd.Timestamp] = None
        self._next_retry: Optional[pd.Timestamp] = None
        self._delay = cfg.engine.reconnect.initial_delay_seconds
        self._attempts = 0
        self._warned_warmup = False
        self._be_failures: dict[int, str] = {}
        self._state_loaded = False
        self.symbol = cfg.instrument.symbol
        self.magic = cfg.broker.order.magic_number
        self._pip = cfg.instrument.pip_size
        self._point = cfg.instrument.point_size
        self._history_minutes = max(b * timeframe_minutes(tf) for tf, b in cfg.timeframes.history_bars.items())
        self._israel = get_zoneinfo(cfg.session.timezone)

    # ================================================================= lifecycle
    def start(self) -> None:
        """Connect, verify DEMO, restore the daily counters and resume open positions.

        A connection failure does not abort: the engine starts disconnected and retries with backoff.

        Raises:
            NotDemoAccountError: the account is not a demo account (fatal).
        """
        now = self.clock()
        self._event("start", f"engine starting (symbol {self.symbol}, magic {self.magic})", now=now)
        try:
            self.broker.connect()
            self._on_connected(first=True, now=now)
        except BrokerConnectionError as exc:
            self._connection_lost(now, exc, initial=True)

    def stop(self) -> None:
        """Disconnect.  Open positions stay open at the broker with their SL/TP."""
        self._event("stop", f"engine stopped; {len(self.managed)} position(s) remain open at the broker with SL/TP")
        self._save_state()
        self.broker.disconnect()

    def run(
        self,
        should_stop: Callable[[], bool] = lambda: False,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Blocking loop for live use (Ctrl+C stops it cleanly)."""
        self.start()
        try:
            while not should_stop():
                self.step()
                sleep(self.cfg.engine.poll_interval_seconds)
        except KeyboardInterrupt:
            logger.info("interrupted by the user")
        finally:
            self.stop()

    # ===================================================================== step
    def step(self) -> None:
        """One engine iteration (never raises on connection problems)."""
        now = self.clock()
        self._heartbeat(now)
        if not self.connected:
            self._try_reconnect(now)
            return
        try:
            self._cycle(now)
        except BrokerConnectionError as exc:
            self._connection_lost(now, exc)

    def _cycle(self, now: pd.Timestamp) -> None:
        tick = self.broker.tick(self.symbol)
        self._update_kill_switch(now)
        self._sync_positions(now)
        self._manage_breakeven(tick, now)
        if self._refresh_candles():
            self._balance = self.broker.account_info().balance
            self._on_new_candle(now, tick)
        self._check_armed(now, tick)

    # ============================================================= connection
    def _on_connected(self, *, first: bool, now: pd.Timestamp) -> None:
        info = self.broker.account_info()
        if not info.is_demo:  # second layer; the MT5 broker has its own hard guard as well
            raise NotDemoAccountError(f"account type {info.trade_mode} is not DEMO - the engine refuses to run")
        self._balance = info.balance
        if first and not self._state_loaded:
            extra = self.risk.load(self.state_path)
            self.managed = {int(k): ManagedTrade(**v) for k, v in extra.get("managed", {}).items()}
            self.pending = extra.get("pending")
            self._trade_counter = int(extra.get("trade_counter", 0))
            self._state_loaded = True
            if extra or self.state_path.exists():
                self._event(
                    "state_restored",
                    f"risk state restored: day {self.risk.state.day}, {self.risk.state.trades} trade(s), "
                    f"{self.risk.state.consecutive_stops} stop(s) in a row, pnl {self.risk.state.realized_pnl:+.2f}; "
                    f"{len(self.managed)} managed position(s) on file",
                    now=now,
                )
        self._candles = None
        self._last_closed = None
        self.connected = True
        self._sync_positions(now, startup=True)
        self._event("ready", f"connected (account type {info.trade_mode}, balance {info.balance:.2f} {info.currency})", now=now)

    def _connection_lost(self, now: pd.Timestamp, exc: Exception, *, initial: bool = False) -> None:
        was_connected = self.connected
        self.connected = False
        if was_connected or initial:
            self._lost_since = now
            self._delay = self.cfg.engine.reconnect.initial_delay_seconds
            self._attempts = 0
        if self.armed is not None:
            logger.warning("armed order %s cancelled because the connection was lost", self.armed.direction)
            self.armed = None
        self._next_retry = now + pd.Timedelta(seconds=self._delay)
        self._event(
            "connection_lost",
            f"CONNECTION LOST ({exc}) - no new entries until the connection is restored; retrying in {self._delay:g}s",
            level="ERROR",
            now=now,
        )
        try:
            self.broker.disconnect()
        except Exception:  # noqa: BLE001 - disconnect never blocks the retry loop
            logger.debug("disconnect raised", exc_info=True)

    def _try_reconnect(self, now: pd.Timestamp) -> None:
        if self._next_retry is not None and now < self._next_retry:
            return
        self._attempts += 1
        try:
            self.broker.connect()
            self._on_connected(first=not self._state_loaded, now=now)
        except BrokerConnectionError as exc:
            cfg = self.cfg.engine.reconnect
            self._delay = min(self._delay * cfg.backoff_factor, cfg.max_delay_seconds)
            self._next_retry = now + pd.Timedelta(seconds=self._delay)
            self._event(
                "reconnect_failed",
                f"reconnect attempt {self._attempts} failed ({exc}); still no new entries; next try in {self._delay:g}s",
                level="WARNING",
                now=now,
            )
            return
        gap = (now - self._lost_since).total_seconds() if self._lost_since is not None else 0.0
        self._event("connection_restored", f"CONNECTION RESTORED after {gap:.0f}s ({self._attempts} attempt(s)); positions re-synced", now=now)
        self._lost_since = None
        self._attempts = 0
        self._delay = self.cfg.engine.reconnect.initial_delay_seconds

    # ============================================================== heartbeat
    def _heartbeat(self, now: pd.Timestamp) -> None:
        interval = pd.Timedelta(minutes=self.cfg.engine.heartbeat_minutes)
        if self._last_heartbeat is not None and now - self._last_heartbeat < interval:
            return
        self._last_heartbeat = now
        today = self.risk.state.trades if self.risk.state.day == self._day_key(now) else 0
        logger.info(
            "HEARTBEAT time=%s UTC / %s %s | connection=%s | balance=%.2f | open_positions=%d | trades_today=%d"
            " | kill_switch=%s | armed=%s",
            f"{now:%Y-%m-%d %H:%M:%S}",
            f"{now.tz_convert(self._israel):%H:%M:%S}",
            self.cfg.session.timezone,
            "OK" if self.connected else "DISCONNECTED",
            self._balance,
            len(self.managed),
            today,
            "ON" if self.stop_active else "off",
            "yes" if self.armed is not None else "no",
        )

    # ============================================================ kill switch
    def _update_kill_switch(self, now: pd.Timestamp) -> None:
        active = self.stop_path.exists()
        if active != self.stop_active:
            self.stop_active = active
            if active:
                self._event("kill_switch_on", f"KILL SWITCH ON ({self.stop_path.name} exists): no new entries; open positions are still managed", level="WARNING", now=now)
            else:
                self._event("kill_switch_off", f"kill switch cleared ({self.stop_path.name} removed): entries allowed again", now=now)

    # ==================================================== positions / recovery
    def _sync_positions(self, now: pd.Timestamp, *, startup: bool = False) -> None:
        """Make the engine's view equal to the broker's: adopt, book closed positions, update counters."""
        positions = {p.ticket: p for p in self.broker.positions(self.symbol, self.magic)}
        changed = False

        if self.pending is not None:
            changed |= self._resolve_pending(positions, now)

        for ticket, pos in positions.items():
            if ticket not in self.managed:
                self._adopt_orphan(pos, now)
                changed = True
            elif startup:
                m = self.managed[ticket]
                self._event(
                    "recovered",
                    f"RECOVERED open {m.direction} position #{ticket} {pos.volume} lot, entry {pos.price_open:.3f}, "
                    f"SL {pos.sl:.3f}, TP {pos.tp:.3f}, breakeven {'done' if m.be_done else 'pending'} - managing it again",
                    now=now,
                )
        for ticket in [t for t in self.managed if t not in positions]:
            self._book_closed(self.managed[ticket], now)  # raises on a connection problem: nothing is lost, retried later
            del self.managed[ticket]
            changed = True

        self.risk.open_positions = len(positions)
        if changed or startup:
            self._save_state()

    def _resolve_pending(self, positions: dict[int, Position], now: pd.Timestamp) -> bool:
        """An order was sent but its result is unknown (crash / connection loss): adopt or discard - never resend."""
        assert self.pending is not None
        plan = self.pending
        self.pending = None
        for ticket, pos in positions.items():
            if ticket not in self.managed and pos.direction == plan["direction"] and abs(pos.volume - plan["lot"]) < _EPS:
                self._trade_counter += 1
                self.managed[ticket] = ManagedTrade(
                    ticket=ticket,
                    direction=plan["direction"],
                    entry=pos.price_open,
                    initial_sl=plan["sl"],
                    tp=plan["tp"],
                    lot=pos.volume,
                    risk_usd=plan["risk_usd"],
                    planned_rr=plan["planned_rr"],
                    tp_pips=plan["tp_pips"],
                    opened_at=pos.time_open.isoformat(),
                    signal_time=plan["signal_time"],
                    window=plan["window"],
                    sweep_bonus=plan["sweep_bonus"],
                    zone=plan["zone"],
                    number=self._trade_counter,
                )
                self.risk.register_entry(now, self._balance)
                self._event("entry_confirmed", f"order confirmed from the broker's position list: {plan['direction']} #{ticket} {pos.volume} lot @ {pos.price_open:.3f}", now=now)
                return True
        self._event("pending_discarded", "an order with unknown result is not in the broker's position list: treated as not executed", level="WARNING", now=now)
        return True

    def _adopt_orphan(self, pos: Position, now: pd.Timestamp) -> None:
        """A position with our magic number that the state file does not know (state lost): manage it anyway."""
        self._trade_counter += 1
        be_done = (pos.sl >= pos.price_open - _EPS) if pos.direction == "long" else (0 < pos.sl <= pos.price_open + _EPS)
        initial_sl = pos.sl
        risk = abs(pos.price_open - pos.sl) * pos.volume / self._pip * self._spec().pip_value_per_lot if pos.sl else 0.0
        self.managed[pos.ticket] = ManagedTrade(
            ticket=pos.ticket,
            direction=pos.direction,
            entry=pos.price_open,
            initial_sl=initial_sl,
            tp=pos.tp,
            lot=pos.volume,
            risk_usd=risk,
            planned_rr=0.0,
            tp_pips=abs(pos.tp - pos.price_open) / self._pip if pos.tp else 0.0,
            opened_at=pos.time_open.isoformat(),
            signal_time=pos.time_open.isoformat(),
            window=window_label(pos.time_open, self.cfg.session),
            sweep_bonus=False,
            zone="",
            number=self._trade_counter,
            be_done=be_done,
        )
        self._event("adopted", f"ADOPTED unknown open {pos.direction} position #{pos.ticket} (state file had no record): will manage SL/TP/breakeven; plan data unavailable", level="WARNING", now=now)

    def _book_closed(self, m: ManagedTrade, now: pd.Timestamp) -> None:
        """A managed position is gone: find its deal, classify, journal and update the risk counters."""
        opened = pd.Timestamp(m.opened_at)
        found: Optional[ClosedTrade] = None
        for closed in self.broker.closed_trades(self.magic, opened - _MINUTE):
            if closed.ticket == m.ticket:
                found = closed
        if found is None:
            self._event(
                "closed_unknown",
                f"position #{m.ticket} is closed but no deal was found in the history: counted conservatively as a stopped trade (pnl unknown)",
                level="WARNING",
                now=now,
            )
            self.risk.register_exit(now, self._balance, 0.0, "loss")
            return
        pip = self._pip
        pips = ((found.price_close - m.entry) if m.direction == "long" else (m.entry - found.price_close)) / pip
        if m.be_done and found.reason == "sl" and pips >= -self.cfg.engine.breakeven_tolerance_pips:
            outcome = "be"
        elif found.pnl_usd > 0:
            outcome = "win"
        else:
            outcome = "loss"
        sl_pips = abs(m.entry - m.initial_sl) / pip
        entry_time = pd.Timestamp(m.opened_at)
        trade = Trade(
            number=m.number,
            direction=m.direction,
            signal_time=pd.Timestamp(m.signal_time),
            entry_time=entry_time,
            exit_time=found.time_close,
            entry=m.entry,
            sl=m.initial_sl,
            tp=m.tp,
            exit_price=found.price_close,
            outcome=outcome,
            be_moved=m.be_done,
            lot=m.lot,
            sl_pips=sl_pips,
            tp_pips=m.tp_pips,
            planned_rr=m.planned_rr,
            pnl_pips=pips,
            pnl_usd=found.pnl_usd,
            risk_usd=m.risk_usd,
            r_multiple=found.pnl_usd / m.risk_usd if m.risk_usd > 0 else 0.0,
            window=m.window,
            hour_israel=int(entry_time.tz_convert(self._israel).hour),
            sweep_bonus=m.sweep_bonus,
            zone=m.zone,
        )
        self.journal.log_trade(trade)
        before = self._balance
        self.risk.register_exit(found.time_close, before, found.pnl_usd, outcome)  # type: ignore[arg-type]
        self.trades.append(trade)
        self._event(
            "trade_closed",
            f"trade #{m.number} {m.direction} closed by {found.reason}: {outcome.upper()} {pips:+.1f} pips, {found.pnl_usd:+.2f} USD ({trade.r_multiple:+.2f}R)",
            now=now,
        )
        if self.risk.state.ended_reason:
            self._event("day_ended", f"TRADING DAY ENDED: {self.risk.state.ended_reason} - no new entries until the next day", level="WARNING", now=now)

    # ================================================================ breakeven
    def _manage_breakeven(self, tick: Tick, now: pd.Timestamp) -> None:
        cfg = self.cfg.take_profit.breakeven
        if not cfg.enabled:
            return
        for m in list(self.managed.values()):
            if m.be_done:
                continue
            risk = abs(m.entry - m.initial_sl)
            if risk <= 0:
                continue
            long = m.direction == "long"
            trigger = m.entry + cfg.trigger_r * risk if long else m.entry - cfg.trigger_r * risk
            reached = tick.bid >= trigger - _EPS if long else tick.ask <= trigger + _EPS
            if not reached:
                continue
            offset = cfg.offset_pips * self._pip
            new_sl = self._round_price(m.entry + offset if long else m.entry - offset)
            result = self.broker.modify_sl(m.ticket, new_sl, m.tp)
            if result.ok:
                m.be_done = True
                self._be_failures.pop(m.ticket, None)
                self._save_state()
                self._event("breakeven", f"#{m.ticket} reached {cfg.trigger_r:g}R: stop moved to breakeven {new_sl:.3f}", now=now)
            elif self._be_failures.get(m.ticket) != result.message:
                self._be_failures[m.ticket] = result.message
                logger.warning("breakeven move for #%d rejected (%s); will retry on the next tick", m.ticket, result.message)

    # =================================================================== candles
    def _refresh_candles(self) -> bool:
        """Keep the M1 history current; return ``True`` if a new closed candle appeared."""
        cfg = self.cfg.engine
        full_count = self._history_minutes + cfg.incremental_fetch_bars
        if self._candles is None:
            frame = self.broker.get_m1_candles(self.symbol, full_count)
        else:
            fresh = self.broker.get_m1_candles(self.symbol, cfg.incremental_fetch_bars)
            if fresh.empty:
                return False
            if len(self._candles) and fresh.index[0] > self._candles.index[-1]:
                frame = self.broker.get_m1_candles(self.symbol, full_count)  # no overlap: refetch to avoid holes
            else:
                frame = pd.concat([self._candles, fresh])
                frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
        frame = frame.iloc[-full_count:]
        self._candles = frame
        if frame.empty:
            return False
        last = frame.index[-1]
        is_new = self._last_closed is not None and last != self._last_closed
        self._last_closed = last
        return is_new

    # ================================================================== signals
    def _entry_blockers(self) -> Optional[str]:
        if self.stop_active:
            return f"kill switch ({self.stop_path.name} exists)"
        if not self.connected:
            return "not connected"
        return None

    def _spec(self) -> SymbolSpec:
        return self.broker.symbol_spec(self.symbol)

    def _on_new_candle(self, now: pd.Timestamp, tick: Tick) -> None:
        m1 = self._candles
        assert m1 is not None
        if len(m1) < self.cfg.engine.warmup_bars_required:
            if not self._warned_warmup:
                logger.warning("warm-up: %d of %d M1 candles available; no entries yet", len(m1), self.cfg.engine.warmup_bars_required)
                self._warned_warmup = True
            return
        if self.armed is not None or self.managed:
            return  # one order / position at a time: nothing to look for (and nothing to log) meanwhile
        valid = self.cfg.m1_trigger.valid_candles
        tail = m1.iloc[-(valid + 2) :]
        flagged = False
        for side in ("long", "short"):
            flags = engulfing_flags(tail, side, self.cfg.m1_trigger, pip_size=self._pip)  # type: ignore[arg-type]
            flagged |= bool(flags[len(tail) - valid :].any())
        if not flagged:
            return
        as_of = m1.index[-1] + _MINUTE
        spread_pips = tick.spread / self._pip
        news = load_news(self.news_path, self.cfg.news_blackout)
        ctx = build_context(self.cfg, m1, as_of, spread_pips=spread_pips, news=news)
        trigger = ctx.trigger
        if trigger is None or not trigger.found or trigger.candle_time is None:
            return
        if trigger.candle_time in self._used:
            return  # this engulfing candle was already traded / expired
        report = evaluate_checklist(ctx, log=True)
        if not report.all_passed:
            self.journal.log_signal(report, action="checklist_failed", reason="; ".join(f"#{i.number} {i.result.reason}" for i in report.failed_items))
            return
        if trigger.triggered:
            self.journal.log_signal(report, action="trigger_already_broken", reason=f"entry level broken at {trigger.triggered_time:%H:%M} UTC before the checklist was complete")
            self._used.add(trigger.candle_time)
            return
        blocker = self._entry_blockers()
        if blocker:
            self.journal.log_signal(report, action="blocked", reason=blocker)
            logger.warning("signal 10/10 but entries are blocked: %s", blocker)
            return
        plan = ctx.plan
        assert plan is not None and plan.sl is not None and plan.tp is not None and plan.sl_pips is not None and trigger.expires_at is not None
        decision = self._risk_decision(now, plan.sl_pips, plan.direction, spread_pips)
        if not decision.allowed:
            self.journal.log_signal(report, action="risk_refused", reason=decision.reason)
            self._used.add(trigger.candle_time)
            return
        self.armed = ArmedOrder(
            engulf_time=trigger.candle_time,
            direction=plan.direction,
            level=plan.entry,
            sl=plan.sl,
            tp=plan.tp,
            sl_pips=plan.sl_pips,
            tp_pips=plan.tp_pips or 0.0,
            planned_rr=plan.rr or 0.0,
            expires_at=trigger.expires_at,
            signal_time=as_of,
            window=window_label(as_of, self.cfg.session),
            sweep_bonus=report.bonus_sweep,
            zone=ctx.entry_zone.zone.label if ctx.entry_zone is not None else "",
            report=report,
        )
        self.journal.log_signal(report, action="armed", reason=decision.reason, lot=decision.lot, risk_usd=decision.risk_usd)
        logger.info(
            "ARMED %s: enter when bid %s %.3f | SL %.3f | TP %.3f | R:R %.2f | valid until %s UTC",
            plan.direction, ">=" if plan.direction == "long" else "<=", plan.entry, plan.sl, plan.tp, plan.rr or 0.0,
            f"{trigger.expires_at:%H:%M}",
        )

    def _risk_decision(self, now: pd.Timestamp, sl_pips: float, direction: str, spread_pips: float):  # type: ignore[no-untyped-def]
        sizing_sl = sl_pips + (spread_pips if direction == "long" else 0.0)  # a long pays the ask but exits on the bid
        return self.risk.evaluate_entry(
            now=now, balance=self._balance, checklist_passed=True, sl_pips=sizing_sl, spec=self._spec()
        )

    # ================================================================ order flow
    def _check_armed(self, now: pd.Timestamp, tick: Tick) -> None:
        order = self.armed
        if order is None:
            return
        if now >= order.expires_at:
            self.journal.log_signal(order.report, action="order_not_filled", reason="level not broken while the trigger was valid")
            self._used.add(order.engulf_time)
            self.armed = None
            logger.info("armed %s order expired without a fill", order.direction)
            return
        broken = tick.bid >= order.level - _EPS if order.direction == "long" else tick.bid <= order.level + _EPS
        if broken:
            self._fire(order, tick, now)

    def _fire(self, order: ArmedOrder, tick: Tick, now: pd.Timestamp) -> None:
        reason = self._entry_blockers()
        if reason:
            self._drop(order, "blocked_at_fill", reason)
            return
        spread_pips = tick.spread / self._pip
        if spread_pips > self.cfg.spread.max_pips + 1e-6:
            logger.warning("level broken but spread %.1f pips > %.1f: waiting while the order is valid", spread_pips, self.cfg.spread.max_pips)
            return
        # duplicate guard against the broker's own list (not our cache)
        live_positions = self.broker.positions(self.symbol, self.magic)
        if len(live_positions) >= self.cfg.risk.max_open_positions:
            self._drop(order, "blocked_at_fill", f"{len(live_positions)} position(s) already open at the broker")
            return
        self._balance = self.broker.account_info().balance
        self.risk.open_positions = len(live_positions)
        decision = self._risk_decision(now, order.sl_pips, order.direction, spread_pips)
        if not decision.allowed:
            self._drop(order, "risk_refused", decision.reason)
            return
        sl, tp = self._round_price(order.sl), self._round_price(order.tp)
        # write-ahead record: if we crash or lose the connection right after sending, the next sync adopts the
        # position instead of opening a second one
        self.pending = {
            "direction": order.direction,
            "lot": decision.lot,
            "sl": sl,
            "tp": tp,
            "risk_usd": decision.risk_usd,
            "planned_rr": order.planned_rr,
            "tp_pips": order.tp_pips,
            "signal_time": order.signal_time.isoformat(),
            "window": order.window,
            "sweep_bonus": order.sweep_bonus,
            "zone": order.zone,
            "sent_at": now.isoformat(),
        }
        self._save_state()
        self._used.add(order.engulf_time)
        self.armed = None
        try:
            result = self.broker.open_position(
                self.symbol, order.direction, decision.lot, sl, tp, self.magic, self.cfg.broker.order.comment
            )
        except BrokerConnectionError:
            logger.error("order result unknown (connection lost while sending): will be resolved from the broker's position list on reconnect")
            raise
        if not result.ok:
            self.pending = None
            self._save_state()
            self.journal.log_signal(order.report, action="order_rejected", reason=f"{result.message} (retcode {result.retcode})", lot=decision.lot, risk_usd=decision.risk_usd)
            self._event("order_rejected", f"ORDER REJECTED by the broker: {result.message} (retcode {result.retcode}); not retried", level="ERROR", now=now)
            return
        self._sync_positions(now)  # adopts the new position via the pending record
        self.journal.log_signal(order.report, action="entered", reason=decision.reason, lot=decision.lot, risk_usd=decision.risk_usd)
        self._event(
            "entry",
            f"ENTERED {order.direction} {decision.lot} lot @ {result.price:.3f} SL {sl:.3f} TP {tp:.3f} (risk {decision.risk_usd:.2f} USD, {decision.risk_pct:.2f}%)",
            now=now,
        )

    def _drop(self, order: ArmedOrder, action: str, reason: str) -> None:
        self.journal.log_signal(order.report, action=action, reason=reason)
        self._used.add(order.engulf_time)
        self.armed = None
        logger.warning("armed %s order dropped: %s", order.direction, reason)

    # =================================================================== helpers
    def _round_price(self, price: float) -> float:
        return round(price, max(0, -int(round(math.log10(self._point)))))

    def _day_key(self, now: pd.Timestamp) -> str:
        return now.tz_convert(get_zoneinfo(self.cfg.risk.day_boundary_timezone)).date().isoformat()

    def _save_state(self) -> None:
        extra = {
            "managed": {str(t): asdict(m) for t, m in self.managed.items()},
            "pending": self.pending,
            "trade_counter": self._trade_counter,
        }
        self.risk.save(self.state_path, extra=extra)

    def _event(self, kind: str, message: str, *, level: str = "INFO", now: Optional[pd.Timestamp] = None) -> None:
        logger.log(getattr(logging, level), message)
        try:
            self.journal.log_event(kind, message, level=level, when=now)
        except Exception:  # noqa: BLE001 - a journal problem must not stop trading management
            logger.exception("could not write event to the journal")


__all__ = ["ArmedOrder", "Engine", "ManagedTrade"]
