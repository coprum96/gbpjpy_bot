"""DEMO-only live runner for the frozen range-breakout preset ``trend_m15_ema50``.

Reuses :func:`~gbpjpy_bot.strategy.range_breakout.scan_day_session` (same path as the
first-70% lab). Does not change strategy parameters. Hard DEMO guard lives in
:class:`~gbpjpy_bot.broker.mt5_broker.MT5Broker` and is re-checked before every order.
"""

from __future__ import annotations

import atexit
import csv
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from gbpjpy_bot.backtest.range_breakout_study import apply_range_preset
from gbpjpy_bot.broker.base import (
    BrokerBase,
    BrokerConnectionError,
    BrokerError,
    ClosedTrade,
    NotDemoAccountError,
    OrderResult,
    Position,
)
from gbpjpy_bot.config import Config, DemoRunCfg
from gbpjpy_bot.data.resample import resample_ohlcv
from gbpjpy_bot.risk.manager import SymbolSpec, _round_down
from gbpjpy_bot.strategy.range_breakout import RangeBreakoutSignal, scan_day_session
from gbpjpy_bot.timeutils import get_zoneinfo, timeframe_delta

logger = logging.getLogger("gbpjpy_bot.demo_run")

_EPS = 1e-9
_PCT = 100.0
DEMO_PRESET_DEFAULT = "trend_m15_ema50"
MAX_ORDER_RETRIES = 2  # retries after the first attempt (3 attempts total)
ORDER_RETRY_SLEEP_S = 0.5

CSV_FIELDS = [
    "timestamp_israel",
    "event",
    "reason",
    "direction",
    "price",
    "spread_pips",
    "sl",
    "tp",
    "lot",
    "ticket",
    "r_multiple",
    "balance",
    "dry_run",
]


class DemoRunLockError(RuntimeError):
    """Another ``demo-run`` instance holds the lock file."""


def _pid_is_alive(pid: int) -> bool:
    """Return True if ``pid`` looks like a live process (best-effort, Unix + Windows)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but not owned by us
    except OSError:
        # Windows: os.kill(pid, 0) raises OSError if the process is gone.
        return False
    return True


class ProcessLock:
    """Exclusive lock via atomic create of ``lock_file`` (pid + start time).

    A lock whose PID is dead is treated as stale: removed and taken over.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._held = False

    def _write_payload(self, fd: int) -> None:
        payload = f"{os.getpid()}\n{datetime.utcnow().isoformat()}Z\n"
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)

    def _try_create(self) -> bool:
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        self._write_payload(fd)
        return True

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._try_create():
            self._held = True
            atexit.register(self.release)
            return
        existing = self.path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        who = existing[0] if existing else "?"
        started = existing[1] if len(existing) > 1 else "?"
        try:
            old_pid = int(who)
        except ValueError:
            old_pid = -1
        if old_pid > 0 and not _pid_is_alive(old_pid):
            logger.warning(
                "stale demo-run lock %s (dead pid %s, started %s) — taking over",
                self.path,
                who,
                started,
            )
            try:
                self.path.unlink()
            except OSError as exc:
                raise DemoRunLockError(f"could not remove stale lock {self.path}: {exc}") from exc
            if self._try_create():
                self._held = True
                atexit.register(self.release)
                return
        raise DemoRunLockError(
            f"another demo-run instance appears to be running (lock {self.path}, pid {who}, started {started}). "
            "Stop that process or delete the lock file if it is stale."
        )

    def release(self) -> None:
        if not self._held:
            return
        self._held = False
        try:
            if self.path.is_file():
                self.path.unlink()
        except OSError:
            logger.warning("could not remove lock file %s", self.path)


@dataclass
class DemoDayState:
    day: str = ""
    trades: int = 0
    consecutive_losses: int = 0
    realized_r: float = 0.0
    ended_reason: str = ""
    traded_signal_keys: list[str] = field(default_factory=list)
    open_ticket: int = 0
    open_risk_usd: float = 0.0
    open_entry: float = 0.0
    open_sl: float = 0.0
    open_direction: str = ""
    open_lot: float = 0.0
    last_m15_close: str = ""
    # Persisted across Israel day rolls and restarts — never re-book these tickets.
    booked_close_tickets: list[int] = field(default_factory=list)


def compute_demo_lot(balance: float, sl_pips: float, spec: SymbolSpec, risk_pct: float) -> tuple[bool, float, float, str]:
    """Lot from ``risk_pct`` of balance and SL distance; round down to volume step; clamp min/max."""
    if balance <= 0 or sl_pips <= 0 or spec.pip_value_per_lot <= 0:
        return False, 0.0, 0.0, f"invalid sizing (balance={balance}, sl_pips={sl_pips})"
    loss_per_lot = sl_pips * spec.pip_value_per_lot
    budget = balance * risk_pct / _PCT
    raw = budget / loss_per_lot
    lot = _round_down(raw, spec.volume_step)
    lot = min(lot, spec.volume_max)
    if lot + _EPS < spec.volume_min:
        return False, 0.0, 0.0, f"computed lot {raw:.4f} < volume_min {spec.volume_min}"
    risk_usd = lot * loss_per_lot
    return True, lot, risk_usd, f"lot {lot} risks {risk_usd:.2f} USD ({risk_pct:g}% of {balance:.2f})"


def sl_pips_from_fill(direction: str, fill: float, sl: float, pip_size: float) -> float:
    """Stop distance in price pips from an actual (or expected) fill to SL."""
    if pip_size <= 0:
        return 0.0
    if direction == "long":
        return max(0.0, (fill - sl) / pip_size)
    return max(0.0, (sl - fill) / pip_size)


def signal_key(signal: RangeBreakoutSignal) -> str:
    return f"{signal.day.isoformat()}|{signal.session}|{signal.direction}|{signal.signal_time.value}"


class DemoTradeLog:
    """Append-only decision / trade log + daily summary files."""

    def __init__(self, trades_csv: Path, daily_dir: Path, timezone: str) -> None:
        self.trades_csv = trades_csv
        self.daily_dir = daily_dir
        self.zone = get_zoneinfo(timezone)
        self.trades_csv.parent.mkdir(parents=True, exist_ok=True)
        self.daily_dir.mkdir(parents=True, exist_ok=True)
        if not self.trades_csv.is_file():
            with self.trades_csv.open("w", encoding="utf-8", newline="") as handle:
                csv.DictWriter(handle, fieldnames=CSV_FIELDS).writeheader()

    def _israel(self, moment: pd.Timestamp) -> str:
        return moment.tz_convert(self.zone).strftime("%Y-%m-%d %H:%M:%S%z")

    def write(
        self,
        moment: pd.Timestamp,
        event: str,
        *,
        reason: str = "",
        direction: str = "",
        price: float = 0.0,
        spread_pips: float = 0.0,
        sl: float = 0.0,
        tp: float = 0.0,
        lot: float = 0.0,
        ticket: int = 0,
        r_multiple: float = float("nan"),
        balance: float = 0.0,
        dry_run: bool = False,
    ) -> None:
        row = {
            "timestamp_israel": self._israel(moment),
            "event": event,
            "reason": reason,
            "direction": direction,
            "price": f"{price:.5f}" if price else "",
            "spread_pips": f"{spread_pips:.2f}" if spread_pips else "",
            "sl": f"{sl:.5f}" if sl else "",
            "tp": f"{tp:.5f}" if tp else "",
            "lot": f"{lot:.2f}" if lot else "",
            "ticket": str(ticket) if ticket else "",
            "r_multiple": "" if (isinstance(r_multiple, float) and math.isnan(r_multiple)) else f"{r_multiple:.4f}",
            "balance": f"{balance:.2f}" if balance else "",
            "dry_run": "1" if dry_run else "0",
        }
        with self.trades_csv.open("a", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=CSV_FIELDS).writerow(row)
        logger.info("demo-run %s %s", event, reason or direction)

    def write_daily_summary(self, day: str, state: DemoDayState, balance: float) -> Path:
        path = self.daily_dir / f"summary_{day}.txt"
        lines = [
            f"demo-run daily summary {day}",
            f"trades={state.trades}",
            f"realized_r={state.realized_r:+.3f}",
            f"consecutive_losses={state.consecutive_losses}",
            f"ended_reason={state.ended_reason or '-'}",
            f"balance={balance:.2f}",
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


def ensure_demo_account(broker: BrokerBase) -> None:
    """Hard guard: exit path if the connected account is not DEMO."""
    info = broker.account_info()
    if not info.is_demo or str(info.trade_mode).upper() != "DEMO":
        raise NotDemoAccountError(
            f"account trade mode is {info.trade_mode!r}, not DEMO - refusing to run demo-run "
            "(this command never places orders on a real account)"
        )


@dataclass
class DemoRunner:
    """Poll MT5, evaluate the frozen London range-breakout preset, place demo market orders."""

    cfg: Config
    broker: BrokerBase
    dry_run: bool = False
    preset_name: str = DEMO_PRESET_DEFAULT

    def __post_init__(self) -> None:
        self.demo: DemoRunCfg = self.cfg.demo_run
        self.symbol = self.cfg.instrument.symbol
        self.magic = int(self.demo.magic_number)
        self.comment = str(self.demo.comment)[:31]
        self.israel = get_zoneinfo(self.cfg.session.timezone)
        self.lock = ProcessLock(self.cfg.resolve_path(self.demo.lock_file))
        self.log = DemoTradeLog(
            self.cfg.resolve_path(self.demo.trades_csv),
            self.cfg.resolve_path(self.demo.daily_summary_dir),
            self.cfg.session.timezone,
        )
        self.state_path = self.cfg.resolve_path(self.demo.state_file)
        self.state = DemoDayState()
        self._variant = apply_range_preset(self.cfg, self.preset_name)
        self._rb = self._variant.range_breakout
        if "london" not in self._rb.sessions_enabled and "london" not in self._rb.sessions:
            raise ValueError(f"preset {self.preset_name!r} has no London session")
        self._session = self._rb.sessions.get("london") or self._rb.sessions[self._rb.sessions_enabled[0]]
        self._reconnect_delay = float(self.cfg.engine.reconnect.initial_delay_seconds)
        self._last_heartbeat = 0.0
        self._running = False

    # ---------------------------------------------------------------- persistence
    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.state = DemoDayState(**{k: v for k, v in payload.items() if k in DemoDayState.__dataclass_fields__})
        except (ValueError, TypeError, KeyError):
            logger.warning("demo-run state file unreadable; starting fresh")

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.state), indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def _israel_day(self, moment: pd.Timestamp) -> str:
        return moment.tz_convert(self.israel).date().isoformat()

    def _roll_day(self, now: pd.Timestamp, balance: float) -> None:
        key = self._israel_day(now)
        if self.state.day == key:
            return
        if self.state.day:
            self.log.write_daily_summary(self.state.day, self.state, balance)
        # Persist booked tickets (and open-position risk) across the day boundary.
        booked = list(self.state.booked_close_tickets)
        open_fields = {
            "open_ticket": self.state.open_ticket,
            "open_risk_usd": self.state.open_risk_usd,
            "open_entry": self.state.open_entry,
            "open_sl": self.state.open_sl,
            "open_direction": self.state.open_direction,
            "open_lot": self.state.open_lot,
            "last_m15_close": self.state.last_m15_close,
        }
        self.state = DemoDayState(day=key, booked_close_tickets=booked, **open_fields)
        self._save_state()
        logger.info("demo-run new Israel day %s (booked tickets kept: %d)", key, len(booked))

    # ---------------------------------------------------------------- risk
    def _day_blocked(self) -> Optional[str]:
        if self.state.ended_reason:
            return self.state.ended_reason
        if self.state.trades >= self.demo.max_trades_per_day:
            return f"{self.state.trades} trades today (max {self.demo.max_trades_per_day})"
        if self.state.realized_r <= -self.demo.max_daily_loss_r + _EPS:
            return f"daily loss {self.state.realized_r:+.2f}R reached -{self.demo.max_daily_loss_r:g}R"
        if self.state.consecutive_losses >= self.demo.max_consecutive_losses:
            return f"{self.state.consecutive_losses} consecutive losses (max {self.demo.max_consecutive_losses})"
        return None

    def _risk_usd_for_close(self, closed: ClosedTrade) -> float:
        if self.state.open_ticket == closed.ticket and self.state.open_risk_usd > _EPS:
            return self.state.open_risk_usd
        if self.state.open_ticket == closed.ticket and self.state.open_entry > 0 and self.state.open_sl > 0:
            pips = sl_pips_from_fill(closed.direction, self.state.open_entry, self.state.open_sl, self.cfg.instrument.pip_size)
            if pips > _EPS and self.state.open_lot > 0:
                try:
                    spec = self.broker.symbol_spec(self.symbol)
                    return pips * spec.pip_value_per_lot * self.state.open_lot
                except BrokerError:
                    pass
        return max(abs(closed.pnl_usd), _EPS)

    def _register_close(self, closed: ClosedTrade, risk_usd: float, now: pd.Timestamp, balance: float) -> None:
        if closed.ticket in self.state.booked_close_tickets:
            return
        # Only book closes whose close time falls on the current Israel trading day.
        close_day = self._israel_day(closed.time_close)
        self._roll_day(now, balance)
        if close_day != self.state.day:
            # Remember it so a later sync never tries again, but do not touch today's R.
            self.state.booked_close_tickets.append(closed.ticket)
            if len(self.state.booked_close_tickets) > 500:
                self.state.booked_close_tickets = self.state.booked_close_tickets[-300:]
            self._save_state()
            return
        r_mult = closed.pnl_usd / risk_usd if risk_usd > _EPS else 0.0
        self.state.realized_r += r_mult
        if closed.pnl_usd < -_EPS:
            self.state.consecutive_losses += 1
            outcome = "loss"
        elif closed.pnl_usd > _EPS:
            self.state.consecutive_losses = 0
            outcome = "win"
        else:
            self.state.consecutive_losses = 0
            outcome = "be"
        self.state.booked_close_tickets.append(closed.ticket)
        if len(self.state.booked_close_tickets) > 500:
            self.state.booked_close_tickets = self.state.booked_close_tickets[-300:]
        if self.state.open_ticket == closed.ticket:
            self.state.open_ticket = 0
            self.state.open_risk_usd = 0.0
            self.state.open_entry = 0.0
            self.state.open_sl = 0.0
            self.state.open_direction = ""
            self.state.open_lot = 0.0
        blocked = None
        if self.state.consecutive_losses >= self.demo.max_consecutive_losses:
            blocked = f"{self.state.consecutive_losses} consecutive losses"
        elif self.state.realized_r <= -self.demo.max_daily_loss_r + _EPS:
            blocked = f"daily loss {self.state.realized_r:+.2f}R"
        if blocked and not self.state.ended_reason:
            self.state.ended_reason = blocked
            self.log.write(now, "day_halt", reason=blocked, r_multiple=r_mult, balance=balance, dry_run=self.dry_run)
            logger.warning("demo-run kill-switch: stop new entries until next Israel day (%s)", blocked)
        self.log.write(
            now,
            "close",
            reason=f"{closed.reason}/{outcome}",
            direction=closed.direction,
            price=closed.price_close,
            lot=closed.volume,
            ticket=closed.ticket,
            r_multiple=r_mult,
            balance=balance,
            dry_run=self.dry_run,
        )
        self._save_state()

    # ---------------------------------------------------------------- signals (backtest path)
    def _evaluate_signal(self, m1: pd.DataFrame, now: pd.Timestamp) -> tuple[Optional[RangeBreakoutSignal], str]:
        day = now.tz_convert(self.israel).date()
        if day.weekday() not in set(self.cfg.session.trading_days):
            return None, "not a trading weekday (Israel)"
        m5 = resample_ohlcv(m1, self._rb.entry_timeframe)
        m15 = resample_ohlcv(m1, self._rb.trend_filter.timeframe) if self._rb.trend_filter.enabled else None
        found = scan_day_session(
            m1,
            m5,
            m15,
            day,
            self._session,
            self._rb,
            pip_size=self.cfg.instrument.pip_size,
            point_size=self.cfg.instrument.point_size,
            simulated_spread_pips=self.cfg.csv_data.simulated_spread_pips,
        )
        if found is None:
            return None, "no London range-breakout signal on closed candles"
        if found.signal_time > now + pd.Timedelta(seconds=1):
            return None, "signal in the future (data skew)"
        return found, "signal"

    # ---------------------------------------------------------------- loop helpers
    def _positions(self) -> list[Position]:
        return self.broker.positions(self.symbol, self.magic)

    def _sync_closes(self, now: pd.Timestamp, balance: float) -> None:
        since = now - pd.Timedelta(days=7)
        for closed in self.broker.closed_trades(self.magic, since):
            self._register_close(closed, self._risk_usd_for_close(closed), now, balance)

    def _pnl_usd(self, direction: str, entry: float, exit_price: float, lot: float, spec: SymbolSpec) -> float:
        pips = ((exit_price - entry) if direction == "long" else (entry - exit_price)) / self.cfg.instrument.pip_size
        return pips * spec.pip_value_per_lot * lot

    def _force_flat_if_needed(self, now: pd.Timestamp, positions: list[Position], balance: float) -> None:
        day = now.tz_convert(self.israel).date()
        zone = get_zoneinfo(self._session.timezone or self._rb.timezone)
        close_at = pd.Timestamp(datetime.combine(day, self._session.close_at), tz=zone).tz_convert("UTC")
        if now < close_at:
            return
        for pos in positions:
            if self.dry_run:
                self.log.write(now, "force_close_skipped", reason="dry-run", ticket=pos.ticket, dry_run=True, balance=balance)
                continue
            ensure_demo_account(self.broker)
            result = self.broker.close_position(pos, comment="session_close")
            if not result.ok:
                self.log.write(
                    now,
                    "force_close_failed",
                    reason=result.message,
                    direction=pos.direction,
                    price=result.price,
                    lot=pos.volume,
                    ticket=pos.ticket,
                    balance=balance,
                    dry_run=False,
                )
                continue
            exit_price = result.price or pos.price_open
            try:
                spec = self.broker.symbol_spec(self.symbol)
            except BrokerError:
                spec = SymbolSpec(0.01, 0.01, 100.0, self.cfg.broker.pip_value_fallback_usd_per_lot)
            pnl = self._pnl_usd(pos.direction, pos.price_open, exit_price, pos.volume, spec)
            risk_usd = self.state.open_risk_usd if self.state.open_ticket == pos.ticket and self.state.open_risk_usd > _EPS else max(abs(pnl), _EPS)
            r_mult = pnl / risk_usd if risk_usd > _EPS else 0.0
            self.log.write(
                now,
                "force_close",
                reason="session_close",
                direction=pos.direction,
                price=exit_price,
                lot=pos.volume,
                ticket=pos.ticket,
                r_multiple=r_mult,
                balance=balance,
                dry_run=False,
            )
            closed = ClosedTrade(
                ticket=pos.ticket,
                direction=pos.direction,
                volume=pos.volume,
                price_open=pos.price_open,
                price_close=exit_price,
                pnl_usd=pnl,
                time_open=pos.time_open,
                time_close=now,
                reason="manual",
            )
            self._register_close(closed, risk_usd, now, balance)

    def _spread_pips(self) -> tuple[float, float, float]:
        tick = self.broker.tick(self.symbol)
        spread_pips = tick.spread / self.cfg.instrument.pip_size
        return spread_pips, tick.bid, tick.ask

    def _verify_fill(self, result: OrderResult, requested_lot: float, direction: str) -> tuple[float, float, bool, str]:
        """Return ``(fill_price, fill_volume, partial, note)`` from the order result and open positions."""
        fill_price = float(result.price or 0.0)
        fill_volume = requested_lot
        positions = self._positions()
        match = next((p for p in positions if p.ticket == result.ticket), None)
        if match is None and positions:
            # Some brokers report a deal ticket different from the position ticket briefly.
            match = next((p for p in positions if p.direction == direction), positions[0])
        if match is not None:
            fill_price = float(match.price_open) or fill_price
            fill_volume = float(match.volume)
        partial = fill_volume + _EPS < requested_lot
        note = f"fill price={fill_price:.5f} volume={fill_volume}"
        if partial:
            note += f" PARTIAL (requested {requested_lot})"
        return fill_price, fill_volume, partial, note

    def _attempt_order(
        self,
        now: pd.Timestamp,
        signal: RangeBreakoutSignal,
        balance: float,
        spec: SymbolSpec,
        attempt: int,
    ) -> tuple[bool, str]:
        """One order attempt. Returns ``(done, reason)`` where done means stop retrying."""
        spread_pips, bid, ask = self._spread_pips()
        if spread_pips > self.demo.max_spread_pips + _EPS:
            self.log.write(
                now,
                "order_attempt",
                reason=f"attempt {attempt}: spread {spread_pips:.2f} > max {self.demo.max_spread_pips:g}",
                direction=signal.direction,
                spread_pips=spread_pips,
                sl=signal.sl,
                tp=signal.tp,
                balance=balance,
                dry_run=self.dry_run,
            )
            return False, "spread"
        expected_fill = ask if signal.direction == "long" else bid
        sl_pips = sl_pips_from_fill(signal.direction, expected_fill, signal.sl, self.cfg.instrument.pip_size)
        if sl_pips <= _EPS:
            self.log.write(
                now,
                "order_attempt",
                reason=f"attempt {attempt}: invalid SL distance from fill estimate",
                direction=signal.direction,
                price=expected_fill,
                sl=signal.sl,
                balance=balance,
                dry_run=self.dry_run,
            )
            return True, "bad_sl"  # no point retrying
        ok, lot, risk_usd, size_reason = compute_demo_lot(balance, sl_pips, spec, self.demo.risk_per_trade_pct)
        if not ok:
            self.log.write(
                now,
                "order_attempt",
                reason=f"attempt {attempt}: {size_reason}",
                direction=signal.direction,
                price=expected_fill,
                sl=signal.sl,
                balance=balance,
                dry_run=self.dry_run,
            )
            return True, "sizing"
        self.log.write(
            now,
            "order_attempt",
            reason=f"attempt {attempt}: {size_reason}",
            direction=signal.direction,
            price=expected_fill,
            spread_pips=spread_pips,
            sl=signal.sl,
            tp=signal.tp,
            lot=lot,
            balance=balance,
            dry_run=self.dry_run,
        )
        if self.dry_run:
            self.log.write(
                now,
                "order_dry_run",
                reason=f"attempt {attempt}: dry-run not sent",
                direction=signal.direction,
                price=expected_fill,
                spread_pips=spread_pips,
                sl=signal.sl,
                tp=signal.tp,
                lot=lot,
                balance=balance,
                dry_run=True,
            )
            return True, "dry_run"
        ensure_demo_account(self.broker)
        result = self.broker.open_position(
            self.symbol, signal.direction, lot, signal.sl, signal.tp, self.magic, self.comment
        )
        if not result.ok:
            self.log.write(
                now,
                "order_failed",
                reason=f"attempt {attempt}: {result.message}",
                direction=signal.direction,
                price=expected_fill,
                spread_pips=spread_pips,
                sl=signal.sl,
                tp=signal.tp,
                lot=lot,
                balance=balance,
                dry_run=False,
            )
            return False, "reject"
        fill_price, fill_volume, partial, fill_note = self._verify_fill(result, lot, signal.direction)
        actual_sl_pips = sl_pips_from_fill(signal.direction, fill_price, signal.sl, self.cfg.instrument.pip_size)
        actual_risk = fill_volume * actual_sl_pips * spec.pip_value_per_lot if actual_sl_pips > _EPS else risk_usd
        self.log.write(
            now,
            "order_sent",
            reason=f"attempt {attempt}: {result.message}",
            direction=signal.direction,
            price=fill_price,
            spread_pips=spread_pips,
            sl=signal.sl,
            tp=signal.tp,
            lot=fill_volume,
            ticket=result.ticket,
            balance=balance,
            dry_run=False,
        )
        self.log.write(
            now,
            "fill",
            reason=fill_note + (" PARTIAL" if partial else ""),
            direction=signal.direction,
            price=fill_price,
            spread_pips=spread_pips,
            sl=signal.sl,
            tp=signal.tp,
            lot=fill_volume,
            ticket=result.ticket,
            balance=balance,
            dry_run=False,
        )
        if partial:
            self.log.write(
                now,
                "partial_fill",
                reason=f"requested {lot}, filled {fill_volume}",
                direction=signal.direction,
                price=fill_price,
                lot=fill_volume,
                ticket=result.ticket,
                balance=balance,
                dry_run=False,
            )
        self.state.open_ticket = result.ticket
        self.state.open_risk_usd = actual_risk
        self.state.open_entry = fill_price
        self.state.open_sl = signal.sl
        self.state.open_direction = signal.direction
        self.state.open_lot = fill_volume
        return True, "filled"

    def _maybe_enter(self, now: pd.Timestamp, m1: pd.DataFrame, balance: float, spec: SymbolSpec) -> None:
        blocked = self._day_blocked()
        if blocked:
            self.log.write(now, "no_entry", reason=f"day halted: {blocked}", balance=balance, dry_run=self.dry_run)
            return
        if self._positions():
            self.log.write(now, "no_entry", reason="position already open (magic)", balance=balance, dry_run=self.dry_run)
            return
        signal, reason = self._evaluate_signal(m1, now)
        if signal is None:
            self.log.write(now, "no_signal", reason=reason, balance=balance, dry_run=self.dry_run)
            return
        key = signal_key(signal)
        if key in self.state.traded_signal_keys:
            self.log.write(now, "no_entry", reason="signal already acted on", direction=signal.direction, dry_run=self.dry_run)
            return
        self.log.write(
            now,
            "signal",
            reason="london range-breakout",
            direction=signal.direction,
            price=signal.entry,
            sl=signal.sl,
            tp=signal.tp,
            balance=balance,
            dry_run=self.dry_run,
        )
        max_attempts = 1 + MAX_ORDER_RETRIES
        for attempt in range(1, max_attempts + 1):
            # Re-validate signal and market each attempt.
            if attempt > 1:
                again, again_reason = self._evaluate_signal(m1, now)
                if again is None or signal_key(again) != key:
                    self.log.write(
                        now,
                        "order_attempt",
                        reason=f"attempt {attempt}: signal no longer valid ({again_reason})",
                        balance=balance,
                        dry_run=self.dry_run,
                    )
                    break
                signal = again
            done, status = self._attempt_order(now, signal, balance, spec, attempt)
            if done and status in ("filled", "dry_run"):
                self.state.traded_signal_keys.append(key)
                self.state.trades += 1
                self._save_state()
                return
            if done:
                # Permanent failure (sizing / bad SL) — mark acted so we do not spin forever.
                self.state.traded_signal_keys.append(key)
                self._save_state()
                return
            if attempt < max_attempts:
                time.sleep(ORDER_RETRY_SLEEP_S)
        # Retries exhausted without a fill — leave signal unmarked so a later M15 can re-evaluate;
        # this M15 bar's gate is still advanced by the caller.
        self.log.write(now, "order_give_up", reason=f"rejected after {max_attempts} attempts", dry_run=self.dry_run)

    def _heartbeat(self, now: pd.Timestamp, balance: float, positions: list[Position]) -> None:
        period = self.demo.heartbeat_minutes * 60.0
        if time.monotonic() - self._last_heartbeat < period:
            return
        self._last_heartbeat = time.monotonic()
        israel = now.tz_convert(self.israel)
        logger.info(
            "HEARTBEAT %s UTC / %s Israel | demo-run preset=%s dry_run=%s balance=%.2f open=%d trades_today=%d "
            "realized_R=%+.2f halt=%s",
            now.strftime("%Y-%m-%d %H:%M"),
            israel.strftime("%Y-%m-%d %H:%M"),
            self.preset_name,
            self.dry_run,
            balance,
            len(positions),
            self.state.trades,
            self.state.realized_r,
            self.state.ended_reason or "off",
        )

    def _connect(self) -> None:
        self.broker.connect()
        ensure_demo_account(self.broker)

    def _handle_disconnect(self, exc: Exception) -> None:
        logger.error("CONNECTION LOST: %s — no new entries; retrying in %.0fs", exc, self._reconnect_delay)
        try:
            self.broker.disconnect()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(self._reconnect_delay)
        cfg = self.cfg.engine.reconnect
        self._reconnect_delay = min(self._reconnect_delay * cfg.backoff_factor, cfg.max_delay_seconds)

    def run(self) -> None:
        if self.preset_name not in self.cfg.range_breakout.presets:
            raise ValueError(f"unknown range-breakout preset {self.preset_name!r}")
        self.lock.acquire()
        self._load_state()
        self._running = True
        logger.info(
            "demo-run starting preset=%s magic=%s dry_run=%s (DEMO accounts only)",
            self.preset_name,
            self.magic,
            self.dry_run,
        )
        try:
            while self._running:
                try:
                    if not self.broker.is_connected():
                        self._connect()
                        self._reconnect_delay = float(self.cfg.engine.reconnect.initial_delay_seconds)
                        logger.info("CONNECTION RESTORED (account DEMO)")
                    ensure_demo_account(self.broker)
                    now = self.broker.now()
                    info = self.broker.account_info()
                    self._roll_day(now, info.balance)
                    self._sync_closes(now, info.balance)
                    positions = self._positions()
                    self._force_flat_if_needed(now, positions, info.balance)
                    positions = self._positions()
                    self._heartbeat(now, info.balance, positions)

                    m1 = self.broker.get_m1_candles(self.symbol, self.demo.m1_lookback_bars)
                    if m1.empty or len(m1) < 100:
                        self.log.write(now, "no_signal", reason="missing M1 candles", balance=info.balance, dry_run=self.dry_run)
                        time.sleep(self.demo.poll_interval_seconds)
                        continue
                    m15 = resample_ohlcv(m1, self._rb.trend_filter.timeframe)
                    if m15.empty:
                        time.sleep(self.demo.poll_interval_seconds)
                        continue
                    last_open = m15.index[-1]
                    last_close = last_open + timeframe_delta(self._rb.trend_filter.timeframe)
                    last_key = str(last_close.value)
                    if last_key != self.state.last_m15_close and last_close <= now:
                        if not positions:
                            spec = self.broker.symbol_spec(self.symbol)
                            self._maybe_enter(now, m1, info.balance, spec)
                        else:
                            self.log.write(now, "no_entry", reason="open position — skip new signal", dry_run=self.dry_run)
                        # Advance the M15 gate only after entry attempts for this bar finish.
                        self.state.last_m15_close = last_key
                        self._save_state()
                    time.sleep(self.demo.poll_interval_seconds)
                except NotDemoAccountError:
                    raise
                except BrokerConnectionError as exc:
                    self._handle_disconnect(exc)
                except BrokerError as exc:
                    logger.exception("broker error: %s", exc)
                    time.sleep(self.demo.poll_interval_seconds)
                except KeyboardInterrupt:
                    logger.info("demo-run stopped by user")
                    self._running = False
        finally:
            try:
                now = self.broker.now() if self.broker.is_connected() else pd.Timestamp.now(tz="UTC")
                bal = self.broker.account_info().balance if self.broker.is_connected() else 0.0
                if self.state.day:
                    self.log.write_daily_summary(self.state.day, self.state, bal)
            except Exception:  # noqa: BLE001
                pass
            try:
                self.broker.disconnect()
            except Exception:  # noqa: BLE001
                pass
            self.lock.release()


def run_demo(cfg: Config, *, preset: str = DEMO_PRESET_DEFAULT, dry_run: bool = False, broker: Optional[BrokerBase] = None) -> None:
    """Entry used by the CLI. ``broker`` is injectable for tests."""
    from gbpjpy_bot.broker.mt5_broker import MT5Broker

    if broker is None:
        broker = MT5Broker(cfg)
    DemoRunner(cfg, broker, dry_run=dry_run, preset_name=preset).run()


__all__ = [
    "DEMO_PRESET_DEFAULT",
    "MAX_ORDER_RETRIES",
    "DemoDayState",
    "DemoRunLockError",
    "DemoRunner",
    "DemoTradeLog",
    "ProcessLock",
    "compute_demo_lot",
    "ensure_demo_account",
    "run_demo",
    "signal_key",
    "sl_pips_from_fill",
    "_pid_is_alive",
]
