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
from gbpjpy_bot.live.telegram import (
    TelegramNotifier,
    load_telegram_config,
    maybe_load_dotenv,
    msg_bot_start,
    msg_bot_stop,
    msg_close,
    msg_eod,
    msg_entry,
    msg_error,
    msg_kill_switch,
    msg_mt5_disconnect,
    msg_mt5_reconnect,
    msg_order_not_placed,
)
from gbpjpy_bot.risk.manager import SymbolSpec, _round_down
from gbpjpy_bot.strategy.news import load_news, nearby_news_label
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
    "planned_entry",
    "fill_price",
    "slippage_pips",
    "spread_at_entry",
    "news_label",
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
    """Processed-signal registry: acted on, permanently skipped, or logged once (e.g. stale)."""
    open_ticket: int = 0
    open_risk_usd: float = 0.0
    open_entry: float = 0.0
    open_sl: float = 0.0
    open_tp: float = 0.0
    open_direction: str = ""
    open_lot: float = 0.0
    open_time: str = ""  # ISO UTC of fill — for duration in close Telegram
    open_rr: float = 0.0  # planned RR at entry (dry-run TP R); live also stores in ticket_meta
    next_virtual_ticket: int = -1
    """Monotonic negative id allocator for dry-run paper tickets (survives day rolls)."""
    last_entry_bar_close: str = ""
    """Gate key: close-time value of the last processed entry-timeframe (M5) bar."""
    # Persisted across Israel day rolls and restarts — never re-book these tickets.
    booked_close_tickets: list[int] = field(default_factory=list)
    # Planned risk / levels keyed by ticket str — survives restart for correct R.
    ticket_risk_usd: dict[str, float] = field(default_factory=dict)
    ticket_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Lifetime stats for EOD vs hold-out (survive day rolls).
    lifetime_closes: int = 0
    lifetime_wins: int = 0
    lifetime_r: float = 0.0


def virtual_m5_exit(
    direction: str,
    sl: float,
    tp: float,
    highs: Any,
    lows: Any,
    *,
    spread_price: float = 0.0,
) -> Optional[tuple[float, str]]:
    """Walk closed M5 OHLC; SL wins if both touch in the same candle.

    ``highs`` / ``lows`` are sequences aligned in time order (bars after entry).
    Shorts shift by ``spread_price`` (ask = bid + spread), matching the backtest.
    Returns ``(exit_price, reason)`` with reason ``\"sl\"`` or ``\"tp\"``, or ``None``.
    """
    long = direction == "long"
    spr = max(0.0, float(spread_price))
    for high, low in zip(highs, lows):
        hi = float(high)
        lo = float(low)
        if long:
            sl_hit = lo <= sl + _EPS
            tp_hit = hi >= tp - _EPS
        else:
            sl_hit = hi + spr >= sl - _EPS
            tp_hit = lo + spr <= tp + _EPS
        if sl_hit:
            return float(sl), "sl"
        if tp_hit:
            return float(tp), "tp"
    return None


def virtual_r_multiple(
    reason: str,
    *,
    rr: float,
    sl_pips: float,
    slippage_pips: float,
    spread_pips: float = 0.0,
    spread_already_in_price: bool = True,
) -> float:
    """Paper R: -1 at SL, +RR at TP, minus slippage in R units.

    Spread is counted once via bid/ask fill and short trigger shift in
    :func:`virtual_m5_exit`. Pass ``spread_already_in_price=False`` only when
    the fill/exit prices did not already embed the spread.
    """
    friction_pips = max(0.0, float(slippage_pips))
    if not spread_already_in_price:
        friction_pips += max(0.0, float(spread_pips))
    cost = (friction_pips / sl_pips) if sl_pips > _EPS else 0.0
    if reason == "sl":
        return -1.0 - cost
    if reason == "tp":
        return float(rr) - cost
    raise ValueError(f"unsupported virtual exit reason {reason!r}")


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


def slippage_pips(direction: str, planned: float, fill: float, pip_size: float) -> float:
    """Signed slippage in pips (positive = worse fill vs planned entry)."""
    if pip_size <= 0 or planned <= 0 or fill <= 0:
        return 0.0
    if direction == "long":
        return (fill - planned) / pip_size
    return (planned - fill) / pip_size


def signal_key(signal: RangeBreakoutSignal) -> str:
    return f"{signal.day.isoformat()}|{signal.session}|{signal.direction}|{signal.signal_time.value}"


def _fmt_opt(value: float, digits: int) -> str:
    """Format a numeric CSV field; ``0`` is written as ``0.00`` (not blank)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{float(value):.{digits}f}"


class DemoTradeLog:
    """Append-only decision / trade log + daily summary files."""

    def __init__(self, trades_csv: Path, daily_dir: Path, timezone: str) -> None:
        self.trades_csv = trades_csv
        self.daily_dir = daily_dir
        self.zone = get_zoneinfo(timezone)
        self.trades_csv.parent.mkdir(parents=True, exist_ok=True)
        self.daily_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        if not self.trades_csv.is_file():
            with self.trades_csv.open("w", encoding="utf-8", newline="") as handle:
                csv.DictWriter(handle, fieldnames=CSV_FIELDS).writeheader()
            return
        with self.trades_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            existing = next(reader, [])
        if existing == CSV_FIELDS:
            return
        # Migrate: re-read rows under old header and rewrite with the current schema.
        rows: list[dict[str, str]] = []
        with self.trades_csv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append({k: row.get(k, "") for k in CSV_FIELDS})
        with self.trades_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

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
        planned_entry: float = 0.0,
        fill_price: float = 0.0,
        slip_pips: float = float("nan"),
        spread_at_entry: float = 0.0,
        news_label: str = "",
        on_error: Optional[Any] = None,
    ) -> bool:
        """Append one row. Never raises: retries once on OSError, returns False on failure."""
        row = {
            "timestamp_israel": self._israel(moment),
            "event": event,
            "reason": reason,
            "direction": direction,
            "price": _fmt_opt(price, 5),
            "spread_pips": _fmt_opt(spread_pips, 2),
            "sl": _fmt_opt(sl, 5),
            "tp": _fmt_opt(tp, 5),
            "lot": _fmt_opt(lot, 2),
            "ticket": str(ticket) if ticket else "",
            "r_multiple": "" if (isinstance(r_multiple, float) and math.isnan(r_multiple)) else f"{r_multiple:.4f}",
            "balance": _fmt_opt(balance, 2),
            "dry_run": "1" if dry_run else "0",
            "planned_entry": _fmt_opt(planned_entry, 5),
            "fill_price": _fmt_opt(fill_price, 5),
            "slippage_pips": (
                "" if (isinstance(slip_pips, float) and math.isnan(slip_pips)) else f"{slip_pips:.2f}"
            ),
            "spread_at_entry": _fmt_opt(spread_at_entry, 2),
            "news_label": news_label,
        }
        last_exc: Optional[BaseException] = None
        for attempt in range(2):
            try:
                with self.trades_csv.open("a", encoding="utf-8", newline="") as handle:
                    csv.DictWriter(handle, fieldnames=CSV_FIELDS).writerow(row)
                logger.info("demo-run %s %s", event, reason or direction)
                return True
            except OSError as exc:
                last_exc = exc
                logger.warning("demo-run CSV write failed (attempt %d): %s", attempt + 1, exc)
                time.sleep(0.05)
        msg = f"demo-run CSV write failed: {last_exc}"
        logger.error(msg)
        if on_error is not None:
            try:
                on_error(msg)
            except Exception:  # noqa: BLE001
                pass
        return False

    def write_safe(self, moment: pd.Timestamp, event: str, **kwargs: Any) -> bool:
        """Alias of :meth:`write` (isolated I/O; never raises)."""
        return self.write(moment, event, **kwargs)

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
        maybe_load_dotenv(self.cfg.root)
        self._tg = TelegramNotifier(
            load_telegram_config(timeout_seconds=float(self.demo.telegram_timeout_seconds))
        )
        news_path = self.cfg.resolve_path(self.cfg.news_blackout.file)
        self._news = load_news(news_path, self.cfg.news_blackout)
        self._disconnect_since: Optional[float] = None
        self._disconnect_alerted = False
        self._session_open = False
        self._day_closes: list[float] = []  # R multiples closed today (for EOD win rate)
        self._skip_tg_keys: set[str] = set()  # de-dupe noisy skip Telegram alerts

    # ---------------------------------------------------------------- persistence
    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            filtered = {k: v for k, v in payload.items() if k in DemoDayState.__dataclass_fields__}
            # JSON object keys are str; normalise ticket maps.
            if "ticket_risk_usd" in filtered and isinstance(filtered["ticket_risk_usd"], dict):
                filtered["ticket_risk_usd"] = {str(k): float(v) for k, v in filtered["ticket_risk_usd"].items()}
            if "ticket_meta" in filtered and isinstance(filtered["ticket_meta"], dict):
                filtered["ticket_meta"] = {str(k): dict(v) for k, v in filtered["ticket_meta"].items()}
            # Migrate pre-M5-gate state field.
            if "last_entry_bar_close" not in filtered and "last_m15_close" in payload:
                filtered["last_entry_bar_close"] = str(payload.get("last_m15_close") or "")
            filtered.pop("last_m15_close", None)
            self.state = DemoDayState(**filtered)
        except (ValueError, TypeError, KeyError):
            logger.warning("demo-run state file unreadable; starting fresh")

    def _save_state(self) -> None:
        """Atomic state persist (temp file then rename). Never raises into the trading loop."""
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(self.state), indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.state_path)
        except OSError as exc:
            logger.error("demo-run state save failed: %s", exc)
            self._notify(msg_error(reason=f"state save failed: {exc}"))

    def _log(self, moment: pd.Timestamp, event: str, **kwargs: Any) -> bool:
        """CSV write that never stops trading; Telegram on persistent failure."""
        return self.log.write(
            moment,
            event,
            on_error=lambda msg: self._notify(msg_error(reason=msg)),
            **kwargs,
        )

    def _israel_day(self, moment: pd.Timestamp) -> str:
        return moment.tz_convert(self.israel).date().isoformat()

    def _notify(self, text: str) -> None:
        try:
            self._tg.notify(text)
        except Exception:  # noqa: BLE001 - notifications must never break trading
            logger.warning("Telegram notify failed unexpectedly", exc_info=True)

    def _news_label(self, moment: pd.Timestamp) -> str:
        return nearby_news_label(
            moment,
            self._news,
            self.cfg.news_blackout,
            minutes=int(self.demo.news_label_minutes),
        )

    def _mode_label(self) -> str:
        return "dry-run" if self.dry_run else "DEMO"

    def _eod_message(self, day: str, balance: float, when: Optional[pd.Timestamp] = None) -> str:
        n = len(self._day_closes)
        wins = sum(1 for r in self._day_closes if r > _EPS)
        win_rate = (100.0 * wins / n) if n else 0.0
        life_n = int(self.state.lifetime_closes)
        life_avg = (self.state.lifetime_r / life_n) if life_n else 0.0
        life_win = (100.0 * self.state.lifetime_wins / life_n) if life_n else 0.0
        moment = when.to_pydatetime() if when is not None else None
        return msg_eod(
            day=day,
            trades=self.state.trades,
            day_r=self.state.realized_r,
            win_rate_pct=win_rate,
            balance=balance,
            life_trades=life_n,
            life_avg_r=life_avg,
            life_win_pct=life_win,
            holdout_avg_r=float(self.demo.holdout_avg_r),
            holdout_win_pct=float(self.demo.holdout_win_rate_pct),
            when=moment,
        )

    def _duration_label(self, start: pd.Timestamp, end: pd.Timestamp) -> str:
        minutes = max(0, int((end - start).total_seconds() // 60))
        if minutes < 60:
            return f"{minutes}м"
        hours, mins = divmod(minutes, 60)
        return f"{hours}ч {mins}м" if mins else f"{hours}ч"

    def _roll_day(self, now: pd.Timestamp, balance: float) -> None:
        key = self._israel_day(now)
        if self.state.day == key:
            return
        if self.state.day:
            self.log.write_daily_summary(self.state.day, self.state, balance)
            self._notify(self._eod_message(self.state.day, balance, now))
        # Persist booked tickets, per-ticket risk, and open-position risk across the day boundary.
        booked = list(self.state.booked_close_tickets)
        open_fields = {
            "open_ticket": self.state.open_ticket,
            "open_risk_usd": self.state.open_risk_usd,
            "open_entry": self.state.open_entry,
            "open_sl": self.state.open_sl,
            "open_tp": self.state.open_tp,
            "open_direction": self.state.open_direction,
            "open_lot": self.state.open_lot,
            "open_time": self.state.open_time,
            "open_rr": self.state.open_rr,
            "next_virtual_ticket": self.state.next_virtual_ticket,
            "last_entry_bar_close": self.state.last_entry_bar_close,
            "ticket_risk_usd": dict(self.state.ticket_risk_usd),
            "ticket_meta": {k: dict(v) for k, v in self.state.ticket_meta.items()},
            "lifetime_closes": self.state.lifetime_closes,
            "lifetime_wins": self.state.lifetime_wins,
            "lifetime_r": self.state.lifetime_r,
        }
        self.state = DemoDayState(day=key, booked_close_tickets=booked, **open_fields)
        self._day_closes = []
        self._skip_tg_keys = {k for k in self._skip_tg_keys if k.endswith(f"|{key}")}
        self._save_state()
        logger.info("demo-run new Israel day %s (booked tickets kept: %d)", key, len(booked))

    # ---------------------------------------------------------------- risk
    def _limit_max_trades(self) -> int:
        """Dry-run uses paper caps; live DEMO keeps ``demo_run.max_trades_per_day``."""
        if self.dry_run:
            return int(self.demo.dry_run_max_trades_per_day)
        return int(self.demo.max_trades_per_day)

    def _limit_risk_pct(self) -> float:
        if self.dry_run:
            return float(self.demo.dry_run_risk_per_trade_pct)
        return float(self.demo.risk_per_trade_pct)

    def _limit_max_daily_loss_r(self) -> float:
        """Live: ``max_daily_loss_r``. Dry-run: ``daily_stop_pct / risk_pct`` (e.g. 5% / 1% = 5R)."""
        if not self.dry_run:
            return float(self.demo.max_daily_loss_r)
        risk = float(self.demo.dry_run_risk_per_trade_pct)
        if risk <= _EPS:
            return float(self.demo.max_daily_loss_r)
        return float(self.demo.dry_run_daily_stop_pct) / risk

    def _day_blocked(self) -> Optional[str]:
        if self.state.ended_reason:
            return self.state.ended_reason
        max_trades = self._limit_max_trades()
        if self.state.trades >= max_trades:
            return f"{self.state.trades} trades today (max {max_trades})"
        max_loss_r = self._limit_max_daily_loss_r()
        if self.state.realized_r <= -max_loss_r + _EPS:
            if self.dry_run:
                return (
                    f"daily loss {self.state.realized_r:+.2f}R "
                    f"(−{self.demo.dry_run_daily_stop_pct:g}% stop / {self.demo.dry_run_risk_per_trade_pct:g}% risk)"
                )
            return f"daily loss {self.state.realized_r:+.2f}R reached -{max_loss_r:g}R"
        if self.state.consecutive_losses >= self.demo.max_consecutive_losses:
            return f"{self.state.consecutive_losses} consecutive losses (max {self.demo.max_consecutive_losses})"
        return None

    def _risk_from_levels(self, direction: str, entry: float, sl: float, lot: float) -> float:
        if entry <= 0 or sl <= 0 or lot <= 0:
            return 0.0
        pips = sl_pips_from_fill(direction, entry, sl, self.cfg.instrument.pip_size)
        if pips <= _EPS:
            return 0.0
        try:
            spec = self.broker.symbol_spec(self.symbol)
        except BrokerError:
            return 0.0
        return pips * spec.pip_value_per_lot * lot

    def _risk_from_trades_csv(self, ticket: int) -> float:
        """Recover planned risk from a logged fill/order_sent row (restart fallback)."""
        if ticket <= 0 or not self.log.trades_csv.is_file():
            return 0.0
        try:
            with self.log.trades_csv.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    if str(row.get("ticket", "")).strip() != str(ticket):
                        continue
                    if row.get("event") not in ("fill", "order_sent", "partial_fill"):
                        continue
                    try:
                        entry = float(row.get("fill_price") or row.get("price") or 0)
                        sl = float(row.get("sl") or 0)
                        lot = float(row.get("lot") or 0)
                        direction = str(row.get("direction") or "long")
                    except ValueError:
                        continue
                    risk = self._risk_from_levels(direction, entry, sl, lot)
                    if risk > _EPS:
                        return risk
        except OSError as exc:
            logger.warning("demo-run could not read trades CSV for risk recovery: %s", exc)
        return 0.0

    def _risk_usd_for_close(self, closed: ClosedTrade) -> float:
        """Resolve 1R in USD. Never uses abs(pnl) — that collapsed multi-R losses to ±1R."""
        key = str(closed.ticket)
        stored = float(self.state.ticket_risk_usd.get(key, 0.0) or 0.0)
        if stored > _EPS:
            return stored
        if self.state.open_ticket == closed.ticket and self.state.open_risk_usd > _EPS:
            return self.state.open_risk_usd
        meta = self.state.ticket_meta.get(key) or {}
        if meta:
            risk = self._risk_from_levels(
                str(meta.get("direction") or closed.direction),
                float(meta.get("entry") or 0),
                float(meta.get("sl") or 0),
                float(meta.get("lot") or closed.volume or 0),
            )
            if risk > _EPS:
                logger.warning(
                    "demo-run risk for ticket %s recovered from stored SL/lot (%.2f USD)",
                    closed.ticket,
                    risk,
                )
                return risk
        if self.state.open_ticket == closed.ticket:
            risk = self._risk_from_levels(
                self.state.open_direction or closed.direction,
                self.state.open_entry,
                self.state.open_sl,
                self.state.open_lot or closed.volume,
            )
            if risk > _EPS:
                logger.warning(
                    "demo-run risk for ticket %s recomputed from open SL/lot (%.2f USD)",
                    closed.ticket,
                    risk,
                )
                return risk
        # Order / fill record in demo_trades.csv (MT5 history analogue via our log + magic).
        risk = self._risk_from_trades_csv(closed.ticket)
        if risk > _EPS:
            logger.warning(
                "demo-run risk for ticket %s recovered from trades CSV / order record (%.2f USD)",
                closed.ticket,
                risk,
            )
            return risk
        # Last resort: levels on the closed trade itself (entry + volume) with open_sl if any.
        risk = self._risk_from_levels(closed.direction, closed.price_open, self.state.open_sl, closed.volume)
        if risk > _EPS:
            logger.warning(
                "demo-run risk for ticket %s recomputed from close entry + stored SL (%.2f USD)",
                closed.ticket,
                risk,
            )
            return risk
        logger.error(
            "demo-run cannot resolve risk for ticket %s — refusing abs(pnl) fallback; using volume*pip proxy skipped",
            closed.ticket,
        )
        self._notify(msg_error(reason=f"risk missing ticket={closed.ticket}"))
        return 0.0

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
            # Clear stale open_* if this ticket was still marked open after a day roll.
            self._clear_open_if_ticket(closed.ticket)
            self._save_state()
            return
        if risk_usd <= _EPS:
            logger.error(
                "demo-run skip R booking for ticket %s (risk unresolved; kill-switch not fed abs(pnl))",
                closed.ticket,
            )
            self.state.booked_close_tickets.append(closed.ticket)
            self._clear_open_if_ticket(closed.ticket)
            self._save_state()
            return
        r_mult = closed.pnl_usd / risk_usd
        planned = self.state.open_entry if self.state.open_ticket == closed.ticket else closed.price_open
        meta = self.state.ticket_meta.get(str(closed.ticket)) or {}
        if planned <= 0 and meta:
            planned = float(meta.get("entry") or 0)
        self.state.realized_r += r_mult
        self.state.lifetime_closes += 1
        self.state.lifetime_r += r_mult
        if closed.pnl_usd < -_EPS:
            self.state.consecutive_losses += 1
            outcome = "loss"
            win = False
        elif closed.pnl_usd > _EPS:
            self.state.consecutive_losses = 0
            self.state.lifetime_wins += 1
            outcome = "win"
            win = True
        else:
            self.state.consecutive_losses = 0
            outcome = "be"
            win = False
        self.state.booked_close_tickets.append(closed.ticket)
        if len(self.state.booked_close_tickets) > 500:
            self.state.booked_close_tickets = self.state.booked_close_tickets[-300:]
        open_time = self.state.open_time
        meta = self.state.ticket_meta.get(str(closed.ticket)) or {}
        if not open_time and meta.get("time"):
            open_time = str(meta["time"])
        self._clear_open_if_ticket(closed.ticket)
        blocked = None
        kill_reason = ""
        max_trades = self._limit_max_trades()
        max_loss_r = self._limit_max_daily_loss_r()
        if self.state.consecutive_losses >= self.demo.max_consecutive_losses:
            blocked = f"{self.state.consecutive_losses} consecutive losses"
            kill_reason = f"{self.demo.max_consecutive_losses} убытка подряд"
        elif self.state.realized_r <= -max_loss_r + _EPS:
            blocked = f"daily loss {self.state.realized_r:+.2f}R (max -{max_loss_r:g}R)"
            if self.dry_run:
                kill_reason = f"лимит −{self.demo.dry_run_daily_stop_pct:g}% за день"
            else:
                kill_reason = f"лимит −{max_loss_r:g}R за день"
        elif self.state.trades >= max_trades:
            # trades already counted on entry; surface if we somehow close into the cap
            kill_reason = f"{max_trades} сделок за день"
        if blocked and not self.state.ended_reason:
            self.state.ended_reason = blocked
            self._log(now, "day_halt", reason=blocked, r_multiple=r_mult, balance=balance, dry_run=self.dry_run)
            logger.warning("demo-run kill-switch: stop new entries until next Israel day (%s)", blocked)
            self._notify(msg_kill_switch(reason=kill_reason or blocked, when=now.to_pydatetime()))
        news = self._news_label(now)
        self._day_closes.append(r_mult)
        self._log(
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
            planned_entry=planned,
            fill_price=closed.price_open,
            news_label=news,
        )
        try:
            start_ts = pd.Timestamp(open_time) if open_time else closed.time_open
        except (ValueError, TypeError):
            start_ts = closed.time_open
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
        duration = self._duration_label(start_ts, closed.time_close)
        if outcome != "be":
            self._notify(
                msg_close(
                    win=win,
                    r_mult=r_mult,
                    pnl_usd=closed.pnl_usd,
                    entry=float(planned or closed.price_open),
                    exit_price=float(closed.price_close),
                    duration=duration,
                    day_r=self.state.realized_r,
                    trades_today=self.state.trades,
                    max_trades=int(self._limit_max_trades()),
                    when=now.to_pydatetime(),
                )
            )
        self._save_state()

    def _clear_open_if_ticket(self, ticket: int) -> None:
        key = str(ticket)
        self.state.ticket_risk_usd.pop(key, None)
        self.state.ticket_meta.pop(key, None)
        if self.state.open_ticket != ticket:
            return
        self.state.open_ticket = 0
        self.state.open_risk_usd = 0.0
        self.state.open_entry = 0.0
        self.state.open_sl = 0.0
        self.state.open_tp = 0.0
        self.state.open_direction = ""
        self.state.open_lot = 0.0
        self.state.open_time = ""
        self.state.open_rr = 0.0

    def _alloc_virtual_ticket(self) -> int:
        """Monotonic negative ticket ids for dry-run paper positions (never collide with MT5)."""
        ticket = int(self.state.next_virtual_ticket)
        if ticket >= 0:
            ticket = -1
        self.state.next_virtual_ticket = ticket - 1
        return ticket

    def _virtual_position(self) -> Optional[Position]:
        if not self.dry_run or not self.state.open_ticket:
            return None
        try:
            opened = pd.Timestamp(self.state.open_time) if self.state.open_time else pd.Timestamp.now(tz="UTC")
        except (ValueError, TypeError):
            opened = pd.Timestamp.now(tz="UTC")
        if opened.tzinfo is None:
            opened = opened.tz_localize("UTC")
        return Position(
            int(self.state.open_ticket),
            self.state.open_direction or "long",  # type: ignore[arg-type]
            float(self.state.open_lot),
            float(self.state.open_entry),
            float(self.state.open_sl),
            float(self.state.open_tp),
            opened,
            self.magic,
            self.comment,
        )

    def _open_positions(self) -> list[Position]:
        """Broker positions, or the dry-run virtual position when paper-trading."""
        live = self._positions()
        if live:
            return live
        virtual = self._virtual_position()
        return [virtual] if virtual is not None else []

    def _mark_signal_processed(self, key: str) -> None:
        if key and key not in self.state.traded_signal_keys:
            self.state.traded_signal_keys.append(key)

    def _register_virtual_close(
        self,
        *,
        now: pd.Timestamp,
        exit_price: float,
        reason: str,
        r_mult: float,
        balance: float,
    ) -> None:
        """Book a dry-run paper close through the same kill-switch path as live.

        ``now`` is wall-clock (day roll / booking day). Do not pass a historical bar
        close here — that can roll the day state backwards.
        """
        ticket = int(self.state.open_ticket)
        if ticket == 0 or ticket in self.state.booked_close_tickets:
            return
        risk_usd = float(self.state.open_risk_usd)
        if risk_usd <= _EPS:
            risk_usd = float(self.state.ticket_risk_usd.get(str(ticket), 0.0) or 0.0)
        pnl = r_mult * risk_usd if risk_usd > _EPS else 0.0
        try:
            opened = pd.Timestamp(self.state.open_time) if self.state.open_time else now
        except (ValueError, TypeError):
            opened = now
        if opened.tzinfo is None:
            opened = opened.tz_localize("UTC")
        closed = ClosedTrade(
            ticket=ticket,
            direction=self.state.open_direction or "long",  # type: ignore[arg-type]
            volume=float(self.state.open_lot),
            price_open=float(self.state.open_entry),
            price_close=float(exit_price),
            pnl_usd=float(pnl),
            time_open=opened,
            time_close=now,
            reason=reason,
        )
        self._register_close(closed, risk_usd, now, balance)

    def _resolve_virtual_on_m5(self, now: pd.Timestamp, m1: pd.DataFrame, balance: float) -> None:
        """Walk closed M5 bars since entry and close on SL/TP (SL wins ties)."""
        if not self.dry_run or not self.state.open_ticket:
            return
        if m1 is None or m1.empty:
            return
        if self.state.open_entry <= _EPS or self.state.open_sl <= _EPS or self.state.open_tp <= _EPS:
            return
        try:
            entry_time = pd.Timestamp(self.state.open_time) if self.state.open_time else None
        except (ValueError, TypeError):
            entry_time = None
        if entry_time is None:
            return
        if entry_time.tzinfo is None:
            entry_time = entry_time.tz_localize("UTC")
        entry_tf = self._rb.entry_timeframe
        m5 = resample_ohlcv(m1, entry_tf)
        if m5.empty:
            return
        bar_delta = timeframe_delta(entry_tf)
        direction = self.state.open_direction or "long"
        spread_price = float(self.demo.dry_run_spread_pips) * float(self.cfg.instrument.pip_size)
        hit: Optional[tuple[float, str]] = None
        for open_ts, row in m5.iterrows():
            bar_close = pd.Timestamp(open_ts) + bar_delta
            if bar_close.tzinfo is None:
                bar_close = bar_close.tz_localize("UTC")
            if bar_close <= entry_time or bar_close > now:
                continue
            hit = virtual_m5_exit(
                direction,
                self.state.open_sl,
                self.state.open_tp,
                [float(row["high"])],
                [float(row["low"])],
                spread_price=spread_price,
            )
            if hit is not None:
                break
        if hit is None:
            return
        exit_price, reason = hit
        sl_pips = sl_pips_from_fill(
            direction,
            self.state.open_entry,
            self.state.open_sl,
            self.cfg.instrument.pip_size,
        )
        rr = float(self.state.open_rr)
        if rr <= _EPS:
            meta = self.state.ticket_meta.get(str(self.state.open_ticket)) or {}
            rr = float(meta.get("rr") or 0.0)
        # Spread already in ask fill + short trigger shift; R friction is slippage only.
        r_mult = virtual_r_multiple(
            reason,
            rr=rr,
            sl_pips=sl_pips,
            slippage_pips=float(self.demo.dry_run_slippage_pips),
        )
        # Book on wall-clock ``now`` so day roll / kill-switch stay on the current Israel day.
        self._register_virtual_close(
            now=now,
            exit_price=exit_price,
            reason=reason,
            r_mult=r_mult,
            balance=balance,
        )

    # ---------------------------------------------------------------- signals (backtest path)
    def _session_day_utc_bounds(self, now: pd.Timestamp, start_clock, end_clock) -> tuple[pd.Timestamp, pd.Timestamp]:
        day = now.tz_convert(self.israel).date()
        zone = get_zoneinfo(self._session.timezone or self._rb.timezone)
        start = pd.Timestamp(datetime.combine(day, start_clock), tz=zone).tz_convert("UTC")
        end = pd.Timestamp(datetime.combine(day, end_clock), tz=zone).tz_convert("UTC")
        return start, end

    def _in_london_window(self, now: pd.Timestamp) -> bool:
        open_at, close_at = self._session_day_utc_bounds(now, self._session.range_start, self._session.close_at)
        return open_at <= now <= close_at

    def _in_entry_window(self, now: pd.Timestamp) -> bool:
        """True during the session's entry clock window (Israel/session calendar day)."""
        start, end = self._session_day_utc_bounds(now, self._session.entry_start, self._session.entry_end)
        return start <= now <= end

    def _signal_age(self, signal: RangeBreakoutSignal, now: pd.Timestamp) -> pd.Timedelta:
        return pd.Timestamp(now) - pd.Timestamp(signal.signal_time)

    def _signal_is_stale(self, signal: RangeBreakoutSignal, now: pd.Timestamp) -> bool:
        """Stale when older than one entry-timeframe bar relative to ``now``."""
        max_age = timeframe_delta(self._rb.entry_timeframe)
        return self._signal_age(signal, now) > max_age

    def _track_session(self, now: pd.Timestamp) -> None:
        # Session boundaries are logged only (no Telegram).
        inside = self._in_london_window(now)
        if inside and not self._session_open:
            self._session_open = True
            self.log.write(now, "session_start", reason="London window open", dry_run=self.dry_run)
        elif not inside and self._session_open:
            self._session_open = False
            self.log.write(now, "session_end", reason="London window closed", dry_run=self.dry_run)

    def _evaluate_signal(self, m1: pd.DataFrame, now: pd.Timestamp) -> tuple[Optional[RangeBreakoutSignal], str]:
        day = now.tz_convert(self.israel).date()
        if day.weekday() not in set(self.cfg.session.trading_days):
            return None, "outside_window: not a trading weekday (Israel)"
        if not self._in_london_window(now):
            return None, "outside_window: outside London session"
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

    def _skip(self, now: pd.Timestamp, category: str, detail: str, **kwargs: Any) -> None:
        """Skipped signals are log-only (no Telegram)."""
        reason = f"{category}: {detail}" if detail else category
        self.log.write(now, "skipped_signal", reason=reason, dry_run=self.dry_run, **kwargs)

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

    def _force_flat_if_needed(
        self,
        now: pd.Timestamp,
        positions: list[Position],
        balance: float,
        m1: Optional[pd.DataFrame] = None,
    ) -> None:
        day = now.tz_convert(self.israel).date()
        zone = get_zoneinfo(self._session.timezone or self._rb.timezone)
        close_at = pd.Timestamp(datetime.combine(day, self._session.close_at), tz=zone).tz_convert("UTC")
        if self.dry_run:
            # Paper position: flatten at last bid/ask; never touch the broker.
            if not self.state.open_ticket:
                return
            # Close at London end, or on restart outside the window with a leftover virtual.
            if now < close_at and self._in_london_window(now):
                return
            # Prefer SL/TP from closed M5 since entry before market flatten (restart / session end).
            if m1 is not None and not m1.empty:
                self._resolve_virtual_on_m5(now, m1, balance)
            if not self.state.open_ticket:
                return
            spread_pips, bid, ask = self._spread_pips()
            direction = self.state.open_direction or "long"
            exit_price = float(bid if direction == "long" else ask)
            if exit_price <= _EPS:
                if m1 is not None and not m1.empty:
                    exit_price = float(m1["close"].iloc[-1])
                else:
                    logger.error("demo-run paper session_close: no valid tick/M1 price; leaving virtual open")
                    return
            risk_usd = float(self.state.open_risk_usd)
            if risk_usd <= _EPS:
                risk_usd = float(self.state.ticket_risk_usd.get(str(self.state.open_ticket), 0.0) or 0.0)
            try:
                spec = self.broker.symbol_spec(self.symbol)
            except BrokerError:
                spec = SymbolSpec(0.01, 0.01, 100.0, self.cfg.broker.pip_value_fallback_usd_per_lot)
            pnl = self._pnl_usd(direction, float(self.state.open_entry), exit_price, float(self.state.open_lot), spec)
            sl_pips = sl_pips_from_fill(
                direction, float(self.state.open_entry), float(self.state.open_sl), self.cfg.instrument.pip_size
            )
            # Bid/ask exit already embeds spread; only subtract configurable slippage here.
            slip = float(self.demo.dry_run_slippage_pips)
            friction = (slip / sl_pips) if sl_pips > _EPS else 0.0
            r_mult = (pnl / risk_usd if risk_usd > _EPS else 0.0) - friction
            self._log(
                now,
                "force_close",
                reason="session_close",
                direction=direction,
                price=exit_price,
                lot=float(self.state.open_lot),
                ticket=int(self.state.open_ticket),
                r_multiple=r_mult,
                balance=balance,
                dry_run=True,
                spread_pips=spread_pips,
            )
            self._register_virtual_close(
                now=now,
                exit_price=exit_price,
                reason="manual",
                r_mult=r_mult,
                balance=balance,
            )
            return
        if now < close_at:
            return
        for pos in positions:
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
            risk_usd = self._risk_usd_for_close(closed)
            r_mult = pnl / risk_usd if risk_usd > _EPS else 0.0
            self._log(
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
        planned = float(signal.entry)
        news = self._news_label(now)
        if spread_pips > self.demo.max_spread_pips + _EPS:
            self._skip(
                now,
                "spread",
                f"attempt {attempt}: {spread_pips:.2f} > max {self.demo.max_spread_pips:g}",
                direction=signal.direction,
                spread_pips=spread_pips,
                spread_at_entry=spread_pips,
                sl=signal.sl,
                tp=signal.tp,
                planned_entry=planned,
                balance=balance,
                news_label=news,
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
                planned_entry=planned,
                balance=balance,
                dry_run=self.dry_run,
            )
            return True, "bad_sl"  # no point retrying — log only
        ok, lot, risk_usd, size_reason = compute_demo_lot(balance, sl_pips, spec, self._limit_risk_pct())
        if not ok:
            self.log.write(
                now,
                "order_attempt",
                reason=f"attempt {attempt}: {size_reason}",
                direction=signal.direction,
                price=expected_fill,
                sl=signal.sl,
                planned_entry=planned,
                balance=balance,
                dry_run=self.dry_run,
            )
            return True, "sizing"  # log only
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
            planned_entry=planned,
            spread_at_entry=spread_pips,
            balance=balance,
            dry_run=self.dry_run,
            news_label=news,
        )
        if self.dry_run:
            # Paper fill: persist a virtual position (no broker order). Live path unchanged below.
            ticket = self._alloc_virtual_ticket()
            fill_price = float(expected_fill)
            slip = slippage_pips(signal.direction, planned, fill_price, self.cfg.instrument.pip_size)
            actual_sl_pips = sl_pips_from_fill(signal.direction, fill_price, signal.sl, self.cfg.instrument.pip_size)
            actual_risk = lot * actual_sl_pips * spec.pip_value_per_lot if actual_sl_pips > _EPS else risk_usd
            rr = float(getattr(signal, "rr", 0.0) or 0.0)
            self.log.write(
                now,
                "order_dry_run",
                reason=f"attempt {attempt}: dry-run paper open ticket={ticket}",
                direction=signal.direction,
                price=fill_price,
                spread_pips=spread_pips,
                sl=signal.sl,
                tp=signal.tp,
                lot=lot,
                ticket=ticket,
                planned_entry=planned,
                fill_price=fill_price,
                slip_pips=slip,
                spread_at_entry=spread_pips,
                balance=balance,
                dry_run=True,
                news_label=news,
            )
            self.state.open_ticket = ticket
            self.state.open_risk_usd = float(actual_risk)
            self.state.open_entry = fill_price
            self.state.open_sl = float(signal.sl)
            self.state.open_tp = float(signal.tp)
            self.state.open_direction = signal.direction
            self.state.open_lot = float(lot)
            self.state.open_time = now.isoformat()
            self.state.open_rr = rr
            tkey = str(ticket)
            self.state.ticket_risk_usd[tkey] = float(actual_risk)
            self.state.ticket_meta[tkey] = {
                "entry": float(fill_price),
                "sl": float(signal.sl),
                "tp": float(signal.tp),
                "lot": float(lot),
                "direction": signal.direction,
                "time": now.isoformat(),
                "rr": rr,
                "virtual": True,
            }
            self._save_state()
            self._notify(
                msg_entry(
                    direction=signal.direction,
                    symbol=self.symbol,
                    price=fill_price,
                    sl=float(signal.sl),
                    tp=float(signal.tp),
                    lot=lot,
                    risk_usd=actual_risk,
                    risk_r=1.0,
                    rr=rr,
                    when=now.to_pydatetime(),
                )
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
                planned_entry=planned,
                spread_at_entry=spread_pips,
                balance=balance,
                dry_run=False,
            )
            # Rejects are log-only; permanent give-up notifies once from _maybe_enter.
            return False, "reject"
        fill_price, fill_volume, partial, fill_note = self._verify_fill(result, lot, signal.direction)
        slip = slippage_pips(signal.direction, planned, fill_price, self.cfg.instrument.pip_size)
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
            planned_entry=planned,
            fill_price=fill_price,
            slip_pips=slip,
            spread_at_entry=spread_pips,
            balance=balance,
            dry_run=False,
            news_label=news,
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
            planned_entry=planned,
            fill_price=fill_price,
            slip_pips=slip,
            spread_at_entry=spread_pips,
            balance=balance,
            dry_run=False,
            news_label=news,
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
                planned_entry=planned,
                fill_price=fill_price,
                slip_pips=slip,
                spread_at_entry=spread_pips,
                balance=balance,
                dry_run=False,
                news_label=news,
            )
        self.state.open_ticket = result.ticket
        self.state.open_risk_usd = actual_risk
        self.state.open_entry = fill_price
        self.state.open_sl = signal.sl
        self.state.open_tp = float(signal.tp)
        self.state.open_direction = signal.direction
        self.state.open_lot = fill_volume
        self.state.open_time = now.isoformat()
        self.state.open_rr = float(getattr(signal, "rr", 0.0) or 0.0)
        tkey = str(result.ticket)
        self.state.ticket_risk_usd[tkey] = float(actual_risk)
        self.state.ticket_meta[tkey] = {
            "entry": float(fill_price),
            "sl": float(signal.sl),
            "tp": float(signal.tp),
            "lot": float(fill_volume),
            "direction": signal.direction,
            "time": now.isoformat(),
            "rr": float(getattr(signal, "rr", 0.0) or 0.0),
        }
        self._save_state()
        self._notify(
            msg_entry(
                direction=signal.direction,
                symbol=self.symbol,
                price=fill_price,
                sl=float(signal.sl),
                tp=float(signal.tp),
                lot=fill_volume,
                risk_usd=actual_risk,
                risk_r=1.0,
                rr=float(getattr(signal, "rr", 0.0) or 0.0),
                when=now.to_pydatetime(),
            )
        )
        return True, "filled"

    def _maybe_enter(self, now: pd.Timestamp, m1: pd.DataFrame, balance: float, spec: SymbolSpec) -> None:
        blocked = self._day_blocked()
        if blocked:
            self._skip(now, "kill-switch", blocked, balance=balance)
            return
        if self._open_positions():
            self.log.write(now, "no_entry", reason="position already open (magic)", balance=balance, dry_run=self.dry_run)
            return
        signal, reason = self._evaluate_signal(m1, now)
        if signal is not None:
            key = signal_key(signal)
            # Processed-signal registry: handled or skipped once — never re-log stale/lock/m5 spam.
            if key in self.state.traded_signal_keys:
                return
        # Dry-run audit: one line per newly closed entry bar while inside the entry window.
        if self.dry_run and self._in_entry_window(now):
            if signal is None:
                self.log.write(now, "m5_check", reason="checked, no signal", balance=balance, dry_run=True)
            else:
                self.log.write(
                    now,
                    "m5_check",
                    reason=(
                        f"signal {signal.direction} entry={signal.entry:.5f} "
                        f"sl={signal.sl:.5f} tp={signal.tp:.5f} "
                        f"signal_time={signal.signal_time.isoformat()}"
                    ),
                    direction=signal.direction,
                    price=float(signal.entry),
                    planned_entry=float(signal.entry),
                    sl=signal.sl,
                    tp=signal.tp,
                    balance=balance,
                    dry_run=True,
                )
        if signal is None:
            if reason.startswith("outside_window"):
                self._skip(now, "outside_window", reason.split(":", 1)[-1].strip(), balance=balance)
            else:
                self.log.write(now, "no_signal", reason=reason, balance=balance, dry_run=self.dry_run)
            return
        key = signal_key(signal)
        if self._signal_is_stale(signal, now):
            age = self._signal_age(signal, now)
            max_age = timeframe_delta(self._rb.entry_timeframe)
            self._skip(
                now,
                "stale signal",
                f"age={age.total_seconds():.0f}s (max {max_age.total_seconds():.0f}s)",
                direction=signal.direction,
                price=float(signal.entry),
                planned_entry=float(signal.entry),
                sl=signal.sl,
                tp=signal.tp,
                balance=balance,
            )
            self._mark_signal_processed(key)
            self._save_state()
            return
        news = self._news_label(now)
        self.log.write(
            now,
            "signal",
            reason="london range-breakout",
            direction=signal.direction,
            price=signal.entry,
            planned_entry=float(signal.entry),
            sl=signal.sl,
            tp=signal.tp,
            balance=balance,
            dry_run=self.dry_run,
            news_label=news,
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
                self._mark_signal_processed(key)
                self.state.trades += 1
                max_trades = self._limit_max_trades()
                if self.state.trades >= max_trades and not self.state.ended_reason:
                    self.state.ended_reason = f"{self.state.trades} trades today (max {max_trades})"
                    self._notify(
                        msg_kill_switch(
                            reason=f"{max_trades} сделок за день",
                            when=now.to_pydatetime(),
                        )
                    )
                self._save_state()
                return
            if done:
                # Permanent failure (sizing / bad SL) — mark acted; Telegram once.
                self._mark_signal_processed(key)
                self._notify(
                    msg_order_not_placed(reason=f"отказ: {status}", when=now.to_pydatetime())
                )
                self._save_state()
                return
            if attempt < max_attempts:
                time.sleep(ORDER_RETRY_SLEEP_S)
        # Retries exhausted without a fill — leave signal unmarked so a later entry bar can re-evaluate;
        # this entry-timeframe bar's gate is still advanced by the caller.
        self.log.write(now, "order_give_up", reason=f"rejected after {max_attempts} attempts", dry_run=self.dry_run)
        self._notify(
            msg_order_not_placed(
                reason=f"отклонён после {max_attempts} попыток",
                when=now.to_pydatetime(),
            )
        )

    def _heartbeat(self, now: pd.Timestamp, balance: float, positions: list[Position]) -> None:
        period = self.demo.heartbeat_minutes * 60.0
        if time.monotonic() - self._last_heartbeat < period:
            return
        self._last_heartbeat = time.monotonic()
        israel = now.tz_convert(self.israel)
        connected = bool(self.broker.is_connected())
        logger.info(
            "HEARTBEAT %s UTC / %s Israel | demo-run preset=%s dry_run=%s mt5=%s balance=%.2f open=%d trades_today=%d "
            "realized_R=%+.2f halt=%s",
            now.strftime("%Y-%m-%d %H:%M"),
            israel.strftime("%Y-%m-%d %H:%M"),
            self.preset_name,
            self.dry_run,
            "connected" if connected else "disconnected",
            balance,
            len(positions),
            self.state.trades,
            self.state.realized_r,
            self.state.ended_reason or "off",
        )

    def _check_disconnect_alert(self, connected: bool) -> None:
        if connected:
            self._disconnect_since = None
            self._disconnect_alerted = False
            return
        if self._disconnect_since is None:
            self._disconnect_since = time.monotonic()
            return
        elapsed_min = (time.monotonic() - self._disconnect_since) / 60.0
        if elapsed_min >= float(self.demo.disconnect_alert_minutes) and not self._disconnect_alerted:
            self._disconnect_alerted = True
            self._notify(
                msg_mt5_disconnect(minutes=float(self.demo.disconnect_alert_minutes))
            )

    def _connect(self) -> None:
        self.broker.connect()
        ensure_demo_account(self.broker)

    def _handle_disconnect(self, exc: Exception) -> None:
        logger.error("CONNECTION LOST: %s — no new entries; retrying in %.0fs", exc, self._reconnect_delay)
        # Telegram only after disconnect_alert_minutes (see _check_disconnect_alert).
        if self._disconnect_since is None:
            self._disconnect_since = time.monotonic()
        self._check_disconnect_alert(False)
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
        try:
            self.lock.acquire()
        except DemoRunLockError as exc:
            self._notify(msg_error(reason=f"lock: {exc}"))
            raise
        self._load_state()
        self._running = True
        crashed = False
        logger.info(
            "demo-run starting preset=%s magic=%s dry_run=%s (DEMO accounts only)",
            self.preset_name,
            self.magic,
            self.dry_run,
        )
        self._notify(
            msg_bot_start(
                preset=self.preset_name,
                magic=self.magic,
                mode=self._mode_label(),
                risk_pct=float(self._limit_risk_pct()),
            )
        )
        try:
            while self._running:
                try:
                    if not self.broker.is_connected():
                        was_down = self._disconnect_since is not None
                        self._connect()
                        self._reconnect_delay = float(self.cfg.engine.reconnect.initial_delay_seconds)
                        self._disconnect_since = None
                        self._disconnect_alerted = False
                        logger.info("CONNECTION RESTORED (account DEMO)")
                        if was_down:
                            self._notify(msg_mt5_reconnect())
                    ensure_demo_account(self.broker)
                    now = self.broker.now()
                    info = self.broker.account_info()
                    self._roll_day(now, info.balance)
                    self._track_session(now)
                    self._sync_closes(now, info.balance)
                    m1 = self.broker.get_m1_candles(self.symbol, self.demo.m1_lookback_bars)
                    positions = self._open_positions()
                    # Fetch M1 first so paper session-flat can resolve SL/TP before market close.
                    self._force_flat_if_needed(now, positions, info.balance, m1=m1)
                    positions = self._open_positions()
                    self._heartbeat(now, info.balance, positions)
                    # Disconnect alert is independent of heartbeat (2 min vs 5 min).
                    self._check_disconnect_alert(bool(self.broker.is_connected()))

                    if m1.empty or len(m1) < 100:
                        self.log.write(now, "no_signal", reason="missing M1 candles", balance=info.balance, dry_run=self.dry_run)
                        time.sleep(self.demo.poll_interval_seconds)
                        continue
                    # Evaluate on each newly closed entry-timeframe bar (M5), matching the backtest.
                    entry_tf = self._rb.entry_timeframe
                    entry_bars = resample_ohlcv(m1, entry_tf)
                    if entry_bars.empty:
                        time.sleep(self.demo.poll_interval_seconds)
                        continue
                    last_open = entry_bars.index[-1]
                    last_close = last_open + timeframe_delta(entry_tf)
                    last_key = str(last_close.value)
                    if last_key != self.state.last_entry_bar_close and last_close <= now:
                        # Paper path: resolve virtual SL/TP on this closed M5 before new entries.
                        if self.dry_run and self.state.open_ticket:
                            self._resolve_virtual_on_m5(now, m1, info.balance)
                            positions = self._open_positions()
                        if not positions:
                            spec = self.broker.symbol_spec(self.symbol)
                            self._maybe_enter(now, m1, info.balance, spec)
                        else:
                            self.log.write(now, "no_entry", reason="open position — skip new signal", dry_run=self.dry_run)
                        # Advance the entry-bar gate only after attempts for this bar finish.
                        self.state.last_entry_bar_close = last_key
                        self._save_state()
                    time.sleep(self.demo.poll_interval_seconds)
                except NotDemoAccountError:
                    raise
                except BrokerConnectionError as exc:
                    self._handle_disconnect(exc)
                except BrokerError as exc:
                    logger.exception("broker error: %s", exc)
                    self._notify(msg_error(reason=str(exc)))
                    time.sleep(self.demo.poll_interval_seconds)
                except KeyboardInterrupt:
                    logger.info("demo-run stopped by user")
                    self._running = False
        except Exception as exc:
            crashed = True
            logger.exception("demo-run crashed: %s", exc)
            self._notify(msg_error(reason=f"CRASH {type(exc).__name__}: {exc}"))
            raise
        finally:
            try:
                now = self.broker.now() if self.broker.is_connected() else pd.Timestamp.now(tz="UTC")
                bal = self.broker.account_info().balance if self.broker.is_connected() else 0.0
                if self.state.day:
                    self.log.write_daily_summary(self.state.day, self.state, bal)
                    if not crashed:
                        self._notify(self._eod_message(self.state.day, bal, now))
            except Exception:  # noqa: BLE001
                pass
            self._notify(
                msg_bot_stop(
                    preset=self.preset_name,
                    magic=self.magic,
                    mode=self._mode_label() + (" · crash" if crashed else ""),
                    risk_pct=float(self._limit_risk_pct()),
                )
            )
            try:
                self._tg.close()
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
    "slippage_pips",
    "sl_pips_from_fill",
    "virtual_m5_exit",
    "virtual_r_multiple",
    "_fmt_opt",
    "_pid_is_alive",
]
