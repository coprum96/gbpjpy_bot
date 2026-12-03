"""Risk manager: position sizing and the hard daily limits.

Hard rules (no other module can override a refusal):

* entry only if the checklist is 10/10,
* risk ``risk_per_trade_pct`` of the balance per trade; the lot is rounded **down**
  to the volume step; never above ``small_account.max_lot`` while the balance is
  below ``small_account.balance_threshold_usd``,
* if the computed lot is below the broker minimum: ``skip`` or (default) trade the
  minimum lot only if the real risk at that lot is ``<= min_lot_max_risk_pct``,
* at most ``max_trades_per_day`` entries per day,
* the day ends after ``max_consecutive_stops`` stopped trades in a row, or when the
  day's realised P&L reaches ``-daily_loss_limit_pct`` of the day's starting balance,
* at most ``max_open_positions`` open positions.

"Day" is the calendar day in ``risk.day_boundary_timezone``.  The same manager
instance is shared by all entry windows, so the limits apply across windows.
The pip value always comes from the caller (``symbol_info`` in MT5 mode, the
configured fallback only in CSV mode); this module never assumes one.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd

from gbpjpy_bot.config import RiskCfg
from gbpjpy_bot.timeutils import get_zoneinfo

logger = logging.getLogger("gbpjpy_bot.risk")

TradeOutcome = Literal["win", "loss", "be"]
_STEP_EPS = 1e-9
_PCT = 100.0


@dataclass(frozen=True)
class SymbolSpec:
    """Instrument volume limits and money value of a pip.

    Attributes:
        volume_min: smallest lot.
        volume_step: lot increment.
        volume_max: largest lot.
        pip_value_per_lot: account currency (USD) per pip for 1.0 lot.
    """

    volume_min: float
    volume_step: float
    volume_max: float
    pip_value_per_lot: float


@dataclass(frozen=True)
class SizingResult:
    """Outcome of :func:`compute_lot`."""

    allowed: bool
    lot: float
    risk_usd: float
    risk_pct: float
    reason: str


@dataclass(frozen=True)
class RiskDecision:
    """Outcome of :meth:`RiskManager.evaluate_entry`."""

    allowed: bool
    lot: float
    risk_usd: float
    risk_pct: float
    reason: str


@dataclass
class DayState:
    """Mutable counters of the current day."""

    day: str = ""
    start_balance: float = 0.0
    trades: int = 0
    consecutive_stops: int = 0
    realized_pnl: float = 0.0
    ended_reason: str = ""


def _round_down(value: float, step: float) -> float:
    steps = math.floor(value / step + _STEP_EPS)
    decimals = max(0, -int(math.floor(math.log10(step) + _STEP_EPS)))
    return round(steps * step, decimals + 2)


def compute_lot(cfg: RiskCfg, balance: float, sl_pips: float, spec: SymbolSpec) -> SizingResult:
    """Lot size for ``risk_per_trade_pct`` of ``balance`` with a stop ``sl_pips`` away.

    Args:
        cfg: ``risk`` settings.
        balance: account balance (USD).
        sl_pips: stop distance in pips (> 0).
        spec: volume limits and pip value.
    """
    if sl_pips <= 0 or spec.pip_value_per_lot <= 0 or balance <= 0:
        return SizingResult(False, 0.0, 0.0, 0.0, f"invalid sizing input (balance {balance}, SL {sl_pips} pips)")
    loss_per_lot = sl_pips * spec.pip_value_per_lot
    budget = balance * cfg.risk_per_trade_pct / _PCT
    lot = _round_down(budget / loss_per_lot, spec.volume_step)
    notes: list[str] = []

    small = cfg.small_account
    if balance < small.balance_threshold_usd and lot > small.max_lot:
        lot = _round_down(small.max_lot, spec.volume_step)
        notes.append(f"capped at {small.max_lot} lot (balance < {small.balance_threshold_usd:g} USD)")
    lot = min(lot, spec.volume_max)

    if lot < spec.volume_min - _STEP_EPS:
        min_risk = spec.volume_min * loss_per_lot
        min_pct = min_risk / balance * _PCT
        if cfg.below_min_volume_action == "skip":
            return SizingResult(
                False, 0.0, 0.0, 0.0, f"computed lot {budget / loss_per_lot:.4f} < minimum {spec.volume_min}; action=skip"
            )
        if min_pct > cfg.min_lot_max_risk_pct + _STEP_EPS:
            return SizingResult(
                False,
                0.0,
                min_risk,
                min_pct,
                f"minimum lot {spec.volume_min} would risk {min_pct:.2f}% (> {cfg.min_lot_max_risk_pct:g}%) - skipped",
            )
        reason = f"minimum lot {spec.volume_min} used: real risk {min_pct:.2f}% <= {cfg.min_lot_max_risk_pct:g}%"
        return SizingResult(True, spec.volume_min, min_risk, min_pct, reason)

    risk_usd = lot * loss_per_lot
    risk_pct = risk_usd / balance * _PCT
    detail = f"lot {lot} risks {risk_usd:.2f} USD ({risk_pct:.2f}%)"
    return SizingResult(True, lot, risk_usd, risk_pct, "; ".join([detail] + notes))


@dataclass
class RiskManager:
    """Stateful guard shared by all entry windows."""

    cfg: RiskCfg
    state: DayState = field(default_factory=DayState)
    open_positions: int = 0

    # ----------------------------------------------------------------- days
    def _day_key(self, now: pd.Timestamp) -> str:
        return pd.Timestamp(now).tz_convert(get_zoneinfo(self.cfg.day_boundary_timezone)).date().isoformat()

    def roll_day(self, now: pd.Timestamp, balance: float) -> bool:
        """Start a fresh day if the calendar day (in the boundary time zone) changed.

        Returns:
            ``True`` if a new day started.
        """
        key = self._day_key(now)
        if self.state.day == key:
            return False
        self.state = DayState(day=key, start_balance=balance)
        logger.info("risk: new day %s, start balance %.2f", key, balance)
        return True

    # ------------------------------------------------------------- decisions
    def evaluate_entry(
        self,
        *,
        now: pd.Timestamp,
        balance: float,
        checklist_passed: bool,
        sl_pips: Optional[float],
        spec: SymbolSpec,
    ) -> RiskDecision:
        """May a new position be opened now, and with which lot?

        Args:
            now: decision instant (tz-aware).
            balance: current balance (USD).
            checklist_passed: whether the checklist is 10/10.
            sl_pips: planned stop distance in pips.
            spec: volume limits and pip value (from ``symbol_info`` / the CSV-mode fallback).
        """
        self.roll_day(now, balance)
        st = self.state
        if not checklist_passed:
            return self._refuse("checklist is not 10/10")
        if st.ended_reason:
            return self._refuse(f"trading day ended: {st.ended_reason}")
        if self.open_positions >= self.cfg.max_open_positions:
            return self._refuse(f"{self.open_positions} position(s) already open (max {self.cfg.max_open_positions})")
        if st.trades >= self.cfg.max_trades_per_day:
            return self._refuse(f"{st.trades} trades today (max {self.cfg.max_trades_per_day})")
        limit_usd = st.start_balance * self.cfg.daily_loss_limit_pct / _PCT
        if st.realized_pnl < 0 and -st.realized_pnl >= limit_usd - _STEP_EPS:
            return self._refuse(f"daily loss {st.realized_pnl:.2f} USD reached the -{self.cfg.daily_loss_limit_pct:g}% limit")
        if sl_pips is None:
            return self._refuse("no stop-loss distance")
        sizing = compute_lot(self.cfg, balance, sl_pips, spec)
        if not sizing.allowed:
            return self._refuse(sizing.reason)
        return RiskDecision(True, sizing.lot, sizing.risk_usd, sizing.risk_pct, sizing.reason)

    @staticmethod
    def _refuse(reason: str) -> RiskDecision:
        logger.info("risk: entry refused - %s", reason)
        return RiskDecision(False, 0.0, 0.0, 0.0, reason)

    # ----------------------------------------------------------- bookkeeping
    def register_entry(self, now: pd.Timestamp, balance: float) -> None:
        """Record that a position was opened."""
        self.roll_day(now, balance)
        self.state.trades += 1
        self.open_positions += 1

    def register_exit(self, now: pd.Timestamp, balance_before: float, pnl_usd: float, outcome: TradeOutcome) -> None:
        """Record a closed position and apply the day-ending rules.

        Args:
            now: close time.
            balance_before: balance before the P&L is booked (used only if a new day started).
            pnl_usd: realised profit/loss of the trade.
            outcome: ``"loss"`` = stop-loss hit at a loss (a stopped trade), ``"be"`` =
                closed at breakeven, ``"win"`` = profitable exit.
        """
        self.roll_day(now, balance_before)
        st = self.state
        self.open_positions = max(0, self.open_positions - 1)
        st.realized_pnl += pnl_usd
        stopped = outcome == "loss" or (outcome == "be" and self.cfg.count_breakeven_exit_as_stop)
        st.consecutive_stops = st.consecutive_stops + 1 if stopped else 0
        if not st.ended_reason:
            if st.consecutive_stops >= self.cfg.max_consecutive_stops:
                st.ended_reason = f"{st.consecutive_stops} stopped trades in a row"
            elif st.realized_pnl < 0 and -st.realized_pnl >= st.start_balance * self.cfg.daily_loss_limit_pct / _PCT - _STEP_EPS:
                st.ended_reason = f"daily loss {st.realized_pnl:.2f} USD reached -{self.cfg.daily_loss_limit_pct:g}%"
            if st.ended_reason:
                logger.warning("risk: day %s ended - %s", st.day, st.ended_reason)

    # ----------------------------------------------------------- persistence
    def save(self, path: Path, extra: Optional[dict[str, Any]] = None) -> None:
        """Write the state (and engine ``extra`` data) to ``path`` atomically (temp file + rename)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"state": asdict(self.state), "open_positions": self.open_positions}
        if extra:
            payload["extra"] = extra
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temp, path)

    def load(self, path: Path) -> dict[str, Any]:
        """Restore the state from ``path`` if it exists.

        Returns:
            The ``extra`` data stored by :meth:`save` (``{}`` if none, the file is missing, or it is
            unreadable - a corrupt file is ignored with a warning and the counters start fresh).
        """
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            state = DayState(**payload["state"])
            open_positions = int(payload["open_positions"])
            extra = payload.get("extra", {})
            if not isinstance(extra, dict):
                raise TypeError("extra must be an object")
        except (ValueError, KeyError, TypeError):
            logger.warning("risk: state file %s is unreadable; starting with a fresh state", path.name)
            return {}
        self.state = state
        self.open_positions = open_positions
        return extra


def day_of(now: pd.Timestamp, tz_name: str) -> date:
    """Calendar day of ``now`` in ``tz_name``."""
    return pd.Timestamp(now).tz_convert(get_zoneinfo(tz_name)).date()
