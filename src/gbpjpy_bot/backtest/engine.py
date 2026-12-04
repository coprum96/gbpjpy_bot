"""Backtest engine.

Two phases keep parameter sweeps fast:

1. :func:`collect_candidates` walks every M1 candle that is a qualifying engulfing
   candle (in either direction), builds the full analysis context once and keeps
   the instants where checks 1-6 and 10 pass.  Those checks do not depend on any
   swept parameter (``min_rr``, ``max_sl_pips``, breakeven, session mode).
2. :func:`run_variant` replays the kept instants for one parameter set: it
   re-evaluates the checklist (checks 7-9 now use the variant), asks the shared
   :class:`~gbpjpy_bot.risk.manager.RiskManager`, simulates the order and books the
   result.

Decision model: like the live bot, the checklist is evaluated every minute while an
engulfing candle is still a valid trigger (age 0 .. ``valid_candles - 1`` candles).  The
first instant where all 10 checks pass **and the trigger level has not been broken yet**
places the stop order at the engulfing candle's extreme; it stays valid until the trigger
expires and is then simulated candle by candle.  Only one order / position at a time.
Consequence: if price already broke the level before the M5 confirmation arrived, the
setup is a missed entry here (``replay-at`` still reports such a setup as "would enter"
but flags it).  Trades still open when the data ends are excluded.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from gbpjpy_bot.config import Config, apply_overrides
from gbpjpy_bot.backtest.simulator import MarketArrays, simulate_order
from gbpjpy_bot.journal.writer import Journal
from gbpjpy_bot.models import Trade
from gbpjpy_bot.risk.manager import RiskManager, SymbolSpec
from gbpjpy_bot.strategy.checklist import ChecklistReport, evaluate_checklist
from gbpjpy_bot.strategy.context import SetupContext, build_context
from gbpjpy_bot.strategy.m1_trigger import M1Trigger, engulfing_flags
from gbpjpy_bot.strategy.news import NewsCalendar
from gbpjpy_bot.strategy.session import OUTSIDE_WINDOWS, check_session, window_label
from gbpjpy_bot.data.history import HistoryCache
from gbpjpy_bot.timeutils import get_zoneinfo, timeframe_delta

logger = logging.getLogger("gbpjpy_bot.backtest")

PARAM_CHECKS = frozenset({7, 8, 9})
"""Checklist items that depend on swept parameters (SL limit, min R:R, spread/session)."""

_PROGRESS_EVERY = 2000


@dataclass(frozen=True)
class Candidate:
    """A decision instant where every check except 7-9 passed."""

    as_of: pd.Timestamp
    engulf_index: int
    age: int  # M1 candles formed since the engulfing candle closed
    ctx: SetupContext


@dataclass(frozen=True)
class CandidateSet:
    """Output of :func:`collect_candidates`."""

    candidates: tuple[Candidate, ...]
    engulfing_instants: int
    evaluated: int
    start: pd.Timestamp
    end: pd.Timestamp
    rejected: tuple[dict[str, object], ...] = ()
    """Flat checklist rows of real trigger instants rejected by checks 1-6 / 10 (only if ``keep_rejected``)."""


@dataclass(frozen=True)
class InstantRecord:
    """What happened to one decision instant in :func:`collect_candidates` (observation only, for the funnel report).

    Attributes:
        as_of: decision instant (UTC).
        engulf_index: row of the engulfing candle this instant belongs to.
        age: M1 candles formed since that candle closed.
        spread_pips: spread of the last closed candle in pips.
        spread_over: the spread is above ``spread.max_pips`` (engine pre-filter).
        block_reason: reason of the hard session blocks (non-trading day, Friday cut-off, rollover); ``""`` if none.
        history_error: no analysis context could be built (no closed candle before the instant).
        trigger_state: ``"current"`` (this candle is the live, unbroken trigger), ``"none"`` (no trigger in the trade
            direction), ``"other_candle"`` (another engulfing candle is the trigger), ``"broken"`` (the entry level was
            already traded) or ``""`` (not evaluated).
        report: the 10-point report (``None`` when ``history_error``).
        kept: the instant became a :class:`Candidate`.
    """

    as_of: pd.Timestamp
    engulf_index: int
    age: int
    spread_pips: float
    spread_over: bool
    block_reason: str
    history_error: bool
    trigger_state: str
    report: Optional[ChecklistReport]
    kept: bool


@dataclass(frozen=True)
class DecisionEvent:
    """What :func:`run_variant` did with one candidate (observation only, for the funnel report).

    Attributes:
        candidate: the replayed candidate.
        outcome: ``busy`` | ``checklist_failed`` | ``risk_refused`` | ``unfilled`` | ``open_at_end`` | ``trade``.
        report: checklist of this variant (``None`` for a busy candidate when no observer needs it).
        detail: exact reason text (risk refusals) or ``""``.
        sizing_sl_pips: stop distance used for lot sizing (``None`` before sizing).
        busy_would_pass: for ``busy`` - whether checks 7-9 would have passed.
        busy_until: for ``busy`` - when the open position / pending order ends.
        trade: the booked trade for ``trade``.
    """

    candidate: Candidate
    outcome: str
    report: Optional[ChecklistReport] = None
    detail: str = ""
    sizing_sl_pips: Optional[float] = None
    busy_would_pass: Optional[bool] = None
    busy_until: Optional[pd.Timestamp] = None
    trade: Optional[Trade] = None


def trigger_state(trigger: Optional[M1Trigger], engulf_time: pd.Timestamp) -> str:
    """Classify the trigger of a decision instant relative to the engulfing candle being walked."""
    if trigger is None or not trigger.found:
        return "none"
    if trigger.candle_time != engulf_time:
        return "other_candle"
    if trigger.triggered:
        return "broken"
    return "current"


@dataclass
class BacktestResult:
    """Trades and bookkeeping of one parameter set."""

    label: str
    params: dict[str, object]
    initial_balance: float
    final_balance: float
    trades: list[Trade] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)
    refusals: dict[str, int] = field(default_factory=dict)
    day_ends: list[tuple[str, str]] = field(default_factory=list)
    """``(day, reason)`` for every day the risk manager ended (2 stops in a row / daily loss limit)."""


def trade_money(
    lot: float, pnl_pips: float, sl_pips: float, pip_value_per_lot: float, commission_usd_per_lot: float
) -> tuple[float, float, float]:
    """Money result of one trade and its R multiple.

    ``pnl_usd`` = lot x (pips x pip value - round-turn commission per lot);
    ``risk_usd`` = lot x the stop distance actually taken (fill price to stop, spread included) x pip value;
    ``R`` = ``pnl_usd / risk_usd`` (0 when the risk is 0).  Commission therefore lowers R but is not part of the risk.

    Returns:
        ``(pnl_usd, risk_usd, r_multiple)``.
    """
    pnl_usd = lot * (pnl_pips * pip_value_per_lot - commission_usd_per_lot)
    risk_usd = lot * sl_pips * pip_value_per_lot
    return pnl_usd, risk_usd, (pnl_usd / risk_usd if risk_usd > 0 else 0.0)


def default_symbol_spec(cfg: Config) -> SymbolSpec:
    """Symbol limits for CSV mode: configured volume limits and the fallback pip value."""
    return SymbolSpec(
        volume_min=cfg.csv_data.volume_min,
        volume_step=cfg.csv_data.volume_step,
        volume_max=cfg.csv_data.volume_max,
        pip_value_per_lot=cfg.broker.pip_value_fallback_usd_per_lot,
    )


def collect_candidates(
    cfg: Config,
    m1: pd.DataFrame,
    news: Optional[NewsCalendar] = None,
    *,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    keep_rejected: bool = False,
    observer: Optional[Callable[[InstantRecord], None]] = None,
) -> CandidateSet:
    """Find decision instants whose checks 1-6 and 10 pass (see module docstring).

    Args:
        cfg: configuration (sweep parameters are irrelevant here).
        m1: M1 history.
        news: news calendar.
        start: first decision instant (UTC) to consider.
        end: last decision instant (UTC) to consider.
        progress: optional callback ``(done, total)``.
        keep_rejected: also keep the checklist rows of trigger instants that fail checks 1-6 / 10
            (for the signal journal; costs a little memory).
        observer: optional callback that receives an :class:`InstantRecord` for every decision instant.  With an
            observer the cheap pre-filters no longer skip the analysis (so the funnel can count what each rule
            rejects); the returned candidates are exactly the same.
    """
    pip = cfg.instrument.pip_size
    cache = HistoryCache(m1)
    flags = np.zeros(len(m1), dtype=bool)
    for side in ("long", "short"):
        flags |= engulfing_flags(m1, side, cfg.m1_trigger, pip_size=pip)  # type: ignore[arg-type]
    one_minute = timeframe_delta("M1")
    loosest_session = apply_overrides(cfg, session__mode="any_time").session
    indices = np.flatnonzero(flags)

    valid = cfg.m1_trigger.valid_candles
    kept: list[Candidate] = []
    rejected: list[dict[str, object]] = []
    selected = 0
    for done, i in enumerate(indices, start=1):
        for age in range(valid):
            if i + age + 1 >= len(m1):
                break  # no candle left that could fill the order
            as_of = m1.index[i + age] + one_minute
            if (start is not None and as_of < start) or (end is not None and as_of > end):
                continue
            selected += 1
            spread_points = float(m1["spread"].iloc[i + age])
            if spread_points > 0:
                spread_pips = spread_points * cfg.instrument.point_size / pip
            else:
                spread_pips = cfg.csv_data.simulated_spread_pips
            spread_over = spread_pips > cfg.spread.max_pips + 1e-6
            session = check_session(as_of, loosest_session)
            pre_failed = spread_over or not session.passed
            if pre_failed and observer is None:
                continue
            block_reason = "" if session.passed else session.reason
            try:
                ctx = build_context(cfg, m1, as_of, news=news, cache=cache)
            except ValueError:
                if observer is not None:
                    observer(InstantRecord(as_of, int(i), age, spread_pips, spread_over, block_reason, True, "", None, False))
                continue
            state = trigger_state(ctx.trigger, m1.index[i])
            if state != "current" and observer is None:
                continue  # another candle is the current trigger, or the entry level is already broken
            report = evaluate_checklist(ctx, log=False)
            live = not pre_failed and state == "current"
            is_kept = live and set(report.failed_numbers) <= PARAM_CHECKS
            if is_kept:
                kept.append(Candidate(as_of, int(i), age, ctx))
            elif keep_rejected and live:
                rejected.append(report.as_dict())
            if observer is not None:
                observer(InstantRecord(as_of, int(i), age, spread_pips, spread_over, block_reason, False, state, report, is_kept))
        if progress is not None and done % _PROGRESS_EVERY == 0:
            progress(done, len(indices))
    first = m1.index[0] if len(m1) else pd.Timestamp("1970-01-01", tz="UTC")
    last = m1.index[-1] if len(m1) else first
    kept.sort(key=lambda c: c.as_of)
    logger.info("backtest candidates: %d engulfing candles, %d instants evaluated, %d kept", len(indices), selected, len(kept))
    return CandidateSet(tuple(kept), len(indices), selected, start or first, end or last, tuple(rejected))


def variant_config(
    cfg: Config,
    *,
    mode: Optional[str] = None,
    min_rr: Optional[float] = None,
    max_sl_pips: Optional[float] = None,
    breakeven_trigger_r: Optional[float] = None,
    breakeven_off: bool = False,
) -> Config:
    """``cfg`` with swept parameters changed (``breakeven_off=True`` disables breakeven)."""
    changes: dict[str, object] = {}
    if mode is not None:
        changes["session__mode"] = mode
    if min_rr is not None:
        changes["take_profit__min_rr"] = min_rr
    if max_sl_pips is not None:
        changes["stop_loss__max_distance_pips"] = max_sl_pips
    if breakeven_off:
        changes["take_profit__breakeven__enabled"] = False
    elif breakeven_trigger_r is not None:
        changes["take_profit__breakeven__enabled"] = True
        changes["take_profit__breakeven__trigger_r"] = breakeven_trigger_r
    return apply_overrides(cfg, **changes)


def run_variant(
    cfg: Config,
    candidate_set: CandidateSet,
    arrays: MarketArrays,
    *,
    spec: Optional[SymbolSpec] = None,
    label: str = "",
    params: Optional[dict[str, object]] = None,
    journal: Optional[Journal] = None,
    observer: Optional[Callable[[DecisionEvent], None]] = None,
) -> BacktestResult:
    """Replay the candidates with ``cfg`` (its session/SL/R:R/breakeven settings) and a fresh risk manager.

    Args:
        cfg: variant configuration.
        candidate_set: output of :func:`collect_candidates`.
        arrays: market arrays of the same M1 frame.
        spec: symbol limits / pip value (default: CSV-mode values from the config).
        label / params: bookkeeping tags stored in the result.
        journal: if given, every evaluated signal (all 10 checks + action) and every trade is appended to it.
        observer: optional callback that receives a :class:`DecisionEvent` for every candidate (outcomes are not changed).
    """
    spec = spec or default_symbol_spec(cfg)
    pip = cfg.instrument.pip_size
    israel = get_zoneinfo(cfg.session.timezone)
    balance = cfg.backtest.initial_balance
    risk = RiskManager(cfg.risk)
    result = BacktestResult(label, dict(params or {}), balance, balance)
    counters = {
        "decisions": 0,
        "checklist_failed": 0,
        "busy": 0,
        "risk_refused": 0,
        "unfilled": 0,
        "open_at_end": 0,
        "trades": 0,
    }
    open_trade: Optional[Trade] = None
    busy_until: Optional[pd.Timestamp] = None
    valid = cfg.m1_trigger.valid_candles
    be_cfg = cfg.take_profit.breakeven

    def settle(trade: Trade) -> None:
        nonlocal balance
        before = balance
        balance += trade.pnl_usd
        had_ended = bool(risk.state.ended_reason)
        risk.register_exit(trade.exit_time, before, trade.pnl_usd, trade.outcome)  # type: ignore[arg-type]
        if risk.state.ended_reason and not had_ended:
            result.day_ends.append((risk.state.day, risk.state.ended_reason))

    for cand in candidate_set.candidates:
        now = cand.as_of
        if open_trade is not None and open_trade.exit_time <= now:
            settle(open_trade)
            open_trade = None
        if busy_until is not None and now < busy_until:
            counters["busy"] += 1
            if observer is not None:
                busy_report = evaluate_checklist(dataclasses.replace(cand.ctx, cfg=cfg), log=False)
                observer(DecisionEvent(cand, "busy", busy_report, busy_would_pass=busy_report.all_passed, busy_until=busy_until))
            continue
        counters["decisions"] += 1
        ctx = dataclasses.replace(cand.ctx, cfg=cfg)
        report = evaluate_checklist(ctx, log=False)
        if not report.all_passed:
            counters["checklist_failed"] += 1
            if observer is not None:
                observer(DecisionEvent(cand, "checklist_failed", report))
            if journal is not None:
                journal.log_signal(report, action="checklist_failed", reason="; ".join(f"#{i.number} {i.result.reason}" for i in report.failed_items))
            continue
        plan = ctx.plan
        assert plan is not None and plan.sl is not None and plan.tp is not None and plan.sl_pips is not None
        # A long pays the ask (level + spread) but exits on the bid, so its real stop distance is
        # wider than the plan's by the spread; size the lot on the real distance.
        sizing_sl_pips = plan.sl_pips + (ctx.spread_pips if plan.direction == "long" else 0.0)
        decision = risk.evaluate_entry(
            now=now, balance=balance, checklist_passed=True, sl_pips=sizing_sl_pips, spec=spec
        )
        if not decision.allowed:
            counters["risk_refused"] += 1
            if observer is not None:
                observer(DecisionEvent(cand, "risk_refused", report, decision.reason, sizing_sl_pips))
            key = decision.reason.split(" (")[0].split(":")[0][:60]
            result.refusals[key] = result.refusals.get(key, 0) + 1
            if journal is not None:
                journal.log_signal(report, action="risk_refused", reason=decision.reason)
            continue
        expiry = arrays.index[cand.engulf_index] + timeframe_delta("M1") * (valid + 1)
        sim = simulate_order(
            arrays,
            cand.engulf_index + cand.age + 1,
            plan.direction,
            plan.entry,
            plan.sl,
            plan.tp,
            valid_candles=valid - cand.age,
            breakeven=be_cfg,
            pip_size=pip,
        )
        if not sim.filled:
            counters["unfilled"] += 1
            if observer is not None:
                observer(DecisionEvent(cand, "unfilled", report, sizing_sl_pips=sizing_sl_pips))
            busy_until = expiry
            if journal is not None:
                journal.log_signal(report, action="order_not_filled", reason="stop level not reached while the trigger was valid", lot=decision.lot, risk_usd=decision.risk_usd)
            continue
        if not sim.finished:
            counters["open_at_end"] += 1
            if observer is not None:
                observer(DecisionEvent(cand, "open_at_end", report, sizing_sl_pips=sizing_sl_pips))
            if journal is not None:
                journal.log_signal(report, action="open_at_end_of_data", reason="excluded from results", lot=decision.lot, risk_usd=decision.risk_usd)
            break
        entry_time = arrays.index[sim.fill_index]
        exit_time = arrays.index[sim.exit_index] + timeframe_delta("M1")
        risk.register_entry(entry_time, balance)
        long = plan.direction == "long"
        pnl_pips = ((sim.exit_price - sim.fill_price) if long else (sim.fill_price - sim.exit_price)) / pip
        actual_sl_pips = abs(sim.fill_price - plan.sl) / pip
        pnl_usd, risk_usd, r_multiple = trade_money(
            decision.lot, pnl_pips, actual_sl_pips, spec.pip_value_per_lot, cfg.backtest.commission_usd_per_lot
        )
        trade = Trade(
            number=len(result.trades) + 1,
            direction=plan.direction,
            signal_time=now,
            entry_time=entry_time,
            exit_time=exit_time,
            entry=sim.fill_price,
            sl=plan.sl,
            tp=plan.tp,
            exit_price=sim.exit_price,
            outcome=sim.outcome,
            be_moved=sim.be_moved,
            lot=decision.lot,
            sl_pips=actual_sl_pips,
            tp_pips=plan.tp_pips or 0.0,
            planned_rr=plan.rr or 0.0,
            pnl_pips=pnl_pips,
            pnl_usd=pnl_usd,
            risk_usd=risk_usd,
            r_multiple=r_multiple,
            window=window_label(now, cfg.session),
            hour_israel=int(entry_time.tz_convert(israel).hour),
            sweep_bonus=report.bonus_sweep,
            zone=ctx.entry_zone.zone.label if ctx.entry_zone is not None else "",
        )
        result.trades.append(trade)
        counters["trades"] += 1
        if observer is not None:
            observer(DecisionEvent(cand, "trade", report, sizing_sl_pips=sizing_sl_pips, trade=trade))
        if journal is not None:
            journal.log_signal(report, action="entered", reason=decision.reason, lot=decision.lot, risk_usd=decision.risk_usd)
            journal.log_trade(trade)
        open_trade = trade
        busy_until = exit_time
    if open_trade is not None:
        settle(open_trade)
    result.final_balance = balance
    result.counters = counters
    return result


def trades_to_frame(trades: list[Trade]) -> pd.DataFrame:
    """Trades as a DataFrame (UTC and Israel times) for CSV export."""
    if not trades:
        return pd.DataFrame()
    frame = pd.DataFrame([dataclasses.asdict(t) for t in trades])
    for column in ("signal_time", "entry_time", "exit_time"):
        frame[column] = frame[column].dt.strftime("%Y-%m-%d %H:%M")
    return frame


__all__ = [
    "BacktestResult",
    "Candidate",
    "CandidateSet",
    "DecisionEvent",
    "InstantRecord",
    "OUTSIDE_WINDOWS",
    "Trade",
    "collect_candidates",
    "default_symbol_spec",
    "run_variant",
    "trade_money",
    "trades_to_frame",
    "trigger_state",
    "variant_config",
]
