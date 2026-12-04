"""Funnel report - where do the decision instants die?  Measures only; no rule is changed or tuned.

The report follows every decision instant (an engulfing candle at age 0 .. ``m1_trigger.valid_candles - 1``) through
the exact code the study uses:

* **Stage 1** (:func:`~gbpjpy_bot.backtest.engine.collect_candidates`): context, checks 1-6, the trigger-state
  gates (another candle is the trigger / the entry level was already broken), the spread and session-block pre-filters
  (together check 9) and check 10.  What survives are the *candidates* (checks 1-6 and 10 passed).
* **Stage 2** (:func:`~gbpjpy_bot.backtest.engine.run_variant`): one-position-at-a-time, checks 7 (max SL),
  8 (min R:R), 9 (spread / entry window), the risk manager (sizing, daily limits), unfilled orders, trades.

For each step the report prints how many instants **entered**, how many were **rejected** there (sequential funnel in the
printed order), how many fail the step **independently** of the other steps, how many fail **only** this step, and the
most frequent reasons.  The funnel is shown for each entry window (by the decision time in Israel time) and overall.

The engine is only *observed* (``observer`` callbacks); with an observer the cheap pre-filters stop skipping the
analysis so their effect can be counted, but the candidates and trades are exactly the same.
"""

from __future__ import annotations

import dataclasses
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from gbpjpy_bot.backtest.engine import (
    CandidateSet,
    DecisionEvent,
    InstantRecord,
    Trade,
    collect_candidates,
    run_variant,
)
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.backtest.study import _scope_config, scopes_for, split_boundary
from gbpjpy_bot.config import Config
from gbpjpy_bot.strategy.checklist import CHECKS
from gbpjpy_bot.strategy.news import NewsCalendar
from gbpjpy_bot.strategy.session import OUTSIDE_WINDOWS, check_session, window_label, window_labels
from gbpjpy_bot.timeutils import PIP_TOLERANCE, get_zoneinfo

ALL = "ALL"
"""Population key of the overall funnel."""

_TITLES = {number: title for number, title, _ in CHECKS}

# ---- stage 1 steps (the printed order is the order they are applied) -------------------------------------------------
STAGE1_STEPS: tuple[tuple[str, str], ...] = (
    ("history", "0   a closed M1 candle exists before the instant"),
    ("c1", f"1   {_TITLES[1]}"),
    ("c2", f"2   {_TITLES[2]}"),
    ("c3", f"3   {_TITLES[3]}"),
    ("c4", f"4   {_TITLES[4]}"),
    ("c5", f"5   {_TITLES[5]}"),
    ("c6", "6   M1 engulfing trigger in the trade direction"),
    ("t_other", "6a  ...and it is THIS candle (not another engulfing candle)"),
    ("t_broken", "6b  ...and its entry level is not yet broken"),
    ("c9s", "9   spread <= spread.max_pips (part of check 9)"),
    ("c9b", "9   no Sat/Sun, Friday cut-off or rollover block (part of check 9)"),
    ("c10", f"10  {_TITLES[10]}"),
)
STAGE1_LABELS = dict(STAGE1_STEPS)

# ---- stage 2 steps (the order of the code in run_variant) ---------------------------------------------------------------
STAGE2_STEPS: tuple[tuple[str, str], ...] = (
    ("busy", "-   one position / pending order at a time"),
    ("c7", f"7   {_TITLES[7]}"),
    ("c8", f"8   {_TITLES[8]}"),
    ("c9s", "9   spread <= spread.max_pips"),
    ("c9w", "9   inside an entry window"),
    ("risk_size", "R   risk manager: lot sizing"),
    ("risk_daily", "D   risk manager: daily limits / open position"),
    ("unfilled", "F   stop order never filled while the trigger was valid"),
    ("open_at_end", "E   still open when the data ends (excluded)"),
)

_DAILY_LIMIT = re.compile(r"trading day ended|\d+ trades today|daily loss|position\(s\) already open")
_BRACKETS = re.compile(r"\[[^\[\]]*\]|\([^()]*\)")
_NUMBER = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?")  # a number glued to a letter (M5, H1, M15) is a timeframe: keep it
_WEEKDAY = re.compile(r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b")


def normalize_reason(text: str, max_chars: int) -> str:
    """Group key of a reason: first sentence, brackets removed, numbers replaced by ``#``.

    ``"SL 27.4 > 20 pips. SL 190.123 = swing ..."`` and ``"SL 31.0 > 20 pips. ..."`` share the key ``"SL # > # pips"``.
    """
    head = text.split(". ")[0]
    previous = None
    while previous != head:  # nested brackets: remove the innermost first
        previous = head
        head = _BRACKETS.sub("", head)
    head = head.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
    head = _WEEKDAY.sub("<day>", head)
    head = _NUMBER.sub("#", head)
    head = re.sub(r"\s+", " ", head).strip(" ;:,")
    return head if len(head) <= max_chars else head[: max_chars - 3] + "..."


@dataclass
class StepTally:
    """Counters of one funnel step in one population."""

    key: str
    label: str
    entered: int = 0
    setup_ids: set[int] = field(default_factory=set, repr=False)
    rejected: int = 0
    fails_any: int = 0
    sole: int = 0
    reasons: Counter = field(default_factory=Counter)

    @property
    def setups_in(self) -> int:
        """Distinct engulfing candles with at least one decision instant entering the step."""
        return len(self.setup_ids)


# ====================================================================================================== stage 1
def _item_reason(record: InstantRecord, number: int) -> Optional[str]:
    assert record.report is not None
    result = record.report.items[number - 1].result
    return None if result.passed else result.reason


def instant_gates(record: InstantRecord) -> list[tuple[str, Optional[str]]]:
    """``(step key, reason or None)`` for every stage-1 step that was evaluated for the instant, in funnel order.

    ``None`` means the instant passes the step.
    """
    if record.history_error:
        return [("history", "no closed M1 candle before the instant")]
    gates: list[tuple[str, Optional[str]]] = [("history", None)]
    for number in range(1, 7):
        gates.append((f"c{number}", _item_reason(record, number)))
    gates.append(("t_other", "another engulfing candle is the current trigger" if record.trigger_state == "other_candle" else None))
    gates.append(("t_broken", "entry level already broken when the checklist was evaluated" if record.trigger_state == "broken" else None))
    gates.append(("c9s", "spread above spread.max_pips" if record.spread_over else None))
    gates.append(("c9b", record.block_reason or None))
    gates.append(("c10", _item_reason(record, 10)))
    return gates


class InstantFunnel:
    """Observer for :func:`collect_candidates`: builds the stage-1 funnel per population."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.max_chars = cfg.study.funnel.reason_max_chars
        self.windows = window_labels(cfg.session)
        self.populations = [ALL, *self.windows, OUTSIDE_WINDOWS]
        self.steps: dict[str, dict[str, StepTally]] = {
            pop: {key: StepTally(key, label) for key, label in STAGE1_STEPS} for pop in self.populations
        }
        self.instants: Counter = Counter()
        self.kept: Counter = Counter()
        self.setups: dict[str, set[int]] = {pop: set() for pop in self.populations}
        self.kept_setups: dict[str, set[int]] = {pop: set() for pop in self.populations}
        self.records = 0
        self.kept_records = 0
        self.survivors = 0
        self.window_mismatch = 0
        self.check9_mismatch = 0
        self._windows_clock = [(w.start, w.end) for w in cfg.session.windows]
        self._zone = get_zoneinfo(cfg.session.timezone)

    def _independent_label(self, as_of: pd.Timestamp) -> str:
        """Window label recomputed without :func:`window_label` (cross-check of the time-zone handling)."""
        local = as_of.tz_convert(self._zone)
        now = time(local.hour, local.minute)
        for (start, end), label in zip(self._windows_clock, self.windows):
            if start <= now < end:
                return label
        return OUTSIDE_WINDOWS

    def __call__(self, record: InstantRecord) -> None:
        self.records += 1
        label = window_label(record.as_of, self.cfg.session)
        if label != self._independent_label(record.as_of):
            self.window_mismatch += 1
        if record.report is not None:
            item9 = record.report.items[8].result.passed
            expected = (not record.spread_over) and check_session(record.as_of, self.cfg.session).passed
            if item9 != expected:
                self.check9_mismatch += 1
        gates = instant_gates(record)
        failing = [key for key, reason in gates if reason is not None]
        alive = True
        for key, reason in gates:
            for pop in (ALL, label):
                tally = self.steps[pop][key]
                if reason is not None:
                    tally.fails_any += 1
                    if len(failing) == 1:
                        tally.sole += 1
                if alive:
                    tally.entered += 1
                    tally.setup_ids.add(record.engulf_index)
                    if reason is not None:
                        tally.rejected += 1
                        tally.reasons[normalize_reason(reason, self.max_chars)] += 1
            if reason is not None:
                alive = False
        for pop in (ALL, label):
            self.instants[pop] += 1
            self.setups[pop].add(record.engulf_index)
            if alive:
                self.kept[pop] += 1
                self.kept_setups[pop].add(record.engulf_index)
        if alive:
            self.survivors += 1
        if record.kept:
            self.kept_records += 1


# ====================================================================================================== stage 2
def _first_failed_step(event: DecisionEvent, cfg: Config) -> tuple[str, str]:
    """``(step key, exact reason)`` of the first failing step of a ``checklist_failed`` event (7, 8, 9)."""
    assert event.report is not None
    items = {item.number: item.result for item in event.report.items}
    for number in (7, 8):
        if not items[number].passed:
            return f"c{number}", items[number].reason
    if not items[9].passed:
        spread_ok = event.candidate.ctx.spread_pips <= cfg.spread.max_pips + PIP_TOLERANCE
        return ("c9w" if spread_ok else "c9s"), items[9].reason
    failed = event.report.failed_items
    return "other", "; ".join(f"#{item.number} {item.result.reason}" for item in failed)


def classify_event(event: DecisionEvent, cfg: Config) -> tuple[str, str]:
    """Stage-2 step that rejected the event (``"trade"`` if it became a trade) and the exact reason text."""
    if event.outcome == "busy":
        until = f" until {event.busy_until:%Y-%m-%d %H:%M} UTC" if event.busy_until is not None else ""
        return "busy", f"a position or pending order is still open{until}"
    if event.outcome == "checklist_failed":
        return _first_failed_step(event, cfg)
    if event.outcome == "risk_refused":
        return ("risk_daily" if _DAILY_LIMIT.search(event.detail) else "risk_size"), event.detail
    if event.outcome == "unfilled":
        return "unfilled", "stop level not reached while the trigger was valid"
    if event.outcome == "open_at_end":
        return "open_at_end", "trade still open when the data ends"
    return "trade", "entered"


def _independent_fails(event: DecisionEvent, cfg: Config) -> dict[str, bool]:
    """Which of the checks 7 / 8 / 9 fail for the event, each evaluated on its own."""
    assert event.report is not None
    items = {item.number: item.result for item in event.report.items}
    spread_ok = event.candidate.ctx.spread_pips <= cfg.spread.max_pips + PIP_TOLERANCE
    window_ok = check_session(event.candidate.as_of, cfg.session).passed
    return {"c7": not items[7].passed, "c8": not items[8].passed, "c9s": not spread_ok, "c9w": not window_ok}


@dataclass
class DecisionTable:
    """Stage-2 funnel of one population (one run of the variant)."""

    population: str
    scope_label: str
    entered: int
    setups: int
    steps: list[StepTally]
    trades: int
    trade_setups: int
    combos: Counter
    busy_would_pass: int
    check9_mismatch: int


def build_decision_table(
    events: Sequence[DecisionEvent], cfg: Config, population: str, scope_label: str
) -> DecisionTable:
    """Aggregate ``events`` (optionally only those whose decision time is in window ``population``)."""
    max_chars = cfg.study.funnel.reason_max_chars
    chosen = [
        e for e in events if population == ALL or window_label(e.candidate.as_of, cfg.session) == population
    ]
    steps = {key: StepTally(key, label) for key, label in STAGE2_STEPS}
    combos: Counter = Counter()
    busy_would_pass = 0
    mismatch = 0
    trades = 0
    trade_setups: set[int] = set()
    for event in chosen:
        key, reason = classify_event(event, cfg)
        if key == "trade":
            trades += 1
            trade_setups.add(event.candidate.engulf_index)
        elif key in steps:
            steps[key].rejected += 1
            steps[key].reasons[normalize_reason(reason, max_chars)] += 1
        if event.report is not None:
            fails = _independent_fails(event, cfg)
            for step_key, failed in fails.items():
                if failed:
                    steps[step_key].fails_any += 1
            only = [k for k, v in fails.items() if v]
            if len(only) == 1:
                steps[only[0]].sole += 1
            combos[tuple(only) or ("none",)] += 1
            item9 = event.report.items[8].result.passed
            if item9 != (not fails["c9s"] and not fails["c9w"]):
                mismatch += 1
        if event.outcome == "busy" and event.busy_would_pass:
            busy_would_pass += 1
    ordered: list[StepTally] = []
    remaining = len(chosen)
    order = [key for key, _ in STAGE2_STEPS]
    reach: list[int] = []  # for every event: how many steps it entered
    for event in chosen:
        key, _reason = classify_event(event, cfg)
        reach.append(order.index(key) + 1 if key in order else len(order))
    for position, (key, _) in enumerate(STAGE2_STEPS):
        tally = steps[key]
        tally.entered = remaining
        tally.setup_ids = {e.candidate.engulf_index for e, r in zip(chosen, reach) if r > position}
        remaining -= tally.rejected
        ordered.append(tally)
    return DecisionTable(
        population,
        scope_label,
        len(chosen),
        len({e.candidate.engulf_index for e in chosen}),
        ordered,
        trades,
        len(trade_setups),
        combos,
        busy_would_pass,
        mismatch,
    )


# ====================================================================================================== result
@dataclass
class FunnelResult:
    """Everything the ``funnel`` command prints and writes."""

    text: str
    step_rows: list[dict[str, object]]
    candidate_rows: list[dict[str, object]]
    stage1: InstantFunnel
    tables: dict[str, DecisionTable]
    events: dict[str, list[DecisionEvent]]
    candidates: CandidateSet

    def render(self) -> str:
        return self.text


def _pct(count: int, total: int) -> str:
    return f"{count / total * 100:.0f}%" if total else "-"


def _render_steps(steps: Sequence[StepTally], top: int) -> list[str]:
    headers = ["Step", "Instants in", "Setups in", "Rejected", "Left", "Fails alone*", "Only this**"]
    rows: list[list[str]] = []
    for tally in steps:
        rows.append(
            [
                tally.label,
                str(tally.entered),
                str(tally.setups_in),
                str(tally.rejected),
                str(tally.entered - tally.rejected),
                str(tally.fails_any),
                str(tally.sole),
            ]
        )
    widths = [max(len(r[c]) for r in [headers] + rows) for c in range(len(headers))]

    def fmt(values: list[str]) -> str:
        parts = [v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(values, widths))]
        return "  ".join(parts).rstrip()

    out = [fmt(headers), "  ".join("-" * w for w in widths)]
    for tally, row in zip(steps, rows):
        out.append(fmt(row))
        for reason, count in tally.reasons.most_common(top):
            out.append(f"      {_pct(count, tally.rejected):>4} ({count}) {reason}")
    return out


def _stage1_block(funnel: InstantFunnel, pop: str, title: str, top: int) -> list[str]:
    tallies = list(funnel.steps[pop].values())
    left = funnel.kept[pop]
    lines = [
        title,
        f"  {funnel.instants[pop]} decision instants from {len(funnel.setups[pop])} engulfing candles "
        f"-> {left} candidates ({len(funnel.kept_setups[pop])} different engulfing candles) after checks 1-6 and 10",
    ]
    lines += ["  " + line for line in _render_steps(tallies, top)]
    return lines


def _stage2_block(table: DecisionTable, title: str, top: int) -> list[str]:
    lines = [
        title,
        f"  {table.entered} candidates ({table.setups} different engulfing candles) entered; run: {table.scope_label}; "
        f"result: {table.trades} trade(s) from {table.trade_setups} engulfing candle(s)",
    ]
    steps = table.steps
    lines += ["  " + line for line in _render_steps(steps, top)]
    last = steps[-1].entered - steps[-1].rejected
    lines.append(f"  => {last} became trades")
    return lines


# ====================================================================================================== chart comparison
def _server_wall(moment: pd.Timestamp, cfg: Config) -> pd.Timestamp:
    """Time as shown on the MT5 chart (server time) for a UTC instant."""
    server = cfg.study.server_time
    israel = moment.tz_convert(get_zoneinfo(cfg.session.timezone))
    if server.mode == "israel_offset":
        return (israel - pd.Timedelta(hours=server.server_to_israel_offset_hours)).tz_localize(None)
    return moment.tz_convert(get_zoneinfo(cfg.broker.server_timezone)).tz_localize(None)


def _stamp(moment: pd.Timestamp, cfg: Config) -> str:
    israel = moment.tz_convert(get_zoneinfo(cfg.session.timezone))
    return f"{israel:%Y-%m-%d %H:%M} Israel = {moment:%H:%M} UTC = {_server_wall(moment, cfg):%H:%M} MT5 server"


def pick_examples(
    events: Sequence[DecisionEvent], cfg: Config, count: int
) -> list[tuple[DecisionEvent, str, str]]:
    """``count`` rejected candidates, one per rejection reason first (largest groups first), from the middle of each group.

    Candidates inside an entry window are preferred (an out-of-window rejection is trivial to verify).

    Returns:
        ``(event, step key, exact reason)`` tuples.
    """
    rejected = [(e, *classify_event(e, cfg)) for e in events if e.outcome != "trade"]
    inside = [r for r in rejected if window_label(r[0].candidate.as_of, cfg.session) != OUTSIDE_WINDOWS]
    pool = inside if len(inside) >= count else rejected
    groups: dict[tuple[str, str], list[tuple[DecisionEvent, str, str]]] = {}
    for item in sorted(pool, key=lambda r: r[0].candidate.as_of):
        groups.setdefault((item[1], normalize_reason(item[2], cfg.study.funnel.reason_max_chars)), []).append(item)
    ordered = sorted(groups.values(), key=len, reverse=True)
    picks: list[tuple[DecisionEvent, str, str]] = []
    seen: set[int] = set()
    round_no = 0
    while len(picks) < count and any(round_no < len(g) for g in ordered):
        for group in ordered:
            if len(picks) >= count:
                break
            if round_no >= len(group):
                continue
            # round 0: the middle element; later rounds: other positions spread over the group
            position = len(group) // 2 if round_no == 0 else (round_no * 7919) % len(group)
            for shift in range(len(group)):
                item = group[(position + shift) % len(group)]
                if id(item[0]) not in seen and item[0].candidate.engulf_index not in {p[0].candidate.engulf_index for p in picks}:
                    seen.add(id(item[0]))
                    picks.append(item)
                    break
        round_no += 1
    return picks


def render_example(index: int, total: int, item: tuple[DecisionEvent, str, str], cfg: Config, m1: pd.DataFrame) -> list[str]:
    """Text block of one example (all times in three clocks, exact reasons, plan levels)."""
    event, step, reason = item
    cand = event.candidate
    ctx = cand.ctx
    plan = ctx.plan
    engulf_time = m1.index[cand.engulf_index]
    candle = m1.iloc[cand.engulf_index]
    step_label = dict(STAGE2_STEPS).get(step, step).strip()
    lines = [
        f"Example {index} of {total}: rejected at [{step_label}]",
        f"  decision instant : {_stamp(cand.as_of, cfg)}  (the checklist ran right after the M1 candle that opened one minute earlier closed)",
        f"  engulfing candle : opened {_stamp(engulf_time, cfg)}; {ctx.direction}; O {candle['open']:.3f} H {candle['high']:.3f} "
        f"L {candle['low']:.3f} C {candle['close']:.3f}; decision is {cand.age} candle(s) after it closed",
    ]
    if plan is not None:
        sl = f"{plan.sl:.3f} ({plan.sl_pips:.1f} pips)" if plan.sl is not None and plan.sl_pips is not None else "n/a"
        tp = f"{plan.tp:.3f} ({plan.tp_pips:.1f} pips)" if plan.tp is not None and plan.tp_pips is not None else "n/a"
        rr = f"{plan.rr:.2f}" if plan.rr is not None else "n/a"
        lines.append(f"  plan             : entry stop {plan.entry:.3f}, SL {sl}, TP {tp}, R:R {rr}, spread {ctx.spread_pips:.1f} pips")
    structure = ctx.structure
    if structure is not None and structure.valid:
        lines.append(
            f"  structure        : {structure.reason}; impulse extreme {structure.extreme_price:.3f} at "
            f"{structure.extreme_time:%H:%M} UTC, pullback extreme {structure.pullback_price:.3f} at "
            f"{structure.pullback_time:%H:%M} UTC"
            if structure.pullback_time is not None
            else f"  structure        : {structure.reason}"
        )
    if ctx.entry_zone is not None:
        lines.append(f"  zone             : {ctx.entry_zone.zone.label} first touched {ctx.entry_zone.first_touch_time:%Y-%m-%d %H:%M} UTC")
    lines.append(f"  window           : {window_label(cand.as_of, cfg.session)}")
    lines.append(f"  REASON (exact)   : {reason}")
    if event.report is not None and event.outcome in ("checklist_failed", "busy") and event.report.failed_items:
        for item_ in event.report.failed_items:
            lines.append(f"    check {item_.number} FAIL: {item_.result.reason}")
    return lines


def _candidate_rows(events: Sequence[DecisionEvent], cfg: Config, m1: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    israel = get_zoneinfo(cfg.session.timezone)
    for event in events:
        cand = event.candidate
        ctx = cand.ctx
        plan = ctx.plan
        step, reason = classify_event(event, cfg)
        rows.append(
            {
                "decision_utc": cand.as_of.strftime("%Y-%m-%d %H:%M"),
                "decision_israel": cand.as_of.tz_convert(israel).strftime("%Y-%m-%d %H:%M"),
                "decision_mt5_server": _server_wall(cand.as_of, cfg).strftime("%Y-%m-%d %H:%M"),
                "engulf_open_israel": m1.index[cand.engulf_index].tz_convert(israel).strftime("%Y-%m-%d %H:%M"),
                "age": cand.age,
                "direction": ctx.direction,
                "window": window_label(cand.as_of, cfg.session),
                "step": step,
                "reason": reason,
                "entry": plan.entry if plan else np.nan,
                "sl": plan.sl if plan and plan.sl is not None else np.nan,
                "sl_pips": plan.sl_pips if plan and plan.sl_pips is not None else np.nan,
                "tp": plan.tp if plan and plan.tp is not None else np.nan,
                "tp_pips": plan.tp_pips if plan and plan.tp_pips is not None else np.nan,
                "rr": plan.rr if plan and plan.rr is not None else np.nan,
                "spread_pips": ctx.spread_pips,
                "zone": ctx.entry_zone.zone.label if ctx.entry_zone is not None else "",
            }
        )
    return rows


# ====================================================================================================== bug review
def _status(ok: bool) -> str:
    return "OK  " if ok else "LOOK"


def _stats(values: Sequence[float]) -> str:
    if not len(values):
        return "n/a (no values)"
    arr = np.asarray(values, dtype="float64")
    p = np.percentile(arr, [0, 25, 50, 75, 100])
    return f"min {p[0]:.1f} | p25 {p[1]:.1f} | median {p[2]:.1f} | p75 {p[3]:.1f} | max {p[4]:.1f}"


def bug_review(
    cfg: Config,
    m1: pd.DataFrame,
    candidates: CandidateSet,
    stage1: InstantFunnel,
    trades: Sequence[Trade],
    check9_stage2: int = 0,
) -> list[str]:
    """Automatic consistency checks (units, window handling, stop distance).  ``LOOK`` = outside the expected value."""
    inst, fun = cfg.instrument, cfg.study.funnel
    pip, point = inst.pip_size, inst.point_size
    lines = ["BUG REVIEW - automatic consistency checks (numbers only; LOOK = differs from the expected value, not a verdict)"]

    # ---- units -------------------------------------------------------------------------------------------------
    lines.append("  Units (pips)")
    close = m1["close"].to_numpy(dtype="float64")
    on_point = float(np.isclose(np.round(close / point) * point, close, atol=point * 1e-3).mean())
    on_pip = float(np.isclose(np.round(close / pip) * pip, close, atol=point * 1e-3).mean())
    lines.append(
        f"  [{_status(on_point >= 0.999 and on_pip < 0.5)}] prices on the point grid {point:g}: {on_point * 100:.1f}%; "
        f"on the pip grid {pip:g}: {on_pip * 100:.1f}% (a 3-digit JPY feed: ~100% / ~10%)"
    )
    lines.append(f"  [{_status(abs(pip / point - 10.0) < 1e-9)}] config: {pip / point:g} points = 1 pip (GBPJPY: 10); point_size {point:g}, pip_size {pip:g}")
    spread_points = m1["spread"].to_numpy(dtype="float64")
    spread_pips = spread_points * point / pip
    positive = spread_pips[spread_points > 0]
    low, high = fun.plausible_median_spread_pips
    median_spread = float(np.median(positive)) if len(positive) else float("nan")
    lines.append(
        f"  [{_status(low <= median_spread <= high)}] SPREAD column {np.percentile(spread_points, 50):.0f} points median = "
        f"{median_spread:.2f} pips (expected {low:g}..{high:g}); {np.mean(spread_points == 0) * 100:.1f}% of candles have SPREAD 0 "
        f"(use {cfg.csv_data.simulated_spread_pips:g} pips); {np.mean(spread_pips > cfg.spread.max_pips + 1e-6) * 100:.1f}% are above "
        f"spread.max_pips {cfg.spread.max_pips:g}"
    )
    ranges = (m1["high"].to_numpy(dtype="float64") - m1["low"].to_numpy(dtype="float64")) / pip
    low, high = fun.plausible_median_m1_range_pips
    lines.append(
        f"  [{_status(low <= float(np.median(ranges)) <= high)}] M1 candle range median {np.median(ranges):.1f} pips, "
        f"p95 {np.percentile(ranges, 95):.1f} pips (expected median {low:g}..{high:g})"
    )

    plans = [(c, c.ctx.plan) for c in candidates.candidates if c.ctx.plan is not None]
    if plans:
        sl_diff = tp_diff = rr_diff = formula_diff = 0.0
        inside_engulf = 0
        sl_values: list[float] = []
        tp_values: list[float] = []
        rr_values: list[float] = []
        beyond_engulf: list[float] = []
        engulf_to_entry: list[float] = []
        pullback_age: list[float] = []
        padding: list[float] = []
        no_tp = no_sl = 0
        for cand, plan in plans:
            assert plan is not None
            ctx = cand.ctx
            structure = ctx.structure
            candle = m1.iloc[cand.engulf_index]
            long = ctx.direction == "long"
            if plan.sl is None or plan.sl_pips is None:
                no_sl += 1
                continue
            sl_diff = max(sl_diff, abs(abs(plan.entry - plan.sl) / pip - plan.sl_pips))
            if plan.tp is None or plan.tp_pips is None:
                no_tp += 1
            else:
                tp_diff = max(tp_diff, abs(abs(plan.tp - plan.entry) / pip - plan.tp_pips))
                tp_values.append(plan.tp_pips)
                if plan.rr is not None:
                    rr_diff = max(rr_diff, abs(plan.tp_pips / plan.sl_pips - plan.rr))
                    rr_values.append(plan.rr)
            sl_values.append(plan.sl_pips)
            pad = cfg.stop_loss.buffer_pips + (plan.spread_pips if cfg.stop_loss.add_current_spread else 0.0)
            padding.append(pad)
            if structure is not None and structure.valid:
                expected = abs(plan.entry - structure.pullback_price) / pip + pad
                formula_diff = max(formula_diff, abs(expected - plan.sl_pips))
                extreme = float(candle["low"] if long else candle["high"])
                inside_engulf += int((plan.sl > extreme) if long else (plan.sl < extreme))
                beyond_engulf.append(abs(extreme - structure.pullback_price) / pip)
                engulf_to_entry.append(abs(plan.entry - extreme) / pip)
                if structure.pullback_time is not None:
                    pullback_age.append((m1.index[cand.engulf_index] - structure.pullback_time) / pd.Timedelta(minutes=1))
        tol = 1e-6
        lines.append(
            f"  [{_status(max(sl_diff, tp_diff, rr_diff) < tol)}] plan arithmetic on {len(plans)} candidates: |entry-SL|/pip_size vs plan SL pips "
            f"max diff {sl_diff:.2e}; TP {tp_diff:.2e}; R:R = TP/SL {rr_diff:.2e}"
        )
        lines.append("  Stop distance")
        lines.append(
            f"  [{_status(formula_diff < tol)}] SL formula: |entry - pullback extreme|/pip + buffer {cfg.stop_loss.buffer_pips:g}"
            f"{' + spread' if cfg.stop_loss.add_current_spread else ''} vs plan SL pips, max diff {formula_diff:.2e}"
        )
        lines.append(f"  [{_status(inside_engulf == 0)}] SL lies beyond the engulfing candle's own extreme: {len(plans) - no_sl - inside_engulf} of {len(plans) - no_sl} (inside it: {inside_engulf})")
        within = sum(1 for v in sl_values if v <= cfg.stop_loss.max_distance_pips + PIP_TOLERANCE)
        lines.append(f"      SL distance (pips)  : {_stats(sl_values)}; {within} of {len(sl_values)} are <= {cfg.stop_loss.max_distance_pips:g}")
        lines.append(f"      TP distance (pips)  : {_stats(tp_values)}; {no_tp} candidates have no PSY/POC zone ahead")
        lines.append(f"      R:R                 : {_stats(rr_values)}; min_rr {cfg.take_profit.min_rr:g}")
        lines.append(f"      SL = engulf candle size {_stats(engulf_to_entry)}")
        lines.append(f"         + engulf extreme -> pullback extreme {_stats(beyond_engulf)} pips")
        lines.append(f"         + padding (buffer + spread) {_stats(padding)} pips")
        lines.append(f"      pullback extreme is this many minutes before the engulfing candle: {_stats(pullback_age)}")
        lines.append(
            "      note: check 7 compares the plan distance (spread already included as SL padding); a long fills at the ask, so its "
            "real stop distance is that plus the spread (the lot is sized on the real distance)."
        )
    else:
        lines.append("  (no candidates: plan arithmetic and stop-distance checks have nothing to look at)")

    # ---- windows --------------------------------------------------------------------------------------------------
    lines.append("  Time windows (applied once, on the decision instant, in Israel time)")
    lines.append(f"  [{_status(stage1.window_mismatch == 0)}] window label of every decision instant recomputed independently: {stage1.window_mismatch} mismatch(es) of {stage1.records}")
    lines.append(
        f"  [{_status(stage1.check9_mismatch == 0)}] check 9 result vs (spread ok AND session ok) recomputed: {stage1.check9_mismatch} mismatch(es) of {stage1.records} instants"
        f"; in the candidate runs: {check9_stage2} mismatch(es)"
    )
    all_instants = stage1.instants[ALL]
    in_window_instants = sum(stage1.instants[w] for w in stage1.windows)
    kept_all = stage1.kept[ALL]
    kept_in = sum(stage1.kept[w] for w in stage1.windows)
    lines.append(
        f"      decision instants inside the windows: {in_window_instants} of {all_instants} ({_pct(in_window_instants, all_instants)}); "
        f"candidates inside the windows: {kept_in} of {kept_all} ({_pct(kept_in, kept_all)})"
    )
    lines.append(
        f"  [info] candidates outside the windows: {kept_all - kept_in}. The candidate scan uses session.mode any_time (only Sat/Sun, "
        "Friday cut-off and rollover blocks), so the window filter is applied once, later, in check 9 (a value above 0 proves the "
        "windows are not applied in the scan as well)"
    )
    israel = get_zoneinfo(cfg.session.timezone)
    outside_fill = 0
    for trade in trades:
        local = trade.entry_time.tz_convert(israel)
        now = time(local.hour, local.minute)
        if not any(w.start <= now < w.end for w in cfg.session.windows):
            outside_fill += 1
    lines.append(f"      trades whose fill happened outside every window (signal was inside, by design): {outside_fill} of {len(trades)}")
    lines.append(
        f"  [info] instants vs setups: {stage1.instants[ALL]} decision instants come from {len(stage1.setups[ALL])} engulfing candles "
        f"({stage1.instants[ALL] / max(1, len(stage1.setups[ALL])):.1f} instants per candle); "
        f"{kept_all} candidates come from {len(stage1.kept_setups[ALL])} different engulfing candles"
    )
    return lines


# ====================================================================================================== driver
def run_funnel(
    cfg: Config,
    m1: pd.DataFrame,
    news: Optional[NewsCalendar] = None,
    *,
    notes: Sequence[str] = (),
    progress: Optional[Callable[[int, int], None]] = None,
    period: str = "full",
) -> FunnelResult:
    """Run the candidate scan and the per-scope runs with observers and build the report.

    The simulated runs use the study's ``net`` costs (SPREAD column + safety margin + commission).

    Args:
        period: ``"full"`` (default), ``"first"`` (the first ``study.split.first_fraction`` of the span - use this to decide
            which filters to relax, so the hold-out stays untouched) or ``"last"`` (the hold-out).
    """
    if period not in ("full", "first", "last"):
        raise ValueError("period must be 'full', 'first' or 'last'")
    fun = cfg.study.funnel
    stage1 = InstantFunnel(cfg)
    start = end = None
    if period != "full":
        boundary = split_boundary(m1, cfg)
        if period == "first":
            end = boundary - pd.Timedelta(nanoseconds=1)
        else:
            start = boundary
        notes = [*notes, f"PERIOD: {period} part of the split (boundary {boundary.tz_convert(get_zoneinfo(cfg.session.timezone)):%Y-%m-%d} Israel)"]
    candidates = collect_candidates(cfg, m1, news, progress=progress, observer=stage1, start=start, end=end)
    base = MarketArrays.from_frame(m1, cfg)
    arrays = dataclasses.replace(base, spread=base.spread + cfg.study.costs.spread_safety_margin_pips * cfg.instrument.pip_size)
    scopes = scopes_for(cfg)
    overall = scopes[-1]  # "both windows" (or the only window)
    events: dict[str, list[DecisionEvent]] = {}
    variants: dict[str, Config] = {}
    trades: dict[str, list[Trade]] = {}
    for scope in scopes:
        variant = _scope_config(cfg, scope, commission=cfg.backtest.commission_usd_per_lot, stop_rule=True)
        collected: list[DecisionEvent] = []
        result = run_variant(variant, candidates, arrays, label=f"funnel/{scope.key}", observer=collected.append)
        events[scope.key] = collected
        variants[scope.key] = variant
        trades[scope.key] = result.trades

    tables: dict[str, DecisionTable] = {}
    for pop in stage1.windows:
        scope = next(s for s in scopes if len(s.windows) == 1 and f"{s.windows[0].start:%H:%M}-{s.windows[0].end:%H:%M}" == pop)
        tables[pop] = build_decision_table(events[scope.key], variants[scope.key], pop, f"{scope.label} only (own risk counters)")
    tables[ALL] = build_decision_table(events[overall.key], variants[overall.key], ALL, f"{overall.label} (shared risk counters, as the bot trades)")

    lines = _header(cfg, m1, candidates, stage1, notes, news)
    lines += ["", "=" * 100, "STAGE 1 - from decision instants to candidates (checks 1-6 and 10)", "=" * 100]
    lines += _stage1_block(stage1, ALL, "OVERALL (all decision instants, any time of day)", fun.top_reasons)
    for pop in stage1.windows:
        lines += [""] + _stage1_block(stage1, pop, f"WINDOW {pop} (decision time, Israel)", fun.top_reasons)
    outside = stage1.instants[OUTSIDE_WINDOWS]
    lines += ["", f"(decision instants outside both windows: {outside} - they are part of OVERALL only)"]
    lines += [
        "Instants in / Setups in: decision instants / distinct engulfing candles that reach the step (one candle gives up to valid_candles instants).",
        "* Fails alone: instants that fail this step even if they were already rejected earlier (each step judged on its own).",
        "** Only this: instants where this was the single failing step of stage 1.",
        "The funnel order is a convention: the set that survives all steps does not depend on it.",
    ]
    lines += ["", "=" * 100, "STAGE 2 - from candidates to trades (checks 7-9, one position, risk manager, fills)", "=" * 100]
    lines += _stage2_block(tables[ALL], "OVERALL", fun.top_reasons)
    for pop in stage1.windows:
        lines += [""] + _stage2_block(tables[pop], f"WINDOW {pop}", fun.top_reasons)
    lines += [
        "* Fails alone: candidates failing this step when it is judged on its own (including those rejected earlier, e.g. while busy).",
        "** Only this: candidates where this is the only failing one of checks 7 / 8 / 9.",
    ]
    lines += [""] + _breakdown(tables[ALL], cfg, stage1, candidates)
    all_events = events[overall.key]
    lines += ["", "=" * 100] + bug_review(
        cfg, m1, candidates, stage1, trades[overall.key], sum(t.check9_mismatch for t in tables.values())
    )
    examples = pick_examples(all_events, variants[overall.key], fun.examples)
    lines += ["", "=" * 100, f"{len(examples)} EXAMPLE REJECTED CANDIDATES (from the overall run; compare each with the M1 chart)", "=" * 100]
    for number, item in enumerate(examples, start=1):
        lines += render_example(number, len(examples), item, variants[overall.key], m1)
        lines.append("")
    lines.append(
        "All three clocks are printed for every time. Candle times are OPEN times; the decision instant is one minute after the open of the last closed candle."
    )

    step_rows = _step_rows(stage1, tables)
    candidate_rows = _candidate_rows(all_events, variants[overall.key], m1)
    return FunnelResult("\n".join(lines), step_rows, candidate_rows, stage1, tables, events, candidates)


def _header(
    cfg: Config,
    m1: pd.DataFrame,
    candidates: CandidateSet,
    stage1: InstantFunnel,
    notes: Sequence[str],
    news: Optional[NewsCalendar],
) -> list[str]:
    israel = get_zoneinfo(cfg.session.timezone)
    lines = list(notes)
    lines.append(f"FUNNEL {cfg.instrument.symbol} - rules exactly as in config.yaml; nothing is changed or tuned")
    lines.append(
        f"  data: {len(m1)} M1 candles {m1.index[0].tz_convert(israel):%Y-%m-%d} .. {m1.index[-1].tz_convert(israel):%Y-%m-%d} (Israel)"
    )
    lines.append(
        f"  scan: {candidates.engulfing_instants} engulfing candles (either direction) -> {candidates.evaluated} decision instants "
        f"(ages 0..{cfg.m1_trigger.valid_candles - 1}) -> {len(candidates.candidates)} candidates"
    )
    lines.append(
        f"  rules: max SL {cfg.stop_loss.max_distance_pips:g} pips, min R:R {cfg.take_profit.min_rr:g}, spread <= {cfg.spread.max_pips:g} pips, "
        f"windows {', '.join(stage1.windows)} (Israel, Mon-Fri), {cfg.risk.max_open_positions} position at a time, "
        f"risk {cfg.risk.risk_per_trade_pct:g}%/trade, start balance {cfg.backtest.initial_balance:g} USD"
    )
    lines.append(
        f"  costs in the simulated runs: SPREAD column + {cfg.study.costs.spread_safety_margin_pips:g} pip margin + commission "
        f"{cfg.backtest.commission_usd_per_lot:g} USD/lot (the checklist sees the real spread)"
    )
    if cfg.news_blackout.enabled and (news is None or not news.events):
        lines.append("  NEWS: no news calendar loaded (data/news.csv is empty) - the news blackout is NOT applied, so check 10 is only the no-chase rule")
    if stage1.records != candidates.evaluated or stage1.kept_records != len(candidates.candidates) or stage1.survivors != len(candidates.candidates):
        lines.append(
            f"  INTERNAL MISMATCH: observed {stage1.records} instants / {stage1.kept_records} kept / {stage1.survivors} funnel survivors "
            f"vs engine {candidates.evaluated} / {len(candidates.candidates)} - report this"
        )
    return lines


def _breakdown(table: DecisionTable, cfg: Config, stage1: InstantFunnel, candidates: CandidateSet) -> list[str]:
    """The explicit answer: of the candidates, how many were rejected by SL, R:R, spread, one position."""
    steps = {t.key: t for t in table.steps}
    n = table.entered
    lines = [
        "=" * 100,
        f"THE {n} CANDIDATES (passed checks 1-6 and 10) - what rejected them (overall run)",
        "=" * 100,
        f"  candidates: {n} decision instants = {table.setups} different engulfing candles; trades: {table.trades}",
        "  one reason per candidate, in the order the engine applies the rules:",
    ]
    for key, label in (
        ("busy", "one position / pending order at a time"),
        ("c7", f"max SL {cfg.stop_loss.max_distance_pips:g} pips (check 7)"),
        ("c8", f"min R:R {cfg.take_profit.min_rr:g} (check 8)"),
        ("c9s", "spread (check 9)"),
        ("c9w", "outside the entry windows (check 9)"),
        ("risk_size", "risk manager: lot sizing"),
        ("risk_daily", "risk manager: daily limits"),
        ("unfilled", "stop order never filled"),
        ("open_at_end", "open at the end of the data"),
    ):
        lines.append(f"    {label:<42} {steps[key].rejected:>6}  ({_pct(steps[key].rejected, n)})")
    lines.append(f"    {'became trades':<42} {table.trades:>6}  ({_pct(table.trades, n)})")
    lines.append("  each rule judged on its own, on all candidates (a candidate can fail several):")
    for key, label in (("c7", f"fails max SL {cfg.stop_loss.max_distance_pips:g} pips"), ("c8", f"fails min R:R {cfg.take_profit.min_rr:g}"), ("c9s", "fails spread"), ("c9w", "outside the windows")):
        lines.append(f"    {label:<42} {steps[key].fails_any:>6}  ({_pct(steps[key].fails_any, n)});  the only failing rule: {steps[key].sole}")
    lines.append(
        f"    busy (one position at a time) among candidates that otherwise pass checks 7-9: {table.busy_would_pass} "
        f"(all busy: {steps['busy'].rejected})"
    )
    names = {"c7": "SL(7)", "c8": "R:R(8)", "c9s": "spread(9)", "c9w": "window(9)", "none": "none"}
    combo_text = ", ".join(f"{' + '.join(names[x] for x in k)}: {v}" for k, v in table.combos.most_common())
    lines.append(f"  which of checks 7 / 8 / 9 each candidate fails (all combinations): {combo_text or '-'}")
    spread_gate = stage1.steps[ALL]["c9s"]
    block_gate = stage1.steps[ALL]["c9b"]
    lines.append(
        f"  spread: the spread pre-filter ran BEFORE the candidates were formed, so no candidate can fail the "
        f"spread rule here. Before that it rejected {spread_gate.rejected} instants (spread above {cfg.spread.max_pips:g} pips) "
        f"and {spread_gate.sole} instants had the spread as their ONLY failing step in stage 1; the Sat/Sun / Friday / rollover blocks "
        f"rejected {block_gate.rejected} ({block_gate.sole} only-this)."
    )
    return lines


def _step_rows(stage1: InstantFunnel, tables: dict[str, DecisionTable]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for pop in stage1.populations:
        for tally in stage1.steps[pop].values():
            rows.append(
                {
                    "stage": 1,
                    "population": pop,
                    "step": tally.label.strip(),
                    "entered": tally.entered,
                    "setups_in": tally.setups_in,
                    "rejected": tally.rejected,
                    "left": tally.entered - tally.rejected,
                    "fails_alone": tally.fails_any,
                    "only_this": tally.sole,
                    "top_reasons": " | ".join(f"{c}x {r}" for r, c in tally.reasons.most_common(5)),
                }
            )
    for pop, table in tables.items():
        for tally in table.steps:
            rows.append(
                {
                    "stage": 2,
                    "population": pop,
                    "step": tally.label.strip(),
                    "entered": tally.entered,
                    "setups_in": tally.setups_in,
                    "rejected": tally.rejected,
                    "left": tally.entered - tally.rejected,
                    "fails_alone": tally.fails_any,
                    "only_this": tally.sole,
                    "top_reasons": " | ".join(f"{c}x {r}" for r, c in tally.reasons.most_common(5)),
                }
            )
    return rows


@dataclass
class PresetFunnelResult:
    """``funnel --presets``: one :class:`FunnelResult` per preset and the grid that compares them."""

    text: str
    results: dict[str, FunnelResult]
    grid_rows: list[dict[str, object]]


def _grid(columns: Sequence[str], rows: Sequence[tuple[str, Sequence[str]]]) -> list[str]:
    header = [""] + list(columns)
    cells = [[label] + list(values) for label, values in rows]
    widths = [max(len(r[c]) for r in [header] + cells) for c in range(len(header))]

    def line(values: list[str]) -> str:
        return "  ".join(v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(values, widths))).rstrip()

    return [line(header), "  ".join("-" * w for w in widths)] + [line(c) for c in cells]


def run_funnel_presets(
    cfg: Config,
    names: Sequence[str],
    m1: pd.DataFrame,
    news: Optional[NewsCalendar] = None,
    *,
    notes: Sequence[str] = (),
    progress: Optional[Callable[[str, int, int], None]] = None,
    period: str = "first",
) -> PresetFunnelResult:
    """Run the funnel for every preset and compare how many decision instants and distinct setups reach each step.

    Args:
        cfg: base configuration (``strict`` = this, untouched).
        names: presets to run.
        period: as in :func:`run_funnel` (default ``"first"``: the hold-out stays untouched).
    """
    from gbpjpy_bot.presets import apply_preset, render_preset_diff

    results: dict[str, FunnelResult] = {}
    for name in names:
        preset_cfg = apply_preset(cfg, name)
        hook = (lambda done, total, _n=name: progress(_n, done, total)) if progress else None
        results[name] = run_funnel(preset_cfg, m1, news, notes=[*notes, f"PRESET: {name}"], progress=hook, period=period)

    columns = list(names)
    rows: list[tuple[str, list[str]]] = []
    csv_rows: list[dict[str, object]] = []

    def cell(entered: int, setups: int) -> str:
        return f"{entered} / {setups}"

    def add(stage: str, label: str, values: list[tuple[int, int]]) -> None:
        rows.append((f"{stage} {label.strip()}", [cell(*v) for v in values]))
        for name, (instants, setups) in zip(columns, values):
            csv_rows.append({"stage": stage, "step": label.strip(), "preset": name, "instants": instants, "setups": setups})

    for key, label in STAGE1_STEPS:
        add("1", label, [(r.stage1.steps[ALL][key].entered, r.stage1.steps[ALL][key].setups_in) for r in results.values()])
    add("1", "-> candidates (checks 1-6 and 10 pass)", [(r.stage1.kept[ALL], len(r.stage1.kept_setups[ALL])) for r in results.values()])
    for position, (key, label) in enumerate(STAGE2_STEPS):
        add("2", label, [(r.tables[ALL].steps[position].entered, r.tables[ALL].steps[position].setups_in) for r in results.values()])
    add("2", "-> TRADES", [(r.tables[ALL].trades, r.tables[ALL].trade_setups) for r in results.values()])

    lines = list(notes)
    lines.append(f"FUNNEL PER PRESET (period: {period}; each cell = decision instants / distinct engulfing candles that ENTER the step)")
    lines += ["", render_preset_diff(cfg, columns), ""]
    lines += _grid(columns, rows)
    lines += [
        "",
        "A cell counts what reaches the step (before its own rejection); the next row is what survived. Stage 1 covers all decision instants of any time of day;",
        "stage 2 is the 'both windows' run with shared risk counters. m1_trigger.valid_candles multiplies the instants per engulfing candle, so compare setups",
        "(second number) across presets rather than instants when that parameter differs.",
    ]
    return PresetFunnelResult("\n".join(lines), results, csv_rows)


def write_preset_funnel_outputs(out_dir: Path, result: PresetFunnelResult) -> list[Path]:
    """Write ``funnel_presets_grid.csv`` plus ``funnel_report_<preset>.txt`` / ``funnel_steps_<preset>.csv`` per preset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    path = out_dir / "funnel_presets_report.txt"
    path.write_text(result.text + "\n", encoding="utf-8")
    written.append(path)
    path = out_dir / "funnel_presets_grid.csv"
    pd.DataFrame(result.grid_rows).to_csv(path, index=False)
    written.append(path)
    for name, res in result.results.items():
        path = out_dir / f"funnel_report_{name}.txt"
        path.write_text(res.text + "\n", encoding="utf-8")
        written.append(path)
        path = out_dir / f"funnel_steps_{name}.csv"
        pd.DataFrame(res.step_rows).to_csv(path, index=False)
        written.append(path)
    return written


def write_funnel_outputs(out_dir: Path, result: FunnelResult) -> list[Path]:
    """Write the report, the step table and the per-candidate list to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    path = out_dir / "funnel_report.txt"
    path.write_text(result.text + "\n", encoding="utf-8")
    written.append(path)
    path = out_dir / "funnel_steps.csv"
    pd.DataFrame(result.step_rows).to_csv(path, index=False)
    written.append(path)
    path = out_dir / "funnel_candidates.csv"
    pd.DataFrame(result.candidate_rows).to_csv(path, index=False)
    written.append(path)
    return written


__all__ = [
    "ALL",
    "DecisionTable",
    "FunnelResult",
    "InstantFunnel",
    "StepTally",
    "build_decision_table",
    "bug_review",
    "classify_event",
    "instant_gates",
    "normalize_reason",
    "PresetFunnelResult",
    "pick_examples",
    "run_funnel",
    "run_funnel_presets",
    "write_funnel_outputs",
    "write_preset_funnel_outputs",
]
