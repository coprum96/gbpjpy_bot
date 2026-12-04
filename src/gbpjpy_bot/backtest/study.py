"""Step 6 - measure the unchanged rules on real M1 history, per trading window.

No strategy rule is changed or tuned here.  The module re-uses the existing pieces:
:func:`~gbpjpy_bot.backtest.engine.collect_candidates` (checks 1-6 and 10, once for the whole file),
:func:`~gbpjpy_bot.backtest.engine.run_variant` (checks 7-9, risk manager, order simulation) and the shared
:class:`~gbpjpy_bot.risk.manager.RiskManager`.  It only varies what is being *measured*:

* **scope** - each entry window on its own (separate run: only that window is enabled, the daily risk counters
  belong to that run) and both windows together (as the bot trades; shared risk counters);
* **costs** - ``gross``: spread 0 and no commission; ``net``: the SPREAD column of every candle plus
  ``study.costs.spread_safety_margin_pips`` plus ``backtest.commission_usd_per_lot``.  The checklist itself always
  sees the real spread, so the same setups are *considered* in both runs; the two runs are independent
  simulations, so their trade lists can differ slightly when the outcome of one trade changes the next;
* **period** - the first ``study.split.first_fraction`` of the time span (split at an Israel midnight) and the rest;
  each period is its own run with fresh risk counters; the indicator history of a period may reach back into the
  earlier period (that is only the past, never the future);
* **daily stop rule** - ``risk.max_consecutive_stops`` / ``risk.daily_loss_limit_pct`` switched off in a counterfactual run.

Trade attribution: window, hour and date come from the **signal time** (the decision instant) in Israel time.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from gbpjpy_bot.backtest.engine import (
    BacktestResult,
    CandidateSet,
    Trade,
    collect_candidates,
    run_variant,
    trades_to_frame,
)
from gbpjpy_bot.backtest.metrics import RStats, r_stats
from gbpjpy_bot.backtest.range_days import RangeDays, classify_range_days
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.config import Config, TimeWindowCfg, apply_overrides
from gbpjpy_bot.strategy.news import NewsCalendar
from gbpjpy_bot.timeutils import get_zoneinfo

_NO_STOP_LIMIT = 1_000_000
"""``risk.max_consecutive_stops`` value that can never be reached (daily stop rule off in the counterfactual)."""
_NO_LOSS_LIMIT_PCT = 100.0
"""``risk.daily_loss_limit_pct`` maximum allowed by the config (a day cannot lose more than 100% of its start balance)."""

_COSTS = ("gross", "net")
_PERIODS = ("full", "first", "last")


@dataclass(frozen=True)
class Scope:
    """A set of entry windows evaluated together."""

    key: str
    label: str
    windows: tuple[TimeWindowCfg, ...]


@dataclass(frozen=True)
class TableRow:
    """One row of the master table."""

    section: str
    group: str
    net: RStats
    gross: Optional[RStats]
    note: str = ""


@dataclass
class StudyResult:
    """Everything the ``study`` command prints and writes."""

    header: list[str]
    rows: list[TableRow]
    summary: list[str]
    table_text: str
    trades: dict[str, list[Trade]] = field(default_factory=dict)
    boundary: Optional[pd.Timestamp] = None

    def render(self) -> str:
        """Header, master table, summary."""
        return "\n".join(self.header + ["", self.table_text, ""] + self.summary)


def scopes_for(cfg: Config) -> list[Scope]:
    """One scope per configured window plus ``both`` (if there are several windows)."""
    windows = tuple(cfg.session.windows)
    scopes = [Scope(f"w{i}", f"{w.start:%H:%M}-{w.end:%H:%M}", (w,)) for i, w in enumerate(windows)]
    if len(windows) > 1:
        scopes.append(Scope("both", "both windows", windows))
    return scopes


def _scope_config(cfg: Config, scope: Scope, *, commission: float, stop_rule: bool) -> Config:
    changes: dict[str, object] = {
        "session__mode": "windows",
        "session__windows": [w.model_dump() for w in scope.windows],
        "backtest__commission_usd_per_lot": commission,
    }
    if not stop_rule:
        changes["risk__max_consecutive_stops"] = _NO_STOP_LIMIT
        changes["risk__daily_loss_limit_pct"] = _NO_LOSS_LIMIT_PCT
    return apply_overrides(cfg, **changes)


def split_boundary(m1: pd.DataFrame, cfg: Config) -> pd.Timestamp:
    """UTC instant that splits the time span: ``first_fraction`` of it, rounded down to an Israel midnight."""
    israel = get_zoneinfo(cfg.session.timezone)
    first, last = m1.index[0], m1.index[-1]
    raw = first + (last - first) * cfg.study.split.first_fraction
    boundary = raw.tz_convert(israel).normalize().tz_convert("UTC")
    if not first < boundary < last:
        raise ValueError("the data span is too short to split into a first and a last part")
    return boundary


def _slice(candidates: CandidateSet, lo: Optional[pd.Timestamp], hi: Optional[pd.Timestamp]) -> CandidateSet:
    kept = tuple(c for c in candidates.candidates if (lo is None or c.as_of >= lo) and (hi is None or c.as_of < hi))
    return dataclasses.replace(candidates, candidates=kept)


def _signal_hour(trade: Trade, israel) -> int:  # type: ignore[no-untyped-def]
    return int(trade.signal_time.tz_convert(israel).hour)


def _signal_date(trade: Trade, israel) -> date:  # type: ignore[no-untyped-def]
    return trade.signal_time.tz_convert(israel).date()


def run_study(
    cfg: Config,
    m1: pd.DataFrame,
    news: Optional[NewsCalendar] = None,
    *,
    notes: Sequence[str] = (),
    progress: Optional[Callable[[int, int], None]] = None,
    candidates: Optional[CandidateSet] = None,
) -> StudyResult:
    """Run every measurement and build the table and the summary.

    Args:
        cfg: configuration; strategy and risk parameters are used exactly as they are.
        m1: validated M1 candle frame (UTC).
        news: news calendar (an empty one means the news blackout is *not* applied).
        notes: extra lines for the top of the header (e.g. data warnings the user chose to accept).
        progress: callback of the candidate scan.
        candidates: an already scanned candidate set (``compare-presets`` shares one scan between presets whose
            checks 1-6 and 10 are identical); default: scan ``m1`` here.
    """
    israel = get_zoneinfo(cfg.session.timezone)
    z = cfg.study.statistics.confidence_z
    minimum = cfg.backtest.min_trades_for_confidence
    pip = cfg.instrument.pip_size
    commission = cfg.backtest.commission_usd_per_lot
    margin = cfg.study.costs.spread_safety_margin_pips

    if candidates is None:
        candidates = collect_candidates(cfg, m1, news, progress=progress)
    base = MarketArrays.from_frame(m1, cfg)
    arrays = {
        "gross": dataclasses.replace(base, spread=np.zeros_like(base.spread)),
        "net": dataclasses.replace(base, spread=base.spread + margin * pip),
    }
    boundary = split_boundary(m1, cfg)
    windows_of_period = {"full": (None, None), "first": (None, boundary), "last": (boundary, None)}
    scopes = scopes_for(cfg)
    ranges = classify_range_days(m1, cfg)

    cache: dict[tuple[str, str, str, bool], BacktestResult] = {}

    def run(scope: Scope, period: str, cost: str, stop_rule: bool = True) -> BacktestResult:
        key = (scope.key, period, cost, stop_rule)
        if key not in cache:
            variant = _scope_config(cfg, scope, commission=commission if cost == "net" else 0.0, stop_rule=stop_rule)
            lo, hi = windows_of_period[period]
            cache[key] = run_variant(variant, _slice(candidates, lo, hi), arrays[cost], label=f"{scope.key}/{period}/{cost}")
        return cache[key]

    def stats(trades: list[Trade]) -> RStats:
        return r_stats(trades, z)

    rows: list[TableRow] = []

    # 1. per window ------------------------------------------------------------------------------------------
    for scope in scopes:
        net, gross = run(scope, "full", "net"), run(scope, "full", "gross")
        note = ""
        if scope.key == "both":
            parts = sum(len(run(s, "full", "net").trades) for s in scopes if s.key != "both")
            note = f"shared risk counters; the separate runs have {parts} trades together"
        rows.append(TableRow("Window", scope.label, stats(net.trades), stats(gross.trades), note))

    # 2. per hour ---------------------------------------------------------------------------------------------
    for scope in scopes:
        if len(scope.windows) != 1:
            continue
        window = scope.windows[0]
        net, gross = run(scope, "full", "net"), run(scope, "full", "gross")
        last_hour = window.end.hour + (1 if window.end.minute else 0)
        for hour in range(window.start.hour, last_hour):
            pick = lambda trades, h=hour: [t for t in trades if _signal_hour(t, israel) == h]  # noqa: E731
            rows.append(TableRow("Hour", f"{hour:02d}:00-{hour + 1:02d}:00", stats(pick(net.trades)), stats(pick(gross.trades)), f"window {scope.label}"))

    # 3. range days -------------------------------------------------------------------------------------------
    for scope in scopes:
        net, gross = run(scope, "full", "net"), run(scope, "full", "gross")
        for label, days in (("range days", ranges.range_days), ("other days", ranges.other_days)):
            pick = lambda trades, d=days: [t for t in trades if _signal_date(t, israel) in d]  # noqa: E731
            note = f"{len(days)} {label} classified" if scope.key == scopes[0].key else ""
            rows.append(TableRow("Range days", f"{scope.label}: {label}", stats(pick(net.trades)), stats(pick(gross.trades)), note))

    # 4. daily stop rule --------------------------------------------------------------------------------------
    stop_notes: dict[str, str] = {}
    for scope in scopes:
        on, off = run(scope, "full", "net"), run(scope, "full", "net", stop_rule=False)
        on_stats, off_stats = stats(on.trades), stats(off.trades)
        by_stops = sum(1 for _, reason in on.day_ends if not reason.startswith("daily loss"))
        by_loss = len(on.day_ends) - by_stops
        effect = on_stats.total_r - off_stats.total_r
        note = (
            f"rule ended {len(on.day_ends)} day(s) [{by_stops}x stops in a row, {by_loss}x daily loss]; "
            f"trades {on_stats.trades} with / {off_stats.trades} without; "
            f"total R {on_stats.total_r:+.2f} with / {off_stats.total_r:+.2f} without; rule effect {effect:+.2f} R"
        )
        stop_notes[scope.key] = note
        rows.append(TableRow("Daily stop", f"{scope.label}: rule OFF", off_stats, None, note))

    # 5. time split ---------------------------------------------------------------------------------------------
    first_day = m1.index[0].tz_convert(israel).date()
    split_day = boundary.tz_convert(israel).date()
    last_day = m1.index[-1].tz_convert(israel).date()
    day_before_split = (pd.Timestamp(split_day) - pd.Timedelta(days=1)).date()
    part_labels = {
        "first": f"first {cfg.study.split.first_fraction * 100:.0f}% ({first_day}..{day_before_split})",
        "last": f"last {(1 - cfg.study.split.first_fraction) * 100:.0f}% hold-out ({split_day}..{last_day})",
    }
    for scope in scopes:
        for period in ("first", "last"):
            net, gross = run(scope, period, "net"), run(scope, period, "gross")
            rows.append(TableRow("Time split", f"{scope.label}: {part_labels[period]}", stats(net.trades), stats(gross.trades), ""))

    header = _header(cfg, m1, candidates, boundary, ranges, news, notes)
    table_text = _render_table(rows, minimum)
    summary = _summary(cfg, scopes, run, stats, stop_notes, minimum)
    trades = {f"{s.key}_{p}_{c}": run(s, p, c).trades for s in scopes for p in _PERIODS for c in _COSTS}
    return StudyResult(header, rows, summary, table_text, trades, boundary)


# ============================================================================================ presentation
def _header(
    cfg: Config,
    m1: pd.DataFrame,
    candidates: CandidateSet,
    boundary: pd.Timestamp,
    ranges: RangeDays,
    news: Optional[NewsCalendar],
    notes: Sequence[str],
) -> list[str]:
    israel = get_zoneinfo(cfg.session.timezone)
    be = cfg.take_profit.breakeven
    lines: list[str] = []
    lines += list(notes)
    lines.append(f"STUDY {cfg.instrument.symbol} - rules exactly as in config.yaml (nothing tuned)")
    lines.append(
        f"  rules: min R:R {cfg.take_profit.min_rr:g}, max SL {cfg.stop_loss.max_distance_pips:g} pips, "
        f"breakeven {'at ' + format(be.trigger_r, 'g') + 'R' if be.enabled else 'off'}, directions {'/'.join(cfg.trading.allowed_directions)}"
    )
    lines.append(
        f"  risk: {cfg.risk.risk_per_trade_pct:g}% per trade, max {cfg.risk.max_trades_per_day} trades/day, "
        f"{cfg.risk.max_consecutive_stops} stops in a row or -{cfg.risk.daily_loss_limit_pct:g}% ends the day, "
        f"{cfg.risk.max_open_positions} position at a time, start balance {cfg.backtest.initial_balance:g} USD"
    )
    lines.append(
        f"  windows (Israel, Mon-Fri): {', '.join(f'{w.start:%H:%M}-{w.end:%H:%M}' for w in cfg.session.windows)}; "
        "trades are attributed by the decision (signal) time"
    )
    lines.append(
        f"  costs: 'net' = SPREAD column + {cfg.study.costs.spread_safety_margin_pips:g} pip safety margin"
        f" + commission {cfg.backtest.commission_usd_per_lot:g} USD/lot round turn; 'gross' = no spread, no commission"
        f" (candles with SPREAD 0 use {cfg.csv_data.simulated_spread_pips:g} pips)"
    )
    lines.append(
        f"  setups: {candidates.engulfing_instants} engulfing candles, {candidates.evaluated} decision instants, "
        f"{len(candidates.candidates)} passed checks 1-6 and 10 (7-9 and risk applied per run)"
    )
    split_day = boundary.tz_convert(israel).date()
    lines.append(
        f"  time split at the Israel midnight of {split_day}: first {cfg.study.split.first_fraction * 100:.0f}% = "
        f"{m1.index[0].tz_convert(israel).date()} .. {(pd.Timestamp(split_day) - pd.Timedelta(days=1)).date()}, hold-out = last "
        f"{(1 - cfg.study.split.first_fraction) * 100:.0f}% = {split_day} .. {m1.index[-1].tz_convert(israel).date()}; nothing is tuned on either part"
    )
    classified = len(ranges.range_days) + len(ranges.other_days)
    lines.append(
        f"  range days: day range < {cfg.study.range_days.max_range_to_atr:g} x ATR({cfg.study.range_days.atr_period}); "
        f"{len(ranges.range_days)} of {classified} classified days ({ranges.unclassified_days} days not classified: warm-up/incomplete); "
        f"mean ATR {ranges.mean_atr_pips:.0f} pips; label known only at the end of the day (hindsight)"
    )
    if cfg.news_blackout.enabled and (news is None or not news.events):
        lines.append("  NEWS: no news calendar loaded (data/news.csv is empty) - the news blackout was NOT applied in this study")
    return lines


def _fmt(value: float, digits: int = 2, signed: bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _render_table(rows: list[TableRow], minimum: int) -> str:
    headers = ["Section", "Group", "Trades", "Win%", "Avg R", "Total R", "MaxDD R", "Streak", "Avg R gross", "Note"]
    cells: list[list[str]] = []
    previous = ""
    for row in rows:
        n = row.net
        flag = "*" if n.trades < minimum else ""
        cells.append(
            [
                row.section if row.section != previous else "",
                row.group,
                f"{n.trades}{flag}",
                _fmt(n.win_rate, 0, signed=False),
                _fmt(n.avg_r),
                _fmt(n.total_r if n.trades else math.nan),
                _fmt(n.max_dd_r if n.trades else math.nan, signed=False),
                str(n.losing_streak) if n.trades else "-",
                _fmt(row.gross.avg_r) if row.gross is not None else "-",
                row.note,
            ]
        )
        previous = row.section
    widths = [max(len(str(r[c])) for r in [headers] + cells) for c in range(len(headers))]
    left = {0, 1, 9}

    def line(values: list[str]) -> str:
        parts = [str(v).ljust(w) if i in left else str(v).rjust(w) for i, (v, w) in enumerate(zip(values, widths))]
        return "  ".join(parts).rstrip()

    out = [line(headers), "  ".join("-" * w for w in widths)]
    out.extend(line(c) for c in cells)
    out.append(f"* = fewer than {minimum} trades: too few to conclude anything.")
    out.append(
        "Avg R / Total R / MaxDD R / Streak are NET of spread, safety margin and commission; 'Avg R gross' is the same rules "
        "with spread 0 and no commission. Streak = longest run of trades with net R < 0. Win% = take-profit exits."
    )
    out.append(
        "Daily stop rows: the same net run with the stop rule switched off; rule effect = total R with the rule minus total R "
        "without it (positive = the rule saved R, negative = it cost R)."
    )
    return "\n".join(out)


def _verdict(full: RStats, first: RStats, last: RStats, minimum: int) -> str:
    if full.trades < minimum:
        return f"NOT ENOUGH TRADES ({full.trades} < {minimum}): nothing can be concluded."
    parts: list[str] = []
    if last.trades < minimum:
        parts.append(f"the hold-out has only {last.trades} trades (< {minimum})")
    if first.trades < minimum:
        parts.append(f"the first part has only {first.trades} trades (< {minimum})")
    same_sign = first.trades > 0 and last.trades > 0 and first.avg_r > 0 and last.avg_r > 0
    if full.ci_low > 0 and same_sign:
        base = "EDGE INDICATED in this sample: net average R is positive, its interval is above 0 and both parts are positive"
    elif full.ci_high < 0:
        base = "NO EDGE: net average R is negative and its interval is below 0"
    else:
        reason = "the interval around the net average R includes 0" if not (full.ci_low > 0) else "the two time parts do not agree"
        base = f"NO DEMONSTRABLE EDGE: {reason}"
    return base + (" (caveat: " + "; ".join(parts) + ")" if parts else "") + "."


def _summary(cfg: Config, scopes: list[Scope], run, stats, stop_notes: dict[str, str], minimum: int) -> list[str]:  # type: ignore[no-untyped-def]
    lines = ["SUMMARY (numbers only; one data set, rules not tuned on it):"]
    for scope in scopes:
        full_net, full_gross = stats(run(scope, "full", "net").trades), stats(run(scope, "full", "gross").trades)
        first, last = stats(run(scope, "first", "net").trades), stats(run(scope, "last", "net").trades)
        lines.append(
            f"- {scope.label}: {full_net.trades} trades; net avg R {_fmt(full_net.avg_r)} "
            f"(interval {_fmt(full_net.ci_low)} .. {_fmt(full_net.ci_high)}), gross avg R {_fmt(full_gross.avg_r)}; "
            f"first part {first.trades} trades avg R {_fmt(first.avg_r)}, hold-out {last.trades} trades avg R {_fmt(last.avg_r)}."
        )
        lines.append(f"    {_verdict(full_net, first, last, minimum)}")
        lines.append(f"    daily stop rule: {stop_notes[scope.key]}")
    lines.append(
        f"- Sample size: a window needs at least {minimum} trades before its numbers mean anything; hourly rows and "
        "range-day rows are smaller still. 'Interval' = average R +/- "
        f"{cfg.study.statistics.confidence_z:g} x standard error."
    )
    return lines


def write_study_outputs(out_dir: Path, result: StudyResult, data_report: str) -> list[Path]:
    """Write the table, the report and every trade list to ``out_dir`` (replaces the previous run)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    table = pd.DataFrame(
        [
            {
                "section": r.section,
                "group": r.group,
                "trades": r.net.trades,
                "win_rate_pct": r.net.win_rate,
                "avg_r_net": r.net.avg_r,
                "total_r_net": r.net.total_r,
                "max_dd_r_net": r.net.max_dd_r,
                "longest_losing_streak": r.net.losing_streak,
                "avg_r_ci_low": r.net.ci_low,
                "avg_r_ci_high": r.net.ci_high,
                "avg_r_gross": r.gross.avg_r if r.gross is not None else math.nan,
                "note": r.note,
            }
            for r in result.rows
        ]
    )
    path = out_dir / "study_table.csv"
    table.to_csv(path, index=False)
    written.append(path)
    report = out_dir / "study_report.txt"
    report.write_text(result.render() + "\n", encoding="utf-8")
    written.append(report)
    data_path = out_dir / "data_report.txt"
    data_path.write_text(data_report + "\n", encoding="utf-8")
    written.append(data_path)
    for name, trades in result.trades.items():
        if name.endswith("_full_net") or name.endswith("_full_gross"):
            frame = trades_to_frame(trades)
            path = out_dir / f"trades_{name}.csv"
            (frame if len(frame) else pd.DataFrame(columns=["number"])).to_csv(path, index=False)
            written.append(path)
    return written
