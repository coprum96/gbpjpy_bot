"""Mentor examples: load ``willem_examples/examples.csv`` and compare the bot with them.

For every example the bot is run at the M1 decision instants around the mentor's entry
time, with the direction **forced** to the mentor's direction (check 2 still fails if
the higher timeframes contradict it).  The example counts as *matched* if the bot would
enter (10/10) at any of those instants.  No orders, no broker.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from gbpjpy_bot.config import Config
from gbpjpy_bot.data.history import HistoryCache
from gbpjpy_bot.models import Direction
from gbpjpy_bot.strategy.checklist import ChecklistReport, evaluate_checklist
from gbpjpy_bot.strategy.context import build_context
from gbpjpy_bot.strategy.news import NewsCalendar
from gbpjpy_bot.timeutils import get_zoneinfo, timeframe_delta, to_utc_timestamp

logger = logging.getLogger("gbpjpy_bot.examples")

REQUIRED_COLUMNS = ("id", "date", "entry_time_israel", "direction", "entry", "sl", "tp", "result", "note")
VALID_RESULTS = ("win", "loss", "be", "")
_ONE_MINUTE = timeframe_delta("M1")


@dataclass(frozen=True)
class MentorExample:
    """One annotated trade of the mentor."""

    id: str
    date: str
    time_text: str
    direction: Direction
    entry: float
    sl: Optional[float]
    tp: Optional[float]
    result: str
    note: str
    entry_time: pd.Timestamp  # UTC, floored to the minute


@dataclass(frozen=True)
class ExampleComparison:
    """Bot-vs-mentor outcome for one example."""

    example: MentorExample
    status: str  # "ok" | "no data"
    would_enter: bool = False
    report: Optional[ChecklistReport] = None
    decision_candle: Optional[pd.Timestamp] = None  # open time of the last visible M1 candle
    entry_diff_pips: Optional[float] = None
    entry_is_estimate: bool = False
    data_warning: str = ""

    @property
    def failed_numbers(self) -> tuple[int, ...]:
        return self.report.failed_numbers if self.report is not None else ()

    @property
    def near_entry(self) -> bool:
        return self.entry_diff_pips is not None


def _optional_float(text: str, row: int, column: str) -> Optional[float]:
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"examples row {row}: column '{column}' is not a number: {text!r}") from exc


def load_examples(path: Path, cfg: Config) -> list[MentorExample]:
    """Read the examples file; blank rows and rows starting with ``#`` are skipped.

    Raises:
        FileNotFoundError: if the file is missing.
        ValueError: on a missing column or an invalid row (message names the data row).
    """
    if not path.exists():
        raise FileNotFoundError(f"examples file not found: {path}")
    zone = get_zoneinfo(cfg.examples.file_timezone)
    examples: list[MentorExample] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(line for line in handle if line.strip() and not line.lstrip().startswith("#"))
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"examples file is missing column(s): {', '.join(missing)}")
        for number, row in enumerate(reader, start=1):
            if not any((v or "").strip() for v in row.values()):
                continue
            direction = (row["direction"] or "").strip().lower()
            if direction not in ("long", "short"):
                raise ValueError(f"examples row {number}: direction must be long or short, got {direction!r}")
            result = (row["result"] or "").strip().lower()
            if result not in VALID_RESULTS:
                raise ValueError(f"examples row {number}: result must be win/loss/be (or empty), got {result!r}")
            entry = _optional_float(row["entry"] or "", number, "entry")
            if entry is None:
                raise ValueError(f"examples row {number}: 'entry' is required")
            date_text = (row["date"] or "").strip()
            time_text = (row["entry_time_israel"] or "").strip()
            try:
                moment = to_utc_timestamp(f"{date_text} {time_text}", zone)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"examples row {number}: bad date/time {date_text!r} {time_text!r}") from exc
            examples.append(
                MentorExample(
                    id=(row["id"] or "").strip() or str(number),
                    date=date_text,
                    time_text=time_text,
                    direction=direction,  # type: ignore[arg-type]
                    entry=entry,
                    sl=_optional_float(row["sl"] or "", number, "sl"),
                    tp=_optional_float(row["tp"] or "", number, "tp"),
                    result=result,
                    note=(row["note"] or "").strip(),
                    entry_time=moment.floor("min"),
                )
            )
    return examples


def compare_example(
    cfg: Config,
    m1: pd.DataFrame,
    example: MentorExample,
    *,
    cache: Optional[HistoryCache] = None,
    news: Optional[NewsCalendar] = None,
) -> ExampleComparison:
    """Evaluate the bot around the mentor's entry and pick the most favourable instant.

    The scanned decision candles are ``entry_time - (m1_trigger.valid_candles + tolerance)`` ..
    ``entry_time + tolerance`` minutes (an engulfing trigger may precede the entry by up to
    ``valid_candles`` candles).  Preference: a 10/10 instant (closest to the entry time), else
    the one with the most passed checks.
    """
    cache = cache or HistoryCache(m1)
    tolerance = cfg.examples.tolerance_minutes
    before = cfg.m1_trigger.valid_candles + tolerance
    best: Optional[tuple[tuple[int, int, int], pd.Timestamp, ChecklistReport]] = None
    for offset in range(-before, tolerance + 1):
        candle = example.entry_time + pd.Timedelta(minutes=offset)
        if candle not in m1.index:
            continue
        try:
            ctx = build_context(cfg, m1, candle + _ONE_MINUTE, news=news, direction=example.direction, cache=cache)
        except ValueError:
            continue
        report = evaluate_checklist(ctx, log=False)
        key = (int(report.all_passed), report.passed_count, -abs(offset))
        if best is None or key > best[0]:
            best = (key, candle, report)
    if best is None:
        return ExampleComparison(example, "no data", data_warning="no M1 candles around the entry time")
    _, candle, report = best
    plan = report.ctx.plan
    diff = None
    estimate = False
    if plan is not None:
        diff = (plan.entry - example.entry) / cfg.instrument.pip_size
        estimate = plan.entry_is_estimate
    warning = _price_sanity(cfg, m1, example)
    return ExampleComparison(
        example,
        "ok",
        would_enter=report.all_passed,
        report=report,
        decision_candle=candle,
        entry_diff_pips=diff,
        entry_is_estimate=estimate,
        data_warning=warning,
    )


def _price_sanity(cfg: Config, m1: pd.DataFrame, example: MentorExample) -> str:
    """Warn if the mentor's entry price is not inside the CSV candle at that minute (wrong zone/data?)."""
    if example.entry_time not in m1.index:
        return "no M1 candle at the exact entry minute"
    row = m1.loc[example.entry_time]
    margin = cfg.examples.entry_tolerance_pips * cfg.instrument.pip_size
    if example.entry < float(row["low"]) - margin or example.entry > float(row["high"]) + margin:
        return (
            f"mentor entry {example.entry:.3f} is outside the CSV candle "
            f"{float(row['low']):.3f}-{float(row['high']):.3f} at that minute (check time zones / data source)"
        )
    return ""


def compare_examples(
    cfg: Config,
    m1: pd.DataFrame,
    examples: list[MentorExample],
    *,
    news: Optional[NewsCalendar] = None,
) -> list[ExampleComparison]:
    """Run :func:`compare_example` for every example (one shared history cache)."""
    cache = HistoryCache(m1)
    return [compare_example(cfg, m1, ex, cache=cache, news=news) for ex in examples]


def format_comparison(cfg: Config, comparisons: list[ExampleComparison], *, details: bool = False) -> str:
    """The comparison table, reasons for misses and the summary line."""
    from gbpjpy_bot.backtest.report import format_table  # local import: avoids a package cycle at import time

    israel = cfg.session.timezone
    tol = cfg.examples.entry_tolerance_pips
    rows = []
    for comp in comparisons:
        ex = comp.example
        if comp.status != "ok" or comp.report is None:
            rows.append([ex.id, f"{ex.date} {ex.time_text}", ex.direction, "no data", "-", "-", "-", ex.result or "-"])
            continue
        failed = ",".join(str(n) for n in comp.failed_numbers) or "-"
        diff = "-" if comp.entry_diff_pips is None else f"{comp.entry_diff_pips:+.1f}" + ("~" if comp.entry_is_estimate else "")
        seen = comp.decision_candle.tz_convert(get_zoneinfo(israel)).strftime("%H:%M") if comp.decision_candle is not None else "-"
        rows.append(
            [
                ex.id,
                f"{ex.date} {ex.time_text}",
                ex.direction,
                "yes" if comp.would_enter else "no",
                f"{comp.report.passed_count}/10 @{seen}",
                failed,
                diff,
                ex.result or "-",
            ]
        )
    headers = ["id", f"entry ({israel})", "dir", "bot enters", "passed", "failed checks", "entry diff pips", "mentor result"]
    lines = [format_table(headers, rows), ""]
    lines.append("entry diff = bot entry minus mentor entry in pips ('~' = the bot had no M1 trigger, so its entry is only the last close).")
    lines.append("")

    for comp in comparisons:
        ex = comp.example
        if comp.data_warning:
            lines.append(f"[{ex.id}] DATA WARNING: {comp.data_warning}")
        if comp.status != "ok" or comp.report is None:
            continue
        if details:
            from gbpjpy_bot.strategy.checklist import format_report

            lines += [f"--- example {ex.id}: full checklist at the chosen instant ---", format_report(comp.report), ""]
        elif not comp.would_enter:
            lines.append(f"[{ex.id}] not entered - " + "; ".join(
                f"#{item.number} {item.title}: {item.result.reason}" for item in comp.report.failed_items
            ))

    total = len(comparisons)
    matched = sum(1 for c in comparisons if c.would_enter)
    near = sum(1 for c in comparisons if c.would_enter and c.entry_diff_pips is not None and abs(c.entry_diff_pips) <= tol)
    nodata = sum(1 for c in comparisons if c.status != "ok")
    summary = f"SUMMARY: the bot matched {matched} of {total} examples (would enter)"
    if matched:
        summary += f"; {near} of them within {tol:g} pips of the mentor's entry"
    if nodata:
        summary += f"; {nodata} without M1 data"
    lines.append("")
    lines.append(summary)
    return "\n".join(lines)
