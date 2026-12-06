"""News blackout from a manually maintained ``news.csv``.

File format (header required, UTF-8)::

    timestamp,currency,impact,title
    2024-01-16 09:30,GBP,high,UK CPI y/y
    2024-01-16T12:00:00+02:00,JPY,high,BoJ rate decision

``timestamp`` without an offset is read in ``news_blackout.file_timezone``.
A missing or malformed file is *fail-safe*: with ``missing_file_action: block``
no entry is allowed until the file is fixed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from gbpjpy_bot.config import NewsBlackoutCfg
from gbpjpy_bot.models import CheckResult
from gbpjpy_bot.timeutils import get_zoneinfo, to_utc_timestamp

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("timestamp", "currency", "impact")


@dataclass(frozen=True)
class NewsEvent:
    """One calendar event."""

    time: pd.Timestamp  # UTC
    currency: str  # upper case
    impact: str  # lower case
    title: str


@dataclass(frozen=True)
class NewsCalendar:
    """Loaded events, or the reason they could not be loaded."""

    events: tuple[NewsEvent, ...] = ()
    error: Optional[str] = None


def load_news(path: Path, cfg: NewsBlackoutCfg) -> NewsCalendar:
    """Read the news file; never raises (errors are returned in ``NewsCalendar.error``)."""
    if not path.is_file():
        return NewsCalendar(error=f"news file not found: {path.name}")
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        frame.columns = [str(c).strip().lower() for c in frame.columns]
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            return NewsCalendar(error=f"{path.name}: missing columns {missing}")
        tz = get_zoneinfo(cfg.file_timezone)
        events = []
        for number, row in enumerate(frame.to_dict("records"), start=2):
            if not any(str(v).strip() for v in row.values()):
                continue
            try:
                when = to_utc_timestamp(str(row["timestamp"]).strip(), tz)
            except (ValueError, TypeError) as exc:
                return NewsCalendar(error=f"{path.name} line {number}: bad timestamp {row['timestamp']!r} ({exc})")
            events.append(
                NewsEvent(
                    when,
                    str(row["currency"]).strip().upper(),
                    str(row["impact"]).strip().lower(),
                    str(row.get("title", "")).strip(),
                )
            )
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        return NewsCalendar(error=f"{path.name}: unreadable ({exc})")
    return NewsCalendar(tuple(sorted(events, key=lambda e: e.time)))


def check_news_blackout(as_of: pd.Timestamp, calendar: NewsCalendar, cfg: NewsBlackoutCfg) -> CheckResult:
    """``passed`` is ``True`` when entries are allowed (NOT inside a blackout).

    Args:
        as_of: tz-aware instant of the decision.
        calendar: result of :func:`load_news`.
        cfg: ``news_blackout`` settings.
    """
    if not cfg.enabled:
        return CheckResult(True, "news blackout disabled")
    if calendar.error is not None:
        if cfg.missing_file_action == "block":
            return CheckResult(False, f"news calendar unavailable, blocking entries: {calendar.error}")
        return CheckResult(True, f"news calendar unavailable (ignored): {calendar.error}")

    now = pd.Timestamp(as_of).tz_convert("UTC")
    before = pd.Timedelta(minutes=cfg.minutes_before)
    after = pd.Timedelta(minutes=cfg.minutes_after)
    currencies = {c.upper() for c in cfg.currencies}
    impacts = {i.lower() for i in cfg.impacts}
    for event in calendar.events:
        if event.currency not in currencies or event.impact not in impacts:
            continue
        if event.time - before <= now <= event.time + after:
            return CheckResult(
                False,
                f"news blackout: {event.currency} {event.impact} '{event.title}' at {event.time:%Y-%m-%d %H:%M} UTC "
                f"(-{cfg.minutes_before}/+{cfg.minutes_after} min)",
            )
    return CheckResult(True, "no relevant news within the blackout window")


def nearby_news_label(
    as_of: pd.Timestamp,
    calendar: NewsCalendar,
    cfg: NewsBlackoutCfg,
    *,
    minutes: int,
) -> str:
    """Return a compact label of nearby high-impact news (log-only; never filters).

    Empty string when disabled, calendar missing, or nothing is within ``minutes``.
    """
    if minutes <= 0 or calendar.error is not None or not calendar.events:
        return ""
    now = pd.Timestamp(as_of).tz_convert("UTC")
    window = pd.Timedelta(minutes=minutes)
    currencies = {c.upper() for c in cfg.currencies}
    impacts = {i.lower() for i in cfg.impacts}
    labels: list[str] = []
    for event in calendar.events:
        if event.currency not in currencies or event.impact not in impacts:
            continue
        if abs(event.time - now) <= window:
            title = event.title or event.currency
            labels.append(f"{event.currency}:{title}@{event.time:%H:%M}UTC")
    return "; ".join(labels)
