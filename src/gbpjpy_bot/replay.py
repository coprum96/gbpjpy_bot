"""Offline replay: evaluate the checklist at any historical M1 candle.

Used by the ``replay-at`` command.  Everything is computed from CSV history
only - no broker, no orders.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from gbpjpy_bot.config import Config
from gbpjpy_bot.data.csv_loader import load_candles_csv
from gbpjpy_bot.models import Direction
from gbpjpy_bot.strategy.checklist import ChecklistReport, evaluate_checklist
from gbpjpy_bot.strategy.context import build_context
from gbpjpy_bot.strategy.news import load_news
from gbpjpy_bot.timeutils import get_zoneinfo, resolve_timezone, timeframe_delta, to_utc_timestamp


def load_replay_candles(cfg: Config, csv_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Load the M1 history configured in ``csv_data`` (or ``csv_path`` if given)."""
    path = Path(csv_path) if csv_path is not None else cfg.resolve_path(cfg.csv_data.m1)
    tz = resolve_timezone(cfg.csv_data.timezone, cfg.broker.server_timezone)
    return load_candles_csv(path, tz)


def parse_user_timestamp(text: str, cfg: Config, tz_name: Optional[str] = None) -> pd.Timestamp:
    """Parse a timestamp typed by the user into UTC.

    A string without a UTC offset is read in ``tz_name`` (default: the session
    time zone, ``Asia/Jerusalem``); ``"server"`` and ``"UTC"`` are accepted too.

    Raises:
        ValueError: on unparsable input or an unknown time zone.
    """
    zone = resolve_timezone(tz_name or cfg.session.timezone, cfg.broker.server_timezone)
    return to_utc_timestamp(text, zone)


def replay_at(
    cfg: Config,
    m1: pd.DataFrame,
    candle_time: pd.Timestamp,
    *,
    direction: Optional[Direction] = None,
) -> ChecklistReport:
    """Run the 10-point checklist right after the M1 candle stamped ``candle_time`` closed.

    Args:
        cfg: configuration.
        m1: full M1 history.
        candle_time: open time (UTC) of the last candle the bot is allowed to see.
        direction: optional forced direction (default: the H1 trend).

    Raises:
        ValueError: if ``m1`` has no candle opening at ``candle_time``.
    """
    if candle_time not in m1.index:
        before = m1.index[m1.index <= candle_time]
        after = m1.index[m1.index >= candle_time]
        hints = []
        if len(before):
            hints.append(f"previous {before[-1]:%Y-%m-%d %H:%M} UTC")
        if len(after):
            hints.append(f"next {after[0]:%Y-%m-%d %H:%M} UTC")
        raise ValueError(f"no M1 candle opens at {candle_time:%Y-%m-%d %H:%M} UTC ({', '.join(hints) or 'file is empty'})")

    as_of = candle_time + timeframe_delta("M1")
    news = load_news(cfg.resolve_path(cfg.news_blackout.file), cfg.news_blackout)
    ctx = build_context(cfg, m1, as_of, news=news, direction=direction)
    return evaluate_checklist(ctx)


def describe_instant(cfg: Config, candle_time: pd.Timestamp) -> str:
    """The same instant in UTC, broker server time and Israel time (for the report header)."""
    server = candle_time.tz_convert(get_zoneinfo(cfg.broker.server_timezone))
    israel = candle_time.tz_convert(get_zoneinfo(cfg.session.timezone))
    return (
        f"{candle_time:%Y-%m-%d %H:%M} UTC | {server:%H:%M} server ({cfg.broker.server_timezone}) | "
        f"{israel:%H:%M} {cfg.session.timezone}"
    )
