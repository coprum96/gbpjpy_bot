"""Time-zone, timeframe and pip/price conversion helpers.

Conventions used across the project:

* Internally every timestamp is **tz-aware UTC**.
* A candle's timestamp is its **open time** (MetaTrader convention).
  A candle is *closed* at ``open + timeframe duration``.
* The token ``"server"`` for a time zone means "the broker's server clock",
  i.e. ``broker.server_timezone`` from ``config.yaml``.
"""

from __future__ import annotations

from datetime import timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

UTC = timezone.utc
"""UTC tzinfo (the ``UTC`` alias in the ``datetime`` module only exists on Python 3.11+)."""

SERVER_TZ_TOKEN = "server"

TIMEFRAME_MINUTES: dict[str, int] = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
}
"""Supported timeframes and their length in minutes (a fixed MT5 naming scheme, not a strategy parameter)."""


PIP_TOLERANCE = 1e-6
"""Float-noise tolerance (in pips) when a computed pip distance is compared with a configured limit."""


def timeframe_minutes(timeframe: str) -> int:
    """Return the length of ``timeframe`` in minutes.

    Raises:
        ValueError: if the timeframe name is unknown.
    """
    try:
        return TIMEFRAME_MINUTES[timeframe.upper()]
    except KeyError as exc:
        raise ValueError(
            f"Unknown timeframe {timeframe!r}; supported: {sorted(TIMEFRAME_MINUTES)}"
        ) from exc


def timeframe_delta(timeframe: str) -> pd.Timedelta:
    """Return the length of ``timeframe`` as a :class:`pandas.Timedelta`."""
    return pd.Timedelta(minutes=timeframe_minutes(timeframe))


def get_zoneinfo(name: str) -> ZoneInfo:
    """Return a :class:`ZoneInfo` for an IANA name.

    Raises:
        ValueError: if the name is not a valid IANA time zone.
    """
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Unknown time zone {name!r}") from exc


def resolve_timezone(name: str, server_timezone: Optional[str] = None) -> ZoneInfo:
    """Resolve a configured time-zone name, expanding the ``"server"`` token.

    Args:
        name: IANA name, or ``"server"``.
        server_timezone: IANA name of the broker's server clock; required if
            ``name == "server"``.
    """
    if name.lower() == SERVER_TZ_TOKEN:
        if not server_timezone:
            raise ValueError("Time zone 'server' requested but no server_timezone is known")
        return get_zoneinfo(server_timezone)
    return get_zoneinfo(name)


def localize_naive_to_utc(index: pd.DatetimeIndex, tz: ZoneInfo) -> pd.DatetimeIndex:
    """Interpret a tz-naive, ascending index as wall-clock time in ``tz`` and convert to UTC.

    DST gaps are shifted forward; the repeated hour at DST end is resolved by
    pandas' ``"infer"`` mode, which relies on the index being sorted.

    Raises:
        ValueError: if the wall-clock times are ambiguous and cannot be resolved.
    """
    if index.tz is not None:
        return index.tz_convert("UTC")
    try:
        localized = index.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
    except Exception as exc:  # pandas raises several types here (AmbiguousTimeError, ValueError)
        raise ValueError(
            f"Cannot localize timestamps to {tz.key!r}: {exc}. "
            "Export the CSV in UTC or fix duplicated wall-clock times."
        ) from exc
    return localized.tz_convert("UTC")


def to_utc_timestamp(value: "pd.Timestamp | str", assume_tz: ZoneInfo) -> pd.Timestamp:
    """Parse ``value`` into a UTC :class:`pandas.Timestamp`.

    A naive value is interpreted in ``assume_tz``; an aware one is converted.
    """
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize(assume_tz)
    return ts.tz_convert("UTC")


def price_to_pips(price_distance: float, pip_size: float) -> float:
    """Convert a price distance (e.g. ``0.15``) to pips (``15.0``)."""
    return price_distance / pip_size


def pips_to_price(pips: float, pip_size: float) -> float:
    """Convert pips to a price distance (``15`` -> ``0.15`` for pip_size 0.01)."""
    return pips * pip_size


def points_to_pips(points: float, point_size: float, pip_size: float) -> float:
    """Convert MT5 points (e.g. spread column) to pips."""
    return points * point_size / pip_size


def utc_offset_hours(tz: ZoneInfo, at: "pd.Timestamp | None" = None) -> float:
    """Return the UTC offset of ``tz`` (in hours) at instant ``at`` (default: now)."""
    moment = pd.Timestamp.now(tz="UTC") if at is None else pd.Timestamp(at).tz_convert("UTC")
    offset = moment.tz_convert(tz).utcoffset()
    assert offset is not None
    return offset / timedelta(hours=1)
