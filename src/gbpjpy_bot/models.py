"""Shared data structures and the canonical candle DataFrame schema.

A *candle frame* is a :class:`pandas.DataFrame` with

* index: tz-aware UTC :class:`~pandas.DatetimeIndex` of candle **open** times,
  strictly increasing, unique;
* columns (see :data:`CANDLE_COLUMNS`): ``open, high, low, close`` (price),
  ``tick_volume`` (number of ticks), ``spread`` (MT5 points, 0 = unknown).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

Direction = Literal["long", "short"]
"""Trade direction."""


def opposite(direction: Direction) -> Direction:
    """Return the opposite trade direction."""
    return "short" if direction == "long" else "long"


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one checklist item.

    Attributes:
        passed: whether the item is satisfied.
        reason: human-readable explanation (always filled, pass or fail).
    """

    passed: bool
    reason: str


CANDLE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "tick_volume", "spread")
PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")


def empty_candles() -> pd.DataFrame:
    """Return an empty, correctly-typed candle frame."""
    frame = pd.DataFrame(
        {
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "tick_volume": pd.Series(dtype="float64"),
            "spread": pd.Series(dtype="float64"),
        }
    )
    frame.index = pd.DatetimeIndex([], tz="UTC", name="time")
    return frame


def validate_candles(frame: pd.DataFrame) -> None:
    """Check that ``frame`` satisfies the candle-frame contract.

    Raises:
        ValueError: with a description of the first violated rule.
    """
    missing = [c for c in CANDLE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Candle frame is missing columns: {missing}")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("Candle frame index must be a tz-aware DatetimeIndex (UTC)")
    if str(frame.index.tz) != "UTC":
        raise ValueError(f"Candle frame index must be UTC, got {frame.index.tz}")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError("Candle frame index must be strictly increasing and unique")
    if len(frame) == 0:
        return
    prices = frame[list(PRICE_COLUMNS)]
    if prices.isna().any().any():
        raise ValueError("Candle frame contains NaN prices")
    if (prices <= 0).any().any():
        raise ValueError("Candle frame contains non-positive prices")
    bad = (
        (frame["high"] < frame[["open", "close", "low"]].max(axis=1))
        | (frame["low"] > frame[["open", "close", "high"]].min(axis=1))
    )
    if bad.any():
        first = frame.index[bad.to_numpy()][0]
        raise ValueError(f"Inconsistent OHLC (high/low do not bound open/close) at {first}")


@dataclass(frozen=True)
class Trade:
    """One simulated, closed trade."""

    number: int
    direction: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry: float
    sl: float
    tp: float
    exit_price: float
    outcome: str
    be_moved: bool
    lot: float
    sl_pips: float
    tp_pips: float
    planned_rr: float
    pnl_pips: float
    pnl_usd: float
    risk_usd: float
    r_multiple: float
    window: str
    hour_israel: int
    sweep_bonus: bool
    zone: str
