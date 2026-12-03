"""Impulse / pullback structure on the direction timeframe (M5).

For a **long**: the *impulse extreme* is the highest high among the last
``impulse_lookback_bars`` closed M5 candles; the *impulse start* is the lowest
low at or before it; the *pullback extreme* is the lowest M1 low printed after
the extreme candle closed.  Shorts are the mirror image.

The same object feeds the PSY/POC zone touch window, the M5 confirmation, the
stop-loss, and the no-chase rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from gbpjpy_bot.models import Direction
from gbpjpy_bot.timeutils import PIP_TOLERANCE, timeframe_delta


@dataclass(frozen=True)
class Structure:
    """Latest impulse and the pullback that followed it.

    Attributes:
        valid: ``True`` if an impulse of at least ``min_impulse_pips`` was found.
        reason: explanation (why invalid, or a summary).
        direction: trade direction the structure was built for.
        timeframe: timeframe of the impulse candles.
        extreme_price: impulse extreme (high for long, low for short).
        extreme_time: open time of the candle holding the extreme.
        start_price: impulse start (low for long, high for short).
        impulse_pips: size of the impulse.
        window_start: first instant after the extreme candle closed.
        pullback_price: deepest price since ``window_start`` (equals ``extreme_price`` if none).
        pullback_time: open time of the M1 candle holding it.
        pullback_pips: distance from the extreme to the pullback extreme.
        pullback_pct: ``pullback_pips / impulse_pips * 100``.
    """

    valid: bool
    reason: str
    direction: Direction
    timeframe: str
    extreme_price: float = float("nan")
    extreme_time: Optional[pd.Timestamp] = None
    start_price: float = float("nan")
    impulse_pips: float = 0.0
    window_start: Optional[pd.Timestamp] = None
    pullback_price: float = float("nan")
    pullback_time: Optional[pd.Timestamp] = None
    pullback_pips: float = 0.0
    pullback_pct: float = 0.0


def find_structure(
    bars: pd.DataFrame,
    m1: pd.DataFrame,
    direction: Direction,
    *,
    timeframe: str,
    lookback_bars: int,
    min_impulse_pips: float,
    pip_size: float,
) -> Structure:
    """Locate the latest impulse in ``bars`` and the pullback in ``m1``.

    Args:
        bars: closed candles of ``timeframe`` (e.g. M5).
        m1: closed M1 candles (used for the exact pullback extreme).
        direction: ``"long"`` or ``"short"``.
        timeframe: timeframe of ``bars``.
        lookback_bars: how many of the latest bars are scanned.
        min_impulse_pips: smallest impulse that counts.
        pip_size: price value of one pip.
    """
    recent = bars.iloc[-lookback_bars:]
    if len(recent) < 2:
        return Structure(False, f"only {len(recent)} {timeframe} candles available", direction, timeframe)

    highs = recent["high"].to_numpy(dtype="float64")
    lows = recent["low"].to_numpy(dtype="float64")
    if direction == "long":
        extreme_pos = int(np.flatnonzero(highs == highs.max())[-1])
        extreme_price = float(highs[extreme_pos])
        start_price = float(lows[: extreme_pos + 1].min())
        impulse_pips = (extreme_price - start_price) / pip_size
    else:
        extreme_pos = int(np.flatnonzero(lows == lows.min())[-1])
        extreme_price = float(lows[extreme_pos])
        start_price = float(highs[: extreme_pos + 1].max())
        impulse_pips = (start_price - extreme_price) / pip_size

    if impulse_pips + PIP_TOLERANCE < min_impulse_pips:
        return Structure(
            False,
            f"no {timeframe} impulse >= {min_impulse_pips:g} pips in the last {len(recent)} candles "
            f"(best {impulse_pips:.1f})",
            direction,
            timeframe,
        )

    extreme_time = recent.index[extreme_pos]
    window_start = extreme_time + timeframe_delta(timeframe)
    after = m1.loc[m1.index >= window_start]
    if after.empty:
        pullback_price, pullback_time, pullback_pips = extreme_price, None, 0.0
    elif direction == "long":
        pos = int(np.argmin(after["low"].to_numpy(dtype="float64")))
        pullback_price = float(after["low"].iloc[pos])
        pullback_time = after.index[pos]
        pullback_pips = max(0.0, (extreme_price - pullback_price) / pip_size)
    else:
        pos = int(np.argmax(after["high"].to_numpy(dtype="float64")))
        pullback_price = float(after["high"].iloc[pos])
        pullback_time = after.index[pos]
        pullback_pips = max(0.0, (pullback_price - extreme_price) / pip_size)

    pct = pullback_pips / impulse_pips * 100.0
    return Structure(
        valid=True,
        reason=(
            f"{timeframe} impulse {impulse_pips:.1f} pips ({start_price:.3f} -> {extreme_price:.3f}), "
            f"pullback {pullback_pips:.1f} pips ({pct:.0f}%)"
        ),
        direction=direction,
        timeframe=timeframe,
        extreme_price=extreme_price,
        extreme_time=extreme_time,
        start_price=start_price,
        impulse_pips=impulse_pips,
        window_start=window_start,
        pullback_price=pullback_price,
        pullback_time=pullback_time,
        pullback_pips=pullback_pips,
        pullback_pct=pct,
    )
