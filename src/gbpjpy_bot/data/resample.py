"""Build higher-timeframe candles (M5, M15, H1 ...) from M1 candles.

Buckets are aligned to the UTC epoch, which coincides with the broker's
M5/M15/H1/H4 boundaries because server time zones differ from UTC by whole
hours.  Only **closed** candles are returned, so a strategy can never see a
bar that is still forming (no look-ahead).
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from gbpjpy_bot.models import CANDLE_COLUMNS, empty_candles, validate_candles
from gbpjpy_bot.timeutils import timeframe_delta

_AGGREGATION = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "tick_volume": "sum",
    "spread": "last",  # spread at the close of the bar is what matters for decisions
}


def closed_bars(frame: pd.DataFrame, timeframe: str, as_of: pd.Timestamp) -> pd.DataFrame:
    """Return the candles of ``frame`` that are fully closed at instant ``as_of``.

    A candle opening at ``t`` is closed when ``t + timeframe <= as_of``.

    Args:
        frame: candle frame whose rows are ``timeframe`` candles.
        timeframe: timeframe of ``frame`` (e.g. ``"M5"``).
        as_of: tz-aware instant.
    """
    cutoff = pd.Timestamp(as_of).tz_convert("UTC") - timeframe_delta(timeframe)
    return frame.loc[frame.index <= cutoff]


def resample_ohlcv(
    frame: pd.DataFrame,
    timeframe: str,
    *,
    source_timeframe: str = "M1",
    as_of: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Aggregate ``frame`` (``source_timeframe`` candles) into ``timeframe`` candles.

    Only candles that are complete at ``as_of`` are returned.  When ``as_of`` is
    omitted it is taken to be the end of the last source candle, so the last,
    still-forming bucket is dropped.  Source candles stamped after ``as_of`` are
    ignored.  Buckets without any source candle (weekends, gaps) do not appear.

    Args:
        frame: validated candle frame of ``source_timeframe`` candles.
        timeframe: target timeframe, a multiple of the source timeframe.
        source_timeframe: timeframe of ``frame`` (default ``"M1"``).
        as_of: tz-aware instant to evaluate at.

    Returns:
        Candle frame indexed by bucket open time (UTC).

    Raises:
        ValueError: if the target is not a multiple of the source timeframe.
    """
    validate_candles(frame)
    src = timeframe_delta(source_timeframe)
    dst = timeframe_delta(timeframe)
    if dst % src != pd.Timedelta(0):
        raise ValueError(f"{timeframe} is not a multiple of {source_timeframe}")
    if frame.empty:
        return empty_candles()
    if dst == src:
        return closed_bars(frame, timeframe, as_of) if as_of is not None else frame.copy()

    if as_of is None:
        data_end = frame.index[-1] + src
    else:
        data_end = pd.Timestamp(as_of).tz_convert("UTC")
        frame = closed_bars(frame, source_timeframe, data_end)
        if frame.empty:
            return empty_candles()

    buckets = frame.index.floor(f"{int(dst / pd.Timedelta(minutes=1))}min")
    grouped = frame.groupby(buckets, sort=True).agg(_AGGREGATION)
    complete = (grouped.index + dst) <= data_end
    result = grouped.loc[complete, list(CANDLE_COLUMNS)].astype("float64")
    result.index.name = "time"
    return result
