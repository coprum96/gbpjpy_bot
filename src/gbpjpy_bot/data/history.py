"""Pre-computed multi-timeframe history for fast, look-ahead-free replays.

Resampling the whole M1 history once and slicing it per decision instant gives
exactly the candles that were *closed* at that instant (a bucket is closed when
``open + timeframe <= as_of``), at a tiny fraction of the cost of resampling on
every call.  Used by the backtester and ``compare-examples``.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from gbpjpy_bot.data.resample import resample_ohlcv
from gbpjpy_bot.models import validate_candles
from gbpjpy_bot.timeutils import timeframe_delta


class HistoryCache:
    """Holds the M1 history, its resampled timeframes and memoised daily POC zones.

    Attributes:
        m1: the validated M1 candle frame.
        poc_zones: memo for POC zones keyed by the local trading day (filled by ``build_poc_zones``).
    """

    def __init__(self, m1: pd.DataFrame) -> None:
        validate_candles(m1)
        self.m1 = m1
        self._full: dict[str, pd.DataFrame] = {}
        self.poc_zones: dict[date, list[Any]] = {}

    def m1_between(self, start: pd.Timestamp, as_of: pd.Timestamp) -> pd.DataFrame:
        """M1 candles with ``start <= open`` that are closed at ``as_of``."""
        index = self.m1.index
        low = index.searchsorted(start, side="left")
        high = index.searchsorted(as_of - timeframe_delta("M1"), side="right")
        return self.m1.iloc[low:high]

    def bars(self, timeframe: str, as_of: pd.Timestamp) -> pd.DataFrame:
        """Candles of ``timeframe`` that are fully closed at ``as_of``."""
        if timeframe == "M1":
            return self.m1.iloc[: self.m1.index.searchsorted(as_of - timeframe_delta("M1"), side="right")]
        if timeframe not in self._full:
            self._full[timeframe] = resample_ohlcv(self.m1, timeframe)
        full = self._full[timeframe]
        high = full.index.searchsorted(as_of - timeframe_delta(timeframe), side="right")
        return full.iloc[:high]
