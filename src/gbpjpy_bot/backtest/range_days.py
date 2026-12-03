"""Range-day flags: days whose High-Low range is narrow compared with the recent ATR.

* A "day" is one calendar day in ``session.timezone`` (Israel), Mon-Fri only (``session.trading_days``).
* Days with fewer than ``study.range_days.min_day_candles`` M1 candles are incomplete and not classified.
* ``ATR`` of a day = simple mean of the *true range* of the previous ``atr_period`` classified days
  (true range = max(high-low, |high-previous close|, |low-previous close|)).  The day itself is never part of its
  own ATR; the first ``atr_period`` days have no ATR and are not classified.
* Range day: ``high - low < max_range_to_atr x ATR``.

The day's own range is only known at the end of the day, so this is a **hindsight label** for describing results;
the bot cannot know in the morning that the day will be a range day.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from gbpjpy_bot.config import Config
from gbpjpy_bot.timeutils import get_zoneinfo


@dataclass(frozen=True)
class RangeDays:
    """Daily table and the classification.

    Attributes:
        table: one row per complete trading day: ``high, low, range, true_range, atr, ratio, is_range_day``
            (``is_range_day`` is ``None`` where no ATR exists).
        range_days: dates classified as range days.
        other_days: dates classified as not-range days.
        unclassified_days: complete days without an ATR (warm-up) plus incomplete days.
        mean_atr_pips: mean ATR over the classified days, in pips.
    """

    table: pd.DataFrame
    range_days: frozenset[date]
    other_days: frozenset[date]
    unclassified_days: int
    mean_atr_pips: float


def classify_range_days(m1: pd.DataFrame, cfg: Config) -> RangeDays:
    """Compute :class:`RangeDays` from an M1 frame."""
    settings = cfg.study.range_days
    israel = get_zoneinfo(cfg.session.timezone)
    local = m1.index.tz_convert(israel)
    days = pd.Series(local.date, index=m1.index)
    grouped = m1.groupby(days.to_numpy())
    daily = pd.DataFrame(
        {
            "high": grouped["high"].max(),
            "low": grouped["low"].min(),
            "close": grouped["close"].last(),
            "candles": grouped["close"].size(),
        }
    )
    all_days = len(daily)
    weekday_ok = np.array([d.weekday() in cfg.session.trading_days for d in daily.index])
    complete = daily["candles"].to_numpy() >= settings.min_day_candles
    daily = daily.loc[weekday_ok & complete].copy()
    unclassified = all_days - len(daily)  # incomplete or non-trading days

    daily["range"] = daily["high"] - daily["low"]
    prev_close = daily["close"].shift(1)
    daily["true_range"] = np.maximum.reduce(
        [
            daily["range"].to_numpy(),
            (daily["high"] - prev_close).abs().fillna(0.0).to_numpy(),
            (daily["low"] - prev_close).abs().fillna(0.0).to_numpy(),
        ]
    )
    daily["atr"] = daily["true_range"].shift(1).rolling(settings.atr_period, min_periods=settings.atr_period).mean()
    daily["ratio"] = daily["range"] / daily["atr"]
    known = daily["atr"].notna()
    daily["is_range_day"] = pd.Series(pd.NA, index=daily.index, dtype="object")
    daily.loc[known, "is_range_day"] = (daily.loc[known, "range"] < settings.max_range_to_atr * daily.loc[known, "atr"]).astype(bool)
    unclassified += int((~known).sum())

    flagged = daily.loc[known]
    range_set = frozenset(flagged.index[flagged["is_range_day"].astype(bool)])
    other_set = frozenset(flagged.index[~flagged["is_range_day"].astype(bool)])
    mean_atr = float(flagged["atr"].mean() / cfg.instrument.pip_size) if len(flagged) else float("nan")
    return RangeDays(daily, range_set, other_set, unclassified, mean_atr)
