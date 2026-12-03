"""Tick-volume profile: Point of Control (POC) and value area.

Method
------
* Price is divided into bins of ``bin_size`` (bin ``k`` covers
  ``[k * bin_size, (k + 1) * bin_size)``, anchored at price 0 so bins are
  identical across days).
* Each candle's tick volume is spread **uniformly over the bins its
  high-low range touches** (a candle that spans 4 bins adds a quarter of its
  volume to each).
* **POC** = centre of the highest-volume bin (ties: the bin closest to the
  volume-weighted mean price, then the lower one).
* **Value area**: start at the POC bin and repeatedly add the neighbouring bin
  (above or below) with more volume (tie: above) until at least
  ``value_area_pct`` percent of the total volume is enclosed.

:func:`session_poc` selects the candles of the last *N completed trading days*
(by the configured day time zone) relative to an ``as_of`` instant, so a
profile never contains data from the future.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from gbpjpy_bot.timeutils import timeframe_delta

_BIN_EPS = 1e-6
"""Tolerance (in bin units) so prices sitting exactly on a bin edge are not mis-binned by float noise."""

_TIE_REL_TOL = 1e-9


@dataclass(frozen=True)
class VolumeProfile:
    """A computed volume profile.

    Attributes:
        bin_size: price height of one bin.
        first_bin: integer index of ``volumes[0]`` (its price range starts at ``first_bin * bin_size``).
        volumes: volume per bin, lowest price first.
        poc_price: centre price of the POC bin.
        value_area_low: lower edge of the value area.
        value_area_high: upper edge of the value area.
        total_volume: sum of ``volumes``.
    """

    bin_size: float
    first_bin: int
    volumes: np.ndarray
    poc_price: float
    value_area_low: float
    value_area_high: float
    total_volume: float

    def bin_center(self, offset: int) -> float:
        """Centre price of the bin at array position ``offset``."""
        return (self.first_bin + offset + 0.5) * self.bin_size


@dataclass(frozen=True)
class PocResult:
    """POC of a multi-day window together with the days that were used."""

    poc_price: float
    value_area_low: float
    value_area_high: float
    total_volume: float
    days: tuple[date, ...]
    profile: VolumeProfile


def compute_volume_profile(
    frame: pd.DataFrame, bin_size: float, value_area_pct: float
) -> Optional[VolumeProfile]:
    """Compute the volume profile of ``frame``.

    Args:
        frame: candle frame (uses ``high``, ``low``, ``tick_volume``).
        bin_size: price height of a bin (> 0).
        value_area_pct: percentage (0, 100] of volume the value area must contain.

    Returns:
        The profile, or ``None`` if ``frame`` has no volume.

    Raises:
        ValueError: on invalid ``bin_size`` or ``value_area_pct``.
    """
    if bin_size <= 0:
        raise ValueError("bin_size must be > 0")
    if not 0 < value_area_pct <= 100:
        raise ValueError("value_area_pct must be in (0, 100]")

    volume = frame["tick_volume"].to_numpy(dtype="float64")
    keep = volume > 0
    if not keep.any():
        return None
    volume = volume[keep]
    lows = frame["low"].to_numpy(dtype="float64")[keep]
    highs = frame["high"].to_numpy(dtype="float64")[keep]

    lo_bin = np.floor(lows / bin_size + _BIN_EPS).astype(np.int64)
    hi_bin = np.ceil(highs / bin_size - _BIN_EPS).astype(np.int64) - 1
    hi_bin = np.maximum(hi_bin, lo_bin)  # a flat candle occupies exactly one bin

    first = int(lo_bin.min())
    size = int(hi_bin.max()) - first + 1
    share = volume / (hi_bin - lo_bin + 1)
    # difference array: add `share` over [lo_bin, hi_bin] for every candle in O(n)
    diff = np.zeros(size + 1, dtype="float64")
    np.add.at(diff, lo_bin - first, share)
    np.add.at(diff, hi_bin - first + 1, -share)
    volumes = np.cumsum(diff[:-1])
    volumes[volumes < 0] = 0.0  # float round-off

    total = float(volumes.sum())
    centers = (first + np.arange(size) + 0.5) * bin_size
    poc_idx = _pick_poc(volumes, centers)
    va_lo, va_hi = _value_area(volumes, poc_idx, total * value_area_pct / 100.0)

    return VolumeProfile(
        bin_size=bin_size,
        first_bin=first,
        volumes=volumes,
        poc_price=float(centers[poc_idx]),
        value_area_low=float((first + va_lo) * bin_size),
        value_area_high=float((first + va_hi + 1) * bin_size),
        total_volume=total,
    )


def _pick_poc(volumes: np.ndarray, centers: np.ndarray) -> int:
    """Index of the max-volume bin; ties resolved towards the volume-weighted mean price."""
    peak = volumes.max()
    candidates = np.flatnonzero(np.isclose(volumes, peak, rtol=_TIE_REL_TOL, atol=0.0))
    if len(candidates) == 1:
        return int(candidates[0])
    vwap = float(np.average(centers, weights=volumes))
    distances = np.abs(centers[candidates] - vwap)
    return int(candidates[int(np.argmin(distances))])  # argmin keeps the lower bin on exact ties


def _value_area(volumes: np.ndarray, poc_idx: int, target: float) -> tuple[int, int]:
    """Expand from the POC bin until ``target`` volume is enclosed. Returns inclusive bin offsets."""
    lo = hi = poc_idx
    accumulated = float(volumes[poc_idx])
    last = len(volumes) - 1
    while accumulated < target and (lo > 0 or hi < last):
        up = volumes[hi + 1] if hi < last else -1.0
        down = volumes[lo - 1] if lo > 0 else -1.0
        if up >= down:
            hi += 1
            accumulated += float(volumes[hi])
        else:
            lo -= 1
            accumulated += float(volumes[lo])
    return lo, hi


def session_poc(
    m1: pd.DataFrame,
    as_of: pd.Timestamp,
    *,
    day_tz: ZoneInfo,
    num_days: int,
    bin_size: float,
    value_area_pct: float,
    min_day_bars: int = 0,
    include_current_day: bool = False,
    source_timeframe: str = "M1",
) -> Optional[PocResult]:
    """POC over the last ``num_days`` trading days before (or up to) ``as_of``.

    Only candles that are closed at ``as_of`` are used.  A *day* is a calendar
    date in ``day_tz``; days with fewer than ``min_day_bars`` candles (e.g. the
    short Sunday-evening session) are ignored.

    Args:
        m1: lower-timeframe candle frame (normally M1).
        as_of: tz-aware instant; nothing at/after it is used.
        day_tz: time zone that defines where one day ends and the next begins.
        num_days: how many days to profile (1 = "daily POC").
        bin_size: price bin height.
        value_area_pct: value-area percentage.
        min_day_bars: minimum candles for a *completed* day to count.
        include_current_day: if ``True`` the day containing ``as_of`` (developing
            profile, no minimum bars) counts as one of the ``num_days``;
            if ``False`` only fully completed days are used (no look-ahead).
        source_timeframe: timeframe of ``m1``.

    Returns:
        :class:`PocResult`, or ``None`` if fewer than ``num_days`` qualifying
        days exist or the window has no volume.
    """
    if num_days < 1:
        raise ValueError("num_days must be >= 1")
    cutoff = pd.Timestamp(as_of).tz_convert("UTC") - timeframe_delta(source_timeframe)
    closed = m1.loc[m1.index <= cutoff]
    if closed.empty:
        return None

    local_days = pd.Series(closed.index.tz_convert(day_tz).date, index=closed.index)
    current_day = pd.Timestamp(as_of).tz_convert(day_tz).date()
    counts = local_days.value_counts()

    completed = sorted(
        d for d, n in counts.items() if d < current_day and n >= max(min_day_bars, 1)
    )
    has_current = bool((local_days == current_day).any())
    if include_current_day:
        if not has_current:
            return None
        previous_needed = num_days - 1
        if len(completed) < previous_needed:
            return None
        selected = (completed[-previous_needed:] if previous_needed else []) + [current_day]
    else:
        if len(completed) < num_days:
            return None
        selected = completed[-num_days:]

    window = closed.loc[local_days.isin(selected).to_numpy()]
    profile = compute_volume_profile(window, bin_size, value_area_pct)
    if profile is None:
        return None
    return PocResult(
        poc_price=profile.poc_price,
        value_area_low=profile.value_area_low,
        value_area_high=profile.value_area_high,
        total_volume=profile.total_volume,
        days=tuple(selected),
        profile=profile,
    )
