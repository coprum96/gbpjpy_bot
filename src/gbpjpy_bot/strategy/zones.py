"""PSY zones, POC zones, zone touches and the "worked off" state.

* **PSY zones**: levels every ``instrument.psy_step_price`` (0.25 -> x.000/.250/.500/.750),
  each widened by ``psy_zones.half_width_pips`` on both sides.
* **POC zones**: previous-day POC and the multi-day POC (``poc.*``), widened by
  ``poc.half_width_pips``.
* **Touch**: any candle range overlapping the zone band (plus an optional
  tolerance, ``psy_zones.max_distance_to_zone_pips``).
* **Worked off** (per trade direction): price approached the zone from the trade
  side, touched it, and an M5 candle then closed back on the trade side.  A zone
  is "worked off" for the *current* setup if such an episode completed **before**
  the touch that belongs to the current pullback - the first reaction is
  tradeable, later retests are not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from gbpjpy_bot.config import Config, WorkedOffCfg
from gbpjpy_bot.indicators.volume_profile import session_poc
from gbpjpy_bot.models import Direction
from gbpjpy_bot.timeutils import resolve_timezone

_LEVEL_DECIMALS = 6
_LEVEL_EPS = 1e-9


@dataclass(frozen=True)
class Zone:
    """A price band.

    Attributes:
        source: ``"psy"`` or ``"poc"`` (used by ``take_profit.target_source``).
        label: human-readable name.
        center: PSY level / POC price.
        low: lower edge.
        high: upper edge.
    """

    source: str
    label: str
    center: float
    low: float
    high: float

    def overlaps(self, low: float, high: float, tolerance: float = 0.0) -> bool:
        """Whether a candle range ``[low, high]`` touches the zone (with ``tolerance``)."""
        return low <= self.high + tolerance and high >= self.low - tolerance

    def tp_edge(self, direction: Direction, mode: str) -> float:
        """Price used as take-profit for a zone ahead of a trade.

        ``"near"`` is the edge price meets first (lower edge for longs, upper for shorts).
        """
        if mode == "center":
            return self.center
        near = self.low if direction == "long" else self.high
        far = self.high if direction == "long" else self.low
        return near if mode == "near" else far


@dataclass(frozen=True)
class ZoneTouch:
    """A zone touched during the current pullback."""

    zone: Zone
    first_touch_time: pd.Timestamp


def build_psy_zones(price_low: float, price_high: float, cfg: Config) -> list[Zone]:
    """All PSY zones whose level lies in ``[price_low, price_high]`` (inclusive of one step each side)."""
    if not cfg.psy_zones.enabled:
        return []
    step = cfg.instrument.psy_step_price
    half = cfg.psy_zones.half_width_pips * cfg.instrument.pip_size
    first = math.floor(price_low / step + _LEVEL_EPS)
    last = math.ceil(price_high / step - _LEVEL_EPS)
    zones = []
    for k in range(first, last + 1):
        center = round(k * step, _LEVEL_DECIMALS)
        zones.append(
            Zone("psy", f"PSY {center:.3f}", center, round(center - half, _LEVEL_DECIMALS), round(center + half, _LEVEL_DECIMALS))
        )
    return zones


def build_poc_zones(
    m1: pd.DataFrame,
    as_of: pd.Timestamp,
    cfg: Config,
    memo: Optional[dict] = None,
) -> list[Zone]:
    """Daily and multi-day POC zones as known at ``as_of`` (no look-ahead).

    Args:
        m1: closed M1 candles.
        as_of: decision instant.
        cfg: configuration.
        memo: optional dict (``HistoryCache.poc_zones``).  When the profiles only use
            completed days (``poc.daily.use_previous_day``), the zones cannot change within
            a trading day, so they are computed once per day and reused.
    """
    if not cfg.poc.enabled:
        return []
    pip = cfg.instrument.pip_size
    day_tz = resolve_timezone(cfg.poc.day_timezone, cfg.broker.server_timezone)
    day_key = pd.Timestamp(as_of).tz_convert(day_tz).date()
    memoise = memo is not None and cfg.poc.daily.use_previous_day
    if memoise and day_key in memo:  # type: ignore[operator]
        return list(memo[day_key])  # type: ignore[index]
    half = cfg.poc.half_width_pips * pip
    common = dict(
        day_tz=day_tz,
        bin_size=cfg.poc.price_bin_pips * pip,
        value_area_pct=cfg.poc.value_area_pct,
        min_day_bars=cfg.poc.min_day_bars,
    )
    zones: list[Zone] = []
    if cfg.poc.daily.enabled:
        daily = session_poc(
            m1, as_of, num_days=1, include_current_day=not cfg.poc.daily.use_previous_day, **common
        )
        if daily is not None:
            zones.append(_poc_zone("POC daily", daily.poc_price, half))
    if cfg.poc.secondary.enabled:
        days = cfg.poc.secondary.lookback_days
        secondary = session_poc(m1, as_of, num_days=days, include_current_day=False, **common)
        if secondary is not None:
            zones.append(_poc_zone(f"POC {days}d", secondary.poc_price, half))
    if memoise:
        memo[day_key] = list(zones)  # type: ignore[index]
    return zones


def _poc_zone(name: str, price: float, half: float) -> Zone:
    return Zone("poc", f"{name} {price:.3f}", price, price - half, price + half)


def select_entry_zone(
    zones: list[Zone],
    m1_window: pd.DataFrame,
    pullback_price: float,
    tolerance: float,
) -> Optional[ZoneTouch]:
    """Pick the zone touched by ``m1_window`` that lies closest to the pullback extreme.

    Args:
        zones: candidate zones.
        m1_window: closed M1 candles of the current pullback.
        pullback_price: deepest price of the pullback.
        tolerance: extra price distance within which a zone still counts as touched.

    Returns:
        :class:`ZoneTouch` with the first touching candle, or ``None``.
    """
    if m1_window.empty:
        return None
    lows = m1_window["low"].to_numpy(dtype="float64")
    highs = m1_window["high"].to_numpy(dtype="float64")
    best: Optional[ZoneTouch] = None
    best_distance = float("inf")
    for zone in zones:
        mask = (lows <= zone.high + tolerance) & (highs >= zone.low - tolerance)
        if not mask.any():
            continue
        distance = abs(zone.center - pullback_price)
        if distance < best_distance:
            best_distance = distance
            best = ZoneTouch(zone, m1_window.index[int(np.argmax(mask))])
    return best


def worked_off_episodes(
    zone: Zone,
    direction: Direction,
    candles: pd.DataFrame,
    cfg: WorkedOffCfg,
    tolerance: float = 0.0,
    limit: Optional[int] = None,
) -> list[pd.Timestamp]:
    """Open times of the candles that completed a "worked off" episode (touch of the zone and a close back), in order.

    An episode starts when a candle overlaps the zone after the previous candle
    closed on the trade side (above the zone for longs, below for shorts); it
    completes when a candle closes back on the trade side.  After a completed
    episode the search starts over, so a later touch counts as a new episode.

    Args:
        zone: the zone.
        direction: trade direction.
        candles: closed candles (``worked_off.confirm_timeframe``) *before* the current touch.
        cfg: ``psy_zones.worked_off`` settings.
        tolerance: touch tolerance in price.
        limit: stop after this many episodes (``None`` = all).
    """
    episodes: list[pd.Timestamp] = []
    in_touch = False
    previous_close: Optional[float] = None
    for time, row in zip(candles.index, candles.itertuples(index=False)):
        overlap = zone.overlaps(row.low, row.high, tolerance)
        if previous_close is not None and not in_touch:
            from_trade_side = (
                previous_close > zone.high if direction == "long" else previous_close < zone.low
            )
            if (overlap and from_trade_side) or (not cfg.touch_required and from_trade_side):
                in_touch = True
        previous_close = float(row.close)
        if not in_touch:
            continue
        closed_back = row.close > zone.high if direction == "long" else row.close < zone.low
        if closed_back or not cfg.confirm_close_on_trade_side:
            episodes.append(time)
            in_touch = False
            if limit is not None and len(episodes) >= limit:
                break
    return episodes


def worked_off_before(
    zone: Zone,
    direction: Direction,
    candles: pd.DataFrame,
    cfg: WorkedOffCfg,
    tolerance: float = 0.0,
) -> Optional[pd.Timestamp]:
    """Open time of the candle that first completed a "worked off" episode, if any (see :func:`worked_off_episodes`)."""
    found = worked_off_episodes(zone, direction, candles, cfg, tolerance, limit=1)
    return found[0] if found else None


def worked_off_with_tolerance(
    zone: Zone,
    direction: Direction,
    candles: pd.DataFrame,
    cfg: WorkedOffCfg,
    tolerance: float = 0.0,
) -> Optional[pd.Timestamp]:
    """The zone counts as worked off only after MORE than ``cfg.max_prior_touches`` completed episodes.

    ``max_prior_touches = 0`` (strict) is the original rule: the first completed episode already blocks the zone.
    Returns the time of the episode that exceeded the tolerance, or ``None`` if the zone may still be used.
    """
    needed = cfg.max_prior_touches + 1
    found = worked_off_episodes(zone, direction, candles, cfg, tolerance, limit=needed)
    return found[needed - 1] if len(found) >= needed else None
