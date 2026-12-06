"""London / Asian / New York range-breakout signals (lab strategy, separate from the engulfing checklist).

For each Israel trading day and each enabled session:

1. Build the range high/low from M1 bars whose open falls in ``[range_start, range_end)``.
2. Skip the day/session when the range is outside ``[min_range_pips, max_range_pips]``.
3. Take the first M5 close beyond the range in the entry window (long above high, short below low).
4. Optional M15 EMA slope filter.
5. Stop = opposite side of the range, capped at ``max_sl_pips``; take-profit = ``fixed_r`` x risk.
6. Force-close at ``close_at`` (Israel) if still open.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from gbpjpy_bot.config import RangeBreakoutCfg, RangeBreakoutSessionCfg
from gbpjpy_bot.data.resample import resample_ohlcv
from gbpjpy_bot.models import Direction
from gbpjpy_bot.timeutils import get_zoneinfo, timeframe_delta

_EPS = 1e-9


@dataclass(frozen=True)
class RangeBreakoutSignal:
    """One breakout candidate (before simulation)."""

    day: date
    session: str
    direction: Direction
    range_high: float
    range_low: float
    range_pips: float
    signal_time: pd.Timestamp
    """UTC instant of the M5 close that confirmed the breakout."""
    entry: float
    """Fill price estimate (bid close for short, ask = close+spread for long) at the signal M1 bar."""
    sl: float
    tp: float
    sl_pips: float
    tp_pips: float
    rr: float
    m1_index: int
    """Index in the M1 frame of the last minute of the confirming M5 candle."""
    close_at: pd.Timestamp
    """UTC instant of the session's forced flat time on this Israel day."""


def _local_day_bounds(day: date, zone) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(datetime.combine(day, time(0, 0)), tz=zone).tz_convert("UTC")
    end = start + pd.Timedelta(days=1)
    return start, end


def _clock_on_day(day: date, clock: time, zone) -> pd.Timestamp:
    return pd.Timestamp(datetime.combine(day, clock), tz=zone).tz_convert("UTC")


def ema_last_slope(closes: pd.Series, period: int) -> Optional[float]:
    """``EMA[-1] - EMA[-2]`` of ``closes``, or ``None`` when there is not enough history."""
    if len(closes) < period + 1:
        return None
    ema = closes.ewm(span=period, adjust=False).mean()
    return float(ema.iloc[-1] - ema.iloc[-2])


def _trend_allows(direction: Direction, m15: pd.DataFrame, as_of: pd.Timestamp, period: int) -> bool:
    closed = m15.loc[m15.index + timeframe_delta("M15") <= as_of]
    slope = ema_last_slope(closed["close"], period)
    if slope is None:
        return False
    return slope > 0 if direction == "long" else slope < 0


def _range_of(window: pd.DataFrame) -> tuple[float, float]:
    return float(window["high"].max()), float(window["low"].min())


def plan_levels(
    direction: Direction,
    entry: float,
    range_high: float,
    range_low: float,
    *,
    max_sl_pips: float,
    fixed_r: float,
    pip_size: float,
) -> tuple[float, float, float, float, float]:
    """Return ``(sl, tp, sl_pips, tp_pips, rr)`` with the stop capped at ``max_sl_pips``."""
    if direction == "long":
        raw_sl = range_low
        raw_pips = (entry - raw_sl) / pip_size
        sl_pips = min(raw_pips, max_sl_pips)
        sl = entry - sl_pips * pip_size
        tp = entry + fixed_r * sl_pips * pip_size
    else:
        raw_sl = range_high
        raw_pips = (raw_sl - entry) / pip_size
        sl_pips = min(raw_pips, max_sl_pips)
        sl = entry + sl_pips * pip_size
        tp = entry - fixed_r * sl_pips * pip_size
    tp_pips = abs(tp - entry) / pip_size
    return sl, tp, sl_pips, tp_pips, fixed_r


def _fill_price(direction: Direction, close: float, spread_price: float) -> float:
    return close + spread_price if direction == "long" else close


def scan_day_session(
    m1: pd.DataFrame,
    m5: pd.DataFrame,
    m15: Optional[pd.DataFrame],
    day: date,
    session: RangeBreakoutSessionCfg,
    cfg: RangeBreakoutCfg,
    *,
    pip_size: float,
    point_size: float,
    simulated_spread_pips: float,
) -> Optional[RangeBreakoutSignal]:
    """First valid breakout of ``session`` on Israel ``day``, or ``None``."""
    zone = get_zoneinfo(cfg.timezone)
    day_start, day_end = _local_day_bounds(day, zone)
    range_lo = _clock_on_day(day, session.range_start, zone)
    range_hi = _clock_on_day(day, session.range_end, zone)
    entry_lo = _clock_on_day(day, session.entry_start, zone)
    entry_hi = _clock_on_day(day, session.entry_end, zone)
    close_at = _clock_on_day(day, session.close_at, zone)

    range_bars = m1.loc[(m1.index >= range_lo) & (m1.index < range_hi)]
    if range_bars.empty:
        return None
    high, low = _range_of(range_bars)
    range_pips = (high - low) / pip_size
    if range_pips + _EPS < cfg.min_range_pips or range_pips - _EPS > cfg.max_range_pips:
        return None

    entry_bars = m5.loc[(m5.index >= entry_lo) & (m5.index < entry_hi)]
    # Only fully closed M5 candles whose close instant is still inside the entry window.
    delta = timeframe_delta(cfg.entry_timeframe)
    for open_time, row in entry_bars.iterrows():
        close_time = open_time + delta
        if close_time > entry_hi or close_time > close_at:
            break
        close = float(row.close)
        direction: Optional[Direction]
        if close > high + _EPS:
            direction = "long"
        elif close < low - _EPS:
            direction = "short"
        else:
            continue
        if cfg.trend_filter.enabled:
            if m15 is None or not _trend_allows(direction, m15, close_time, cfg.trend_filter.ema_period):
                continue
        # M1 bar that carries this M5 close = last minute of the bucket.
        m1_time = close_time - timeframe_delta("M1")
        if m1_time not in m1.index:
            # fall back to the last M1 strictly before close_time
            pos = m1.index.searchsorted(close_time, side="left") - 1
            if pos < 0:
                continue
            m1_time = m1.index[pos]
        m1_index = int(m1.index.get_loc(m1_time))
        spread_points = float(m1["spread"].iloc[m1_index])
        spread_price = (
            spread_points * point_size
            if spread_points > 0
            else simulated_spread_pips * pip_size
        )
        entry = _fill_price(direction, float(m1["close"].iloc[m1_index]), spread_price)
        sl, tp, sl_pips, tp_pips, rr = plan_levels(
            direction,
            entry,
            high,
            low,
            max_sl_pips=cfg.max_sl_pips,
            fixed_r=cfg.fixed_r,
            pip_size=pip_size,
        )
        if sl_pips <= 0:
            continue
        return RangeBreakoutSignal(
            day=day,
            session=session.name,
            direction=direction,
            range_high=high,
            range_low=low,
            range_pips=range_pips,
            signal_time=close_time,
            entry=entry,
            sl=sl,
            tp=tp,
            sl_pips=sl_pips,
            tp_pips=tp_pips,
            rr=rr,
            m1_index=m1_index,
            close_at=close_at,
        )
    return None


def israel_trading_days(m1: pd.DataFrame, timezone: str, trading_weekdays: set[int]) -> list[date]:
    """Distinct Israel calendar days present in ``m1`` that are trading weekdays."""
    zone = get_zoneinfo(timezone)
    local = m1.index.tz_convert(zone)
    days = sorted({ts.date() for ts in local})
    return [d for d in days if d.weekday() in trading_weekdays]


def collect_signals(
    m1: pd.DataFrame,
    cfg: RangeBreakoutCfg,
    *,
    pip_size: float,
    point_size: float,
    simulated_spread_pips: float,
    trading_weekdays: Optional[set[int]] = None,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> list[RangeBreakoutSignal]:
    """Scan ``m1`` for range-breakout signals (no simulation yet).

    ``start`` / ``end`` bound the signal time (UTC); use the study's first-part end so the hold-out stays untouched.
    """
    weekdays = trading_weekdays if trading_weekdays is not None else {0, 1, 2, 3, 4}
    m5 = resample_ohlcv(m1, cfg.entry_timeframe)
    m15 = resample_ohlcv(m1, cfg.trend_filter.timeframe) if cfg.trend_filter.enabled else None
    signals: list[RangeBreakoutSignal] = []
    for day in israel_trading_days(m1, cfg.timezone, weekdays):
        day_signals: list[RangeBreakoutSignal] = []
        for name in cfg.sessions_enabled:
            session = cfg.sessions[name]
            found = scan_day_session(
                m1,
                m5,
                m15,
                day,
                session,
                cfg,
                pip_size=pip_size,
                point_size=point_size,
                simulated_spread_pips=simulated_spread_pips,
            )
            if found is None:
                continue
            if end is not None and found.signal_time > end:
                continue
            if start is not None and found.signal_time < start:
                continue
            day_signals.append(found)
        # Enforce per-session and per-day caps (sessions are scanned in configured order).
        kept: list[RangeBreakoutSignal] = []
        per_session: dict[str, int] = {}
        for signal in day_signals:
            if per_session.get(signal.session, 0) >= cfg.max_trades_per_session:
                continue
            if len(kept) >= cfg.max_trades_per_day:
                break
            kept.append(signal)
            per_session[signal.session] = per_session.get(signal.session, 0) + 1
        signals.extend(kept)
    signals.sort(key=lambda s: s.signal_time)
    return signals


__all__ = [
    "RangeBreakoutSignal",
    "collect_signals",
    "ema_last_slope",
    "israel_trading_days",
    "plan_levels",
    "scan_day_session",
]
