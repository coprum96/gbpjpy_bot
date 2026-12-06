"""London / Asian / New York range-breakout signals (lab strategy, separate from the engulfing checklist).

For each trading day (in the session's own timezone) and each enabled session:

1. Build the range high/low from M1 bars whose open falls in ``[range_start, range_end)``.
2. Skip when the range is outside ``[min_range_pips, max_range_pips]``.
3. Entry by ``entry_style`` (breakout / fade / retest), using only closed M5 candles (no look-ahead).
4. Optional M15 EMA slope filter and optional "same direction as London that day" filter.
5. Stop capped at ``max_sl_pips``; take-profit = ``fixed_r`` x risk (fade: stop beyond the breakout extreme).
6. Force-close at ``close_at`` if still open.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Optional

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
    """UTC instant of the M5 close that confirmed the entry."""
    entry: float
    sl: float
    tp: float
    sl_pips: float
    tp_pips: float
    rr: float
    m1_index: int
    close_at: pd.Timestamp
    style: str = "breakout"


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
    """Return ``(sl, tp, sl_pips, tp_pips, rr)`` with the stop at the opposite range edge, capped."""
    raw_sl = range_low if direction == "long" else range_high
    return plan_levels_at_stop(direction, entry, raw_sl, max_sl_pips=max_sl_pips, fixed_r=fixed_r, pip_size=pip_size)


def plan_levels_at_stop(
    direction: Direction,
    entry: float,
    raw_sl: float,
    *,
    max_sl_pips: float,
    fixed_r: float,
    pip_size: float,
) -> tuple[float, float, float, float, float]:
    """Stop at ``raw_sl`` (capped to ``max_sl_pips`` from entry); TP = ``fixed_r`` x risk."""
    if direction == "long":
        raw_pips = (entry - raw_sl) / pip_size
        sl_pips = min(raw_pips, max_sl_pips)
        sl = entry - sl_pips * pip_size
        tp = entry + fixed_r * sl_pips * pip_size
    else:
        raw_pips = (raw_sl - entry) / pip_size
        sl_pips = min(raw_pips, max_sl_pips)
        sl = entry + sl_pips * pip_size
        tp = entry - fixed_r * sl_pips * pip_size
    tp_pips = abs(tp - entry) / pip_size
    return sl, tp, sl_pips, tp_pips, fixed_r


def _fill_price(direction: Direction, close: float, spread_price: float) -> float:
    return close + spread_price if direction == "long" else close


def _m1_index_at_close(m1: pd.DataFrame, close_time: pd.Timestamp) -> Optional[int]:
    m1_time = close_time - timeframe_delta("M1")
    if m1_time in m1.index:
        loc = m1.index.get_loc(m1_time)
        return int(loc) if not isinstance(loc, slice) else None
    pos = m1.index.searchsorted(close_time, side="left") - 1
    return int(pos) if pos >= 0 else None


def _build_signal(
    *,
    day: date,
    session: str,
    direction: Direction,
    high: float,
    low: float,
    range_pips: float,
    close_time: pd.Timestamp,
    m1: pd.DataFrame,
    raw_sl: float,
    cfg: RangeBreakoutCfg,
    pip_size: float,
    point_size: float,
    simulated_spread_pips: float,
    close_at: pd.Timestamp,
    style: str,
) -> Optional[RangeBreakoutSignal]:
    m1_index = _m1_index_at_close(m1, close_time)
    if m1_index is None:
        return None
    spread_points = float(m1["spread"].iloc[m1_index])
    spread_price = spread_points * point_size if spread_points > 0 else simulated_spread_pips * pip_size
    entry = _fill_price(direction, float(m1["close"].iloc[m1_index]), spread_price)
    sl, tp, sl_pips, tp_pips, rr = plan_levels_at_stop(
        direction, entry, raw_sl, max_sl_pips=cfg.max_sl_pips, fixed_r=cfg.fixed_r, pip_size=pip_size
    )
    if sl_pips <= 0:
        return None
    return RangeBreakoutSignal(
        day=day,
        session=session,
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
        style=style,
    )


def _first_breakout(
    entry_bars: pd.DataFrame,
    high: float,
    low: float,
    delta: pd.Timedelta,
    entry_hi: pd.Timestamp,
    close_at: pd.Timestamp,
) -> Optional[tuple[int, pd.Timestamp, Direction, float, float]]:
    """Return ``(position, close_time, direction, extreme_high, extreme_low)`` of the first breakout M5, if any."""
    times = list(entry_bars.index)
    for pos, open_time in enumerate(times):
        close_time = open_time + delta
        if close_time > entry_hi or close_time > close_at:
            break
        row = entry_bars.iloc[pos]
        close = float(row.close)
        if close > high + _EPS:
            return pos, close_time, "long", float(row.high), float(row.low)
        if close < low - _EPS:
            return pos, close_time, "short", float(row.high), float(row.low)
    return None


def _scan_breakout(
    entry_bars: pd.DataFrame,
    high: float,
    low: float,
    range_pips: float,
    day: date,
    session: RangeBreakoutSessionCfg,
    cfg: RangeBreakoutCfg,
    m1: pd.DataFrame,
    m15: Optional[pd.DataFrame],
    *,
    pip_size: float,
    point_size: float,
    simulated_spread_pips: float,
    entry_hi: pd.Timestamp,
    close_at: pd.Timestamp,
    london_direction: Optional[Direction],
) -> Optional[RangeBreakoutSignal]:
    """First M5 close beyond the range that also passes optional filters.

    Matches the original London ``trend_m15_ema50`` behaviour: a breakout that fails the
    M15 EMA slope (or London-direction) filter is skipped and later M5 closes in the
    entry window are still considered. Do not collapse this to "first breakout then
    reject the day" — that cut the frozen London trend sample from 444 to 314 trades.
    """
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
        if cfg.require_london_same_direction and (london_direction is None or london_direction != direction):
            continue
        raw_sl = low if direction == "long" else high
        found = _build_signal(
            day=day,
            session=session.name,
            direction=direction,
            high=high,
            low=low,
            range_pips=range_pips,
            close_time=close_time,
            m1=m1,
            raw_sl=raw_sl,
            cfg=cfg,
            pip_size=pip_size,
            point_size=point_size,
            simulated_spread_pips=simulated_spread_pips,
            close_at=close_at,
            style="breakout",
        )
        if found is not None:
            return found
    return None


def _scan_fade(
    entry_bars: pd.DataFrame,
    high: float,
    low: float,
    range_pips: float,
    day: date,
    session: RangeBreakoutSessionCfg,
    cfg: RangeBreakoutCfg,
    m1: pd.DataFrame,
    m15: Optional[pd.DataFrame],
    *,
    pip_size: float,
    point_size: float,
    simulated_spread_pips: float,
    entry_hi: pd.Timestamp,
    close_at: pd.Timestamp,
    london_direction: Optional[Direction],
) -> Optional[RangeBreakoutSignal]:
    """Mean reversion: breakout then M5 close back inside the range within ``fade_max_bars`` (closed candles only)."""
    delta = timeframe_delta(cfg.entry_timeframe)
    found = _first_breakout(entry_bars, high, low, delta, entry_hi, close_at)
    if found is None:
        return None
    pos, _break_close, break_dir, ext_high, ext_low = found
    # Against the breakout.
    direction: Direction = "short" if break_dir == "long" else "long"
    extreme = ext_high if break_dir == "long" else ext_low
    times = list(entry_bars.index)
    for j in range(pos + 1, min(pos + 1 + cfg.fade_max_bars, len(times))):
        open_time = times[j]
        close_time = open_time + delta
        if close_time > entry_hi or close_time > close_at:
            break
        row = entry_bars.iloc[j]
        close = float(row.close)
        inside = low - _EPS <= close <= high + _EPS
        if not inside:
            # Update extreme while the breakout excursion continues.
            if break_dir == "long":
                extreme = max(extreme, float(row.high))
            else:
                extreme = min(extreme, float(row.low))
            continue
        if cfg.trend_filter.enabled:
            if m15 is None or not _trend_allows(direction, m15, close_time, cfg.trend_filter.ema_period):
                return None
        if cfg.require_london_same_direction and (london_direction is None or london_direction != direction):
            return None
        # Stop beyond the breakout extreme.
        raw_sl = extreme
        return _build_signal(
            day=day,
            session=session.name,
            direction=direction,
            high=high,
            low=low,
            range_pips=range_pips,
            close_time=close_time,
            m1=m1,
            raw_sl=raw_sl,
            cfg=cfg,
            pip_size=pip_size,
            point_size=point_size,
            simulated_spread_pips=simulated_spread_pips,
            close_at=close_at,
            style="fade",
        )
    return None


def _scan_retest(
    entry_bars: pd.DataFrame,
    high: float,
    low: float,
    range_pips: float,
    day: date,
    session: RangeBreakoutSessionCfg,
    cfg: RangeBreakoutCfg,
    m1: pd.DataFrame,
    m15: Optional[pd.DataFrame],
    *,
    pip_size: float,
    point_size: float,
    simulated_spread_pips: float,
    entry_hi: pd.Timestamp,
    close_at: pd.Timestamp,
    london_direction: Optional[Direction],
) -> Optional[RangeBreakoutSignal]:
    """Breakout, then retest of the broken level; enter on the next M5 close beyond it (within ``retest_max_bars``)."""
    delta = timeframe_delta(cfg.entry_timeframe)
    found = _first_breakout(entry_bars, high, low, delta, entry_hi, close_at)
    if found is None:
        return None
    pos, _break_close, direction, _eh, _el = found
    level = high if direction == "long" else low
    times = list(entry_bars.index)
    seen_retest = False
    for j in range(pos + 1, min(pos + 1 + cfg.retest_max_bars, len(times))):
        open_time = times[j]
        close_time = open_time + delta
        if close_time > entry_hi or close_time > close_at:
            break
        row = entry_bars.iloc[j]
        if direction == "long":
            if float(row.low) <= level + _EPS:
                seen_retest = True
            beyond = float(row.close) > level + _EPS
        else:
            if float(row.high) >= level - _EPS:
                seen_retest = True
            beyond = float(row.close) < level - _EPS
        if not (seen_retest and beyond):
            continue
        if cfg.trend_filter.enabled:
            if m15 is None or not _trend_allows(direction, m15, close_time, cfg.trend_filter.ema_period):
                return None
        if cfg.require_london_same_direction and (london_direction is None or london_direction != direction):
            return None
        raw_sl = low if direction == "long" else high
        return _build_signal(
            day=day,
            session=session.name,
            direction=direction,
            high=high,
            low=low,
            range_pips=range_pips,
            close_time=close_time,
            m1=m1,
            raw_sl=raw_sl,
            cfg=cfg,
            pip_size=pip_size,
            point_size=point_size,
            simulated_spread_pips=simulated_spread_pips,
            close_at=close_at,
            style="retest",
        )
    return None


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
    london_direction: Optional[Direction] = None,
) -> Optional[RangeBreakoutSignal]:
    """First valid signal of ``session`` on ``day`` (in the session timezone), or ``None``."""
    zone = get_zoneinfo(session.timezone or cfg.timezone)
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
    if entry_bars.empty:
        return None
    kwargs = dict(
        pip_size=pip_size,
        point_size=point_size,
        simulated_spread_pips=simulated_spread_pips,
        entry_hi=entry_hi,
        close_at=close_at,
        london_direction=london_direction,
    )
    if cfg.entry_style == "fade":
        return _scan_fade(entry_bars, high, low, range_pips, day, session, cfg, m1, m15, **kwargs)
    if cfg.entry_style == "retest":
        return _scan_retest(entry_bars, high, low, range_pips, day, session, cfg, m1, m15, **kwargs)
    return _scan_breakout(entry_bars, high, low, range_pips, day, session, cfg, m1, m15, **kwargs)


def trading_days(m1: pd.DataFrame, timezone: str, trading_weekdays: set[int]) -> list[date]:
    """Distinct calendar days in ``timezone`` present in ``m1`` that are trading weekdays."""
    zone = get_zoneinfo(timezone)
    local = m1.index.tz_convert(zone)
    days = sorted({ts.date() for ts in local})
    return [d for d in days if d.weekday() in trading_weekdays]


def israel_trading_days(m1: pd.DataFrame, timezone: str, trading_weekdays: set[int]) -> list[date]:
    """Alias kept for older tests."""
    return trading_days(m1, timezone, trading_weekdays)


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
    need_m15 = cfg.trend_filter.enabled
    m15 = resample_ohlcv(m1, cfg.trend_filter.timeframe) if need_m15 else None

    london_dir_by_day: dict[date, Direction] = {}
    if cfg.require_london_same_direction and "london" in cfg.sessions:
        london = cfg.sessions["london"]
        # London filter uses a plain breakout, no fad/retest, no london-dir recursion.
        london_cfg = cfg.model_copy(
            update={
                "entry_style": "breakout",
                "trend_filter": cfg.trend_filter.model_copy(update={"enabled": False}),
                "require_london_same_direction": False,
            }
        )
        for day in trading_days(m1, london.timezone or cfg.timezone, weekdays):
            found = scan_day_session(
                m1,
                m5,
                None,
                day,
                london,
                london_cfg,
                pip_size=pip_size,
                point_size=point_size,
                simulated_spread_pips=simulated_spread_pips,
            )
            if found is not None:
                london_dir_by_day[day] = found.direction

    signals: list[RangeBreakoutSignal] = []
    # Group work by session so each session uses its own calendar.
    for name in cfg.sessions_enabled:
        session = cfg.sessions[name]
        zone_name = session.timezone or cfg.timezone
        for day in trading_days(m1, zone_name, weekdays):
            london_direction = london_dir_by_day.get(day) if cfg.require_london_same_direction else None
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
                london_direction=london_direction,
            )
            if found is None:
                continue
            if end is not None and found.signal_time > end:
                continue
            if start is not None and found.signal_time < start:
                continue
            signals.append(found)

    signals.sort(key=lambda s: s.signal_time)
    # Enforce per-session and per-day caps across the merged timeline.
    kept: list[RangeBreakoutSignal] = []
    per_session_day: dict[tuple[date, str], int] = {}
    per_day: dict[date, int] = {}
    for signal in signals:
        key = (signal.day, signal.session)
        if per_session_day.get(key, 0) >= cfg.max_trades_per_session:
            continue
        if per_day.get(signal.day, 0) >= cfg.max_trades_per_day:
            continue
        kept.append(signal)
        per_session_day[key] = per_session_day.get(key, 0) + 1
        per_day[signal.day] = per_day.get(signal.day, 0) + 1
    return kept


__all__ = [
    "RangeBreakoutSignal",
    "collect_signals",
    "ema_last_slope",
    "israel_trading_days",
    "plan_levels",
    "plan_levels_at_stop",
    "scan_day_session",
    "trading_days",
]
