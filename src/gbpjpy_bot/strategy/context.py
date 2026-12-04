"""Build everything the checklist needs for one decision instant.

``build_context(cfg, m1, as_of, ...)`` is a pure function of the M1 history
that was **closed** at ``as_of``: nothing at or after ``as_of`` is read, so
replaying a past instant gives exactly the live decision.

``as_of`` is the instant of the decision.  An M1 candle opening at ``t`` is
visible from ``t + 1 minute``; to evaluate "right after the candle stamped
12:34 closed" pass ``as_of = 12:35``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from gbpjpy_bot.config import Config
from gbpjpy_bot.data.history import HistoryCache
from gbpjpy_bot.data.resample import resample_ohlcv
from gbpjpy_bot.models import Direction
from gbpjpy_bot.strategy.liquidity_sweep import SweepResult, find_liquidity_sweep
from gbpjpy_bot.strategy.m1_trigger import M1Trigger, find_m1_trigger
from gbpjpy_bot.strategy.m5_confirmation import M5Confirmation, find_m5_confirmation
from gbpjpy_bot.strategy.news import NewsCalendar
from gbpjpy_bot.strategy.no_chase import ChaseResult, evaluate_chase
from gbpjpy_bot.strategy.sl_tp import TradePlan, build_plan
from gbpjpy_bot.strategy.structure import Structure, find_structure
from gbpjpy_bot.strategy.trend import TrendReading, Weakness, detect_weakness, read_trend
from gbpjpy_bot.strategy.zones import (
    Zone,
    ZoneTouch,
    build_poc_zones,
    build_psy_zones,
    select_entry_zone,
    worked_off_with_tolerance,
)
from gbpjpy_bot.timeutils import (
    get_zoneinfo,
    points_to_pips,
    timeframe_delta,
    timeframe_minutes,
)

M1 = "M1"


@dataclass(frozen=True)
class SetupContext:
    """All analysis results for one decision instant (inputs of the 10 checks)."""

    cfg: Config
    as_of: pd.Timestamp
    last_close: float
    spread_pips: float
    direction: Optional[Direction]
    direction_source: str  # "h1" | "override" | "none"
    h1: TrendReading
    m15: TrendReading
    weaknesses: tuple[Weakness, ...]
    structure: Optional[Structure]
    chase_structure: Optional[Structure]
    zones: tuple[Zone, ...]
    entry_zone: Optional[ZoneTouch]
    worked_off_at: Optional[pd.Timestamp]
    m5_confirmation: Optional[M5Confirmation]
    trigger: Optional[M1Trigger]
    sweep: Optional[SweepResult]
    plan: Optional[TradePlan]
    chase: Optional[ChaseResult]
    news: NewsCalendar


def spread_pips_from_candles(m1: pd.DataFrame, cfg: Config) -> float:
    """Spread (pips) of the last closed candle; falls back to the simulated spread when it is 0/unknown."""
    points = float(m1["spread"].iloc[-1]) if len(m1) else 0.0
    if points > 0:
        return points_to_pips(points, cfg.instrument.point_size, cfg.instrument.pip_size)
    return cfg.csv_data.simulated_spread_pips


def build_context(
    cfg: Config,
    m1_history: pd.DataFrame,
    as_of: pd.Timestamp,
    *,
    spread_pips: Optional[float] = None,
    news: Optional[NewsCalendar] = None,
    direction: Optional[Direction] = None,
    cache: Optional[HistoryCache] = None,
) -> SetupContext:
    """Analyse the market as it was at ``as_of``.

    Args:
        cfg: configuration.
        m1_history: M1 candle frame (any length; later candles are ignored).
        as_of: tz-aware decision instant.
        spread_pips: current spread; default: spread of the last closed candle.
        news: loaded news calendar; default: empty calendar.
        direction: force a direction (replay exploration); default: the H1 trend.
        cache: optional :class:`HistoryCache` over ``m1_history`` for fast repeated calls
            (same results, no repeated resampling).

    Raises:
        ValueError: if no closed M1 candle exists before ``as_of``.
    """
    as_of = pd.Timestamp(as_of).tz_convert("UTC")
    pip = cfg.instrument.pip_size
    one_minute = timeframe_delta(M1)

    hist_minutes = max(bars * timeframe_minutes(tf) for tf, bars in cfg.timeframes.history_bars.items())
    start = as_of - pd.Timedelta(minutes=hist_minutes)
    if cache is not None:
        m1 = cache.m1_between(start, as_of)
    else:
        m1 = m1_history.loc[(m1_history.index >= start) & (m1_history.index <= as_of - one_minute)]
    if m1.empty:
        raise ValueError(f"no closed M1 candles before {as_of}")

    frames: dict[str, pd.DataFrame] = {M1: m1}

    def frame(timeframe: str) -> pd.DataFrame:
        if timeframe not in frames:
            if cache is not None:
                bars = cache.bars(timeframe, as_of)
            else:
                bars = resample_ohlcv(m1, timeframe, as_of=as_of)
            limit = cfg.timeframes.history_bars.get(timeframe)
            frames[timeframe] = bars.iloc[-limit:] if limit else bars
        return frames[timeframe]

    last_close = float(m1["close"].iloc[-1])
    spread = spread_pips if spread_pips is not None else spread_pips_from_candles(m1, cfg)

    # ---- trend ----------------------------------------------------------------------------
    higher_tf, lower_tf = cfg.timeframes.context[0], cfg.timeframes.context[1]
    h1 = read_trend(
        frame(higher_tf),
        cfg.trend.pivot_bars_each_side,
        close_decides_when_ambiguous=cfg.trend.h1_close_decides_when_ambiguous,
    )
    m15 = read_trend(frame(lower_tf), cfg.trend.pivot_bars_each_side, close_decides_when_ambiguous=False)

    chosen = direction or h1.direction
    source = "override" if direction else ("h1" if h1.direction else "none")

    news_calendar = news if news is not None else NewsCalendar()
    if chosen is None:
        return SetupContext(
            cfg, as_of, last_close, spread, None, "none", h1, m15, (), None, None, (), None, None,
            None, None, None, None, None, news_calendar,
        )

    weaknesses: tuple[Weakness, ...] = ()
    if cfg.trend.weakness.enabled and cfg.trend.weakness.lower_high_after_impulse:
        weaknesses = tuple(
            detect_weakness(
                frame(tf),
                tf,
                chosen,
                pivot_bars=cfg.trend.pivot_bars_each_side,
                min_impulse_pips=cfg.trend.weakness.min_impulse_pips,
                pip_size=pip,
            )
            for tf in cfg.trend.weakness.timeframes
        )

    # ---- structure (impulse + pullback) -------------------------------------------------------
    direction_tf = cfg.timeframes.direction
    m5_cfg = cfg.m5_confirmation

    def structure_for(timeframe: str) -> Structure:
        return find_structure(
            frame(timeframe),
            m1,
            chosen,
            timeframe=timeframe,
            lookback_bars=m5_cfg.impulse_lookback_bars,
            min_impulse_pips=m5_cfg.min_impulse_pips,
            pip_size=pip,
        )

    structure = structure_for(direction_tf)
    chase_tf = cfg.no_chase_rule.impulse_timeframe
    chase_structure = structure if chase_tf == direction_tf else structure_for(chase_tf)

    # ---- zones ----------------------------------------------------------------------------------
    lookaround = cfg.psy_zones.levels_lookaround_pips * pip
    low_ref = min(last_close, structure.pullback_price if structure.valid and structure.pullback_time is not None else last_close)
    high_ref = max(last_close, structure.extreme_price if structure.valid else last_close)
    poc_memo = cache.poc_zones if cache is not None else None
    zones = tuple(
        build_psy_zones(low_ref - lookaround, high_ref + lookaround, cfg)
        + build_poc_zones(m1, as_of, cfg, memo=poc_memo)
    )

    entry_zone: Optional[ZoneTouch] = None
    worked_off_at: Optional[pd.Timestamp] = None
    if structure.valid and structure.window_start is not None and structure.pullback_time is not None:
        tolerance = cfg.psy_zones.max_distance_to_zone_pips * pip
        window = m1.loc[m1.index >= structure.window_start]
        entry_zone = select_entry_zone(list(zones), window, structure.pullback_price, tolerance)
        if entry_zone is not None:
            confirm_tf = cfg.psy_zones.worked_off.confirm_timeframe
            history = frame(confirm_tf)
            touch_bucket = entry_zone.first_touch_time.floor(timeframe_delta(confirm_tf))
            prior = history.loc[history.index < touch_bucket]
            if cfg.psy_zones.worked_off.reset_new_day:
                day_start = _local_day_start(as_of, cfg.session.timezone)
                prior = prior.loc[prior.index >= day_start]
            worked_off_at = worked_off_with_tolerance(
                entry_zone.zone, chosen, prior, cfg.psy_zones.worked_off, tolerance
            )

    # ---- M5 confirmation and M1 trigger ----------------------------------------------------------
    confirmation = find_m5_confirmation(
        frame(direction_tf), structure, chosen, m5_cfg, timeframe=direction_tf, pip_size=pip
    )
    not_before = entry_zone.first_touch_time if entry_zone is not None else None
    trigger = find_m1_trigger(m1, chosen, cfg.m1_trigger, pip_size=pip, not_before=not_before)

    # ---- sweep (bonus) -----------------------------------------------------------------------------
    if structure.valid and structure.window_start is not None:
        sweep_frames = {tf: frame(tf) for tf in cfg.liquidity_sweep.timeframes}
        sweep = find_liquidity_sweep(
            sweep_frames, chosen, cfg.liquidity_sweep, pip_size=pip, since=structure.window_start
        )
    else:
        sweep = SweepResult(False, "no pullback structure, sweep not evaluated")

    # ---- plan, chase ----------------------------------------------------------------------------------
    entry = trigger.entry_price if trigger.found and trigger.entry_price is not None else last_close
    plan = build_plan(
        chosen,
        entry,
        entry_is_estimate=not trigger.found,
        structure=structure,
        spread_pips=spread,
        zones=zones,
        sl_cfg=cfg.stop_loss,
        tp_cfg=cfg.take_profit,
        pip_size=pip,
    )
    chase = evaluate_chase(chase_structure, entry, chosen, cfg.no_chase_rule, pip_size=pip)

    return SetupContext(
        cfg=cfg,
        as_of=as_of,
        last_close=last_close,
        spread_pips=spread,
        direction=chosen,
        direction_source=source,
        h1=h1,
        m15=m15,
        weaknesses=weaknesses,
        structure=structure,
        chase_structure=chase_structure,
        zones=zones,
        entry_zone=entry_zone,
        worked_off_at=worked_off_at,
        m5_confirmation=confirmation,
        trigger=trigger,
        sweep=sweep,
        plan=plan,
        chase=chase,
        news=news_calendar,
    )


def _local_day_start(as_of: pd.Timestamp, timezone_name: str) -> pd.Timestamp:
    """00:00 of ``as_of``'s calendar day in ``timezone_name``, as a UTC timestamp."""
    local = as_of.tz_convert(get_zoneinfo(timezone_name))
    return local.normalize().tz_convert("UTC")
