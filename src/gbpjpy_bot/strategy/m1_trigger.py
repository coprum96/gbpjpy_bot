"""M1 trigger: closed engulfing candle; entry is a stop at its high (long) / low (short).

The trigger is *present* while the engulfing candle is among the last
``valid_candles + 1`` closed M1 candles, i.e. at most ``valid_candles`` candles
have formed since it closed.  ``triggered`` tells whether price has already
broken the entry level (the stop order would have been filled) - the engine
must not enter twice for the same engulfing candle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from gbpjpy_bot.config import M1TriggerCfg
from gbpjpy_bot.models import Direction
from gbpjpy_bot.timeutils import timeframe_delta

_EPS = 1e-9
"""Float tolerance for comparing prices that are exact multiples of 0.001."""


@dataclass(frozen=True)
class M1Trigger:
    """Result of the M1 engulfing search."""

    found: bool
    reason: str
    candle_time: Optional[pd.Timestamp] = None
    entry_price: Optional[float] = None
    expires_at: Optional[pd.Timestamp] = None
    triggered: bool = False
    triggered_time: Optional[pd.Timestamp] = None


def is_engulfing(
    prev_open: float,
    prev_close: float,
    open_: float,
    high: float,
    low: float,
    close: float,
    direction: Direction,
    cfg: M1TriggerCfg,
    pip_size: float,
) -> bool:
    """Whether the candle is a qualifying engulfing candle in ``direction``.

    A bullish engulfing candle closes up, follows a down candle, and its body
    covers the previous body.  Its body must be at least
    ``body_min_pct_of_range`` percent of its range and ``body_min_pips`` long.
    """
    body = abs(close - open_)
    rng = high - low
    if rng <= 0 or body + _EPS < cfg.body_min_pips * pip_size:
        return False
    if body / rng * 100.0 + _EPS < cfg.body_min_pct_of_range:
        return False
    if direction == "long":
        return (
            close > open_
            and prev_close < prev_open
            and open_ <= prev_close + _EPS
            and close >= prev_open - _EPS
        )
    return (
        close < open_
        and prev_close > prev_open
        and open_ >= prev_close - _EPS
        and close <= prev_open + _EPS
    )


def engulfing_flags(
    m1: pd.DataFrame, direction: Direction, cfg: M1TriggerCfg, *, pip_size: float
) -> np.ndarray:
    """Vectorised :func:`is_engulfing` for every candle (``False`` for the first one).

    Used by the backtester to skip instants where no engulfing candle can exist.
    """
    o = m1["open"].to_numpy(dtype="float64")
    h = m1["high"].to_numpy(dtype="float64")
    l = m1["low"].to_numpy(dtype="float64")
    c = m1["close"].to_numpy(dtype="float64")
    flags = np.zeros(len(m1), dtype=bool)
    if len(m1) < 2:
        return flags
    body = np.abs(c - o)
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        body_pct = np.where(rng > 0, body / rng * 100.0, 0.0)
    size_ok = (rng > 0) & (body + _EPS >= cfg.body_min_pips * pip_size) & (body_pct + _EPS >= cfg.body_min_pct_of_range)
    po, pc = o[:-1], c[:-1]
    if direction == "long":
        shape = (c[1:] > o[1:]) & (pc < po) & (o[1:] <= pc + _EPS) & (c[1:] >= po - _EPS)
    else:
        shape = (c[1:] < o[1:]) & (pc > po) & (o[1:] >= pc - _EPS) & (c[1:] <= po + _EPS)
    flags[1:] = shape & size_ok[1:]
    return flags


def find_m1_trigger(
    m1: pd.DataFrame,
    direction: Direction,
    cfg: M1TriggerCfg,
    *,
    pip_size: float,
    not_before: Optional[pd.Timestamp] = None,
) -> M1Trigger:
    """Find the most recent valid engulfing candle.

    Args:
        m1: closed M1 candles.
        direction: trade direction.
        cfg: ``m1_trigger`` settings.
        pip_size: price value of one pip.
        not_before: ignore candles opening before this instant (e.g. before the zone touch).
    """
    count = len(m1)
    if count < 2:
        return M1Trigger(False, "not enough M1 candles")
    first = max(1, count - (cfg.valid_candles + 1))
    opens = m1["open"].to_numpy(dtype="float64")
    highs = m1["high"].to_numpy(dtype="float64")
    lows = m1["low"].to_numpy(dtype="float64")
    closes = m1["close"].to_numpy(dtype="float64")
    one_minute = timeframe_delta("M1")
    offset = cfg.entry_offset_pips * pip_size

    for i in range(count - 1, first - 1, -1):
        time = m1.index[i]
        if not_before is not None and time < not_before:
            break
        if not is_engulfing(
            opens[i - 1], closes[i - 1], opens[i], highs[i], lows[i], closes[i], direction, cfg, pip_size
        ):
            continue
        entry = highs[i] + offset if direction == "long" else lows[i] - offset
        later = slice(i + 1, count)
        broken = (highs[later] > entry + _EPS) if direction == "long" else (lows[later] < entry - _EPS)
        triggered_time = m1.index[i + 1 + int(broken.argmax())] if broken.any() else None
        side = "high" if direction == "long" else "low"
        body_pips = abs(closes[i] - opens[i]) / pip_size
        state = f"already broken at {triggered_time:%H:%M}" if triggered_time is not None else "pending"
        return M1Trigger(
            True,
            f"{'bullish' if direction == 'long' else 'bearish'} engulfing {time:%H:%M} "
            f"(body {body_pips:.1f} pips); stop entry at its {side} {entry:.3f} ({state})",
            candle_time=time,
            entry_price=float(entry),
            expires_at=time + one_minute * (cfg.valid_candles + 1),
            triggered=triggered_time is not None,
            triggered_time=triggered_time,
        )
    return M1Trigger(
        False,
        f"no {'bullish' if direction == 'long' else 'bearish'} engulfing candle "
        f"(body >= {cfg.body_min_pct_of_range:g}% of range and >= {cfg.body_min_pips:g} pips) "
        f"in the last {cfg.valid_candles + 1} M1 candles",
    )
