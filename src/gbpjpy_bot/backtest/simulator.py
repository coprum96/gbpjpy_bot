"""M1 trade simulator for one stop order.

Conventions (deliberately conservative, no look-ahead):

* Candles are **bid** prices; the ask is ``bid + spread`` (per-candle spread).
* The entry level is a chart (bid) level: the order fills when the bid breaks it.  A long
  position then pays the ask (``level + spread``), a short position receives the bid.
  Long positions exit on the bid, short positions on the ask.
* An order is valid for ``valid_candles`` candles after the signal candle.
* If stop-loss and take-profit are both reachable inside one candle, the **stop-loss
  wins** (also on the fill candle).
* A breakeven move triggered during a candle becomes effective from the *next* candle.
* A gap through the stop exits at the candle open (worse than the stop level).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from gbpjpy_bot.config import BreakevenCfg, Config
from gbpjpy_bot.models import Direction

_EPS = 1e-9
_BE_TOLERANCE = 1e-6
"""Price tolerance for calling a stop exit "breakeven" (float noise around the entry)."""


@dataclass(frozen=True)
class MarketArrays:
    """Numpy view of an M1 frame with the spread converted to price units."""

    index: pd.DatetimeIndex
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    spread: np.ndarray

    @classmethod
    def from_frame(cls, m1: pd.DataFrame, cfg: Config) -> "MarketArrays":
        """Build from a candle frame; candles without a spread use ``csv_data.simulated_spread_pips``."""
        points = m1["spread"].to_numpy(dtype="float64")
        spread = np.where(
            points > 0,
            points * cfg.instrument.point_size,
            cfg.csv_data.simulated_spread_pips * cfg.instrument.pip_size,
        )
        return cls(
            index=m1.index,
            open=m1["open"].to_numpy(dtype="float64"),
            high=m1["high"].to_numpy(dtype="float64"),
            low=m1["low"].to_numpy(dtype="float64"),
            close=m1["close"].to_numpy(dtype="float64"),
            spread=spread,
        )

    def __len__(self) -> int:
        return len(self.index)


@dataclass(frozen=True)
class SimResult:
    """Outcome of simulating one stop order.

    Attributes:
        filled: whether the order filled within its validity.
        fill_index: candle index of the fill.
        fill_price: price paid/received.
        finished: whether the position was closed before the data ended.
        exit_index: candle index of the exit.
        exit_price: exit price.
        outcome: ``"win"`` (take-profit), ``"loss"`` (stop-loss) or ``"be"`` (moved stop hit).
        be_moved: whether the stop was moved to breakeven.
    """

    filled: bool
    fill_index: int = -1
    fill_price: float = 0.0
    finished: bool = False
    exit_index: int = -1
    exit_price: float = 0.0
    outcome: str = ""
    be_moved: bool = False


def simulate_order(
    arr: MarketArrays,
    start: int,
    direction: Direction,
    entry: float,
    sl: float,
    tp: float,
    *,
    valid_candles: int,
    breakeven: Optional[BreakevenCfg],
    pip_size: float,
) -> SimResult:
    """Simulate a stop order placed after candle ``start - 1`` closed.

    Args:
        arr: market arrays.
        start: index of the first candle that can fill the order.
        direction: trade direction.
        entry: stop-entry level.
        sl: initial stop-loss.
        tp: take-profit.
        valid_candles: how many candles the order stays valid.
        breakeven: breakeven settings (``None`` or ``enabled=False`` = off).
        pip_size: price value of one pip.
    """
    total = len(arr)
    long = direction == "long"
    fill = -1
    for j in range(start, min(start + valid_candles, total)):
        reached = arr.high[j] >= entry - _EPS if long else arr.low[j] <= entry + _EPS
        if reached:
            fill = j
            break
    if fill < 0:
        return SimResult(False)

    if long:
        fill_price = max(entry, arr.open[fill]) + arr.spread[fill]
    else:
        fill_price = min(entry, arr.open[fill])
    risk = abs(fill_price - sl)
    be_on = breakeven is not None and breakeven.enabled
    be_trigger = be_on and breakeven is not None and risk > 0
    be_price = 0.0
    be_level = 0.0
    if be_trigger and breakeven is not None:
        offset = breakeven.offset_pips * pip_size
        be_price = fill_price + offset if long else fill_price - offset
        be_level = fill_price + breakeven.trigger_r * risk if long else fill_price - breakeven.trigger_r * risk

    current_sl = sl
    moved = False
    be_ready_at = -1
    for k in range(fill, total):
        if be_ready_at >= 0 and k >= be_ready_at and not moved:
            current_sl, moved = be_price, True
        spr = arr.spread[k]
        if long:
            sl_hit = arr.low[k] <= current_sl + _EPS
            tp_hit = arr.high[k] >= tp - _EPS
        else:
            sl_hit = arr.high[k] + spr >= current_sl - _EPS
            tp_hit = arr.low[k] + spr <= tp + _EPS
        if sl_hit:
            if long:
                exit_price = min(current_sl, arr.open[k]) if k > fill else current_sl
                pnl = exit_price - fill_price
            else:
                exit_price = max(current_sl, arr.open[k] + spr) if k > fill else current_sl
                pnl = fill_price - exit_price
            outcome = "be" if moved and pnl >= -_BE_TOLERANCE else "loss"
            return SimResult(True, fill, float(fill_price), True, k, float(exit_price), outcome, moved)
        if tp_hit:
            return SimResult(True, fill, float(fill_price), True, k, float(tp), "win", moved)
        if be_trigger and not moved and be_ready_at < 0:
            favorable = arr.high[k] >= be_level - _EPS if long else arr.low[k] + spr <= be_level + _EPS
            if favorable:
                be_ready_at = k + 1
    return SimResult(True, fill, float(fill_price), False, -1, 0.0, "", moved)
