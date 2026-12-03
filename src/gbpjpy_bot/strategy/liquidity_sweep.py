"""Liquidity sweep - a BONUS flag only; it never gates an entry.

Long: a candle's low pierces the lowest low of the preceding
``local_extreme_lookback_bars`` candles by ``pierce_min_pips``..``pierce_max_pips``
and, within ``close_back_within_candles`` candles (counting the sweeping one),
a candle closes back at or above that old low.  Shorts mirror this with highs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from gbpjpy_bot.config import LiquiditySweepCfg
from gbpjpy_bot.models import Direction
from gbpjpy_bot.timeutils import PIP_TOLERANCE


@dataclass(frozen=True)
class SweepResult:
    """Result of the sweep search."""

    found: bool
    reason: str
    timeframe: Optional[str] = None
    time: Optional[pd.Timestamp] = None
    pierce_pips: Optional[float] = None


def find_liquidity_sweep(
    frames: Mapping[str, pd.DataFrame],
    direction: Direction,
    cfg: LiquiditySweepCfg,
    *,
    pip_size: float,
    since: Optional[pd.Timestamp] = None,
) -> SweepResult:
    """Search the configured timeframes for the most recent sweep.

    Args:
        frames: closed candles per timeframe name (``"M1"``, ``"M5"`` ...).
        direction: trade direction (long sweeps lows, short sweeps highs).
        cfg: ``liquidity_sweep`` settings.
        pip_size: price value of one pip.
        since: only sweeping candles opening at/after this instant count.
    """
    if not cfg.enabled:
        return SweepResult(False, "sweep detection disabled")

    best: Optional[SweepResult] = None
    for timeframe in cfg.timeframes:
        frame = frames.get(timeframe)
        if frame is None or len(frame) <= cfg.local_extreme_lookback_bars:
            continue
        found = _scan(frame, timeframe, direction, cfg, pip_size, since)
        if found is not None and (best is None or found.time > best.time):  # type: ignore[operator]
            best = found
    if best is None:
        return SweepResult(False, "no liquidity sweep")
    return best


def _scan(
    frame: pd.DataFrame,
    timeframe: str,
    direction: Direction,
    cfg: LiquiditySweepCfg,
    pip_size: float,
    since: Optional[pd.Timestamp],
) -> Optional[SweepResult]:
    lows = frame["low"].to_numpy(dtype="float64")
    highs = frame["high"].to_numpy(dtype="float64")
    closes = frame["close"].to_numpy(dtype="float64")
    lookback = cfg.local_extreme_lookback_bars
    count = len(frame)

    for k in range(count - 1, lookback - 1, -1):
        if since is not None and frame.index[k] < since:
            break
        if direction == "long":
            level = float(np.min(lows[k - lookback : k]))
            pierce = (level - lows[k]) / pip_size
        else:
            level = float(np.max(highs[k - lookback : k]))
            pierce = (highs[k] - level) / pip_size
        if not (cfg.pierce_min_pips - PIP_TOLERANCE <= pierce <= cfg.pierce_max_pips + PIP_TOLERANCE):
            continue
        end = min(count, k + cfg.close_back_within_candles)
        window = closes[k:end]
        closed_back = bool((window >= level).any()) if direction == "long" else bool((window <= level).any())
        if closed_back:
            what = "low" if direction == "long" else "high"
            return SweepResult(
                True,
                f"{timeframe} {frame.index[k]:%H:%M} swept the {what} {level:.3f} by {pierce:.1f} pips "
                f"and closed back inside",
                timeframe,
                frame.index[k],
                float(pierce),
            )
    return None
