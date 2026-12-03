"""M5 confirmation: after the pullback, an M5 candle closes beyond the last M5 swing.

Long: the confirming candle must open after the candle that holds the pullback
low, and close **above** the latest M5 swing high that was *already confirmed*
when that candle formed (swing at or after the impulse extreme, so lower highs
inside the pullback count).  Shorts mirror this.  The candle must be one of the
first ``max_bars_after_pullback`` candles after the pullback extreme.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from gbpjpy_bot.config import M5ConfirmationCfg
from gbpjpy_bot.indicators.swings import Pivot, find_pivots
from gbpjpy_bot.models import Direction
from gbpjpy_bot.strategy.structure import Structure
from gbpjpy_bot.timeutils import PIP_TOLERANCE, timeframe_delta


@dataclass(frozen=True)
class M5Confirmation:
    """Result of the M5 confirmation search."""

    found: bool
    reason: str
    swing_price: Optional[float] = None
    candle_time: Optional[pd.Timestamp] = None


def find_m5_confirmation(
    bars: pd.DataFrame,
    structure: Structure,
    direction: Direction,
    cfg: M5ConfirmationCfg,
    *,
    timeframe: str,
    pip_size: float,
) -> M5Confirmation:
    """Look for the confirming M5 candle.

    Args:
        bars: closed M5 candles.
        structure: impulse/pullback structure for ``direction``.
        direction: trade direction.
        cfg: ``m5_confirmation`` settings.
        timeframe: timeframe of ``bars`` (``"M5"``).
        pip_size: price value of one pip.
    """
    if not structure.valid or structure.extreme_time is None:
        return M5Confirmation(False, f"no pullback structure: {structure.reason}")
    if structure.pullback_time is None or structure.pullback_pips + PIP_TOLERANCE < cfg.min_pullback_pips:
        return M5Confirmation(
            False, f"pullback {structure.pullback_pips:.1f} pips < minimum {cfg.min_pullback_pips:g}"
        )

    step = timeframe_delta(timeframe)
    pullback_bucket = structure.pullback_time.floor(step)
    candidates = bars.loc[bars.index >= pullback_bucket + step].iloc[: cfg.max_bars_after_pullback]
    if candidates.empty:
        return M5Confirmation(False, "no closed M5 candle after the pullback extreme yet")

    kind = "high" if direction == "long" else "low"
    extreme_position = int(bars.index.get_loc(structure.extreme_time))
    pivots = [p for p in find_pivots(bars, cfg.swing_pivot_bars) if p.kind == kind and p.position >= extreme_position]

    for time in candidates.index:
        position = int(bars.index.get_loc(time))
        close = float(bars["close"].iloc[position])
        if not cfg.require_close_beyond_last_swing:
            body_up = close > float(bars["open"].iloc[position])
            if body_up == (direction == "long"):
                return M5Confirmation(True, f"M5 candle {time:%H:%M} closed in trade direction", None, time)
            continue
        swing = _latest_known_swing(pivots, position)
        if swing is None:
            continue
        beyond = close > swing.price if direction == "long" else close < swing.price
        if beyond:
            relation = "above swing high" if direction == "long" else "below swing low"
            return M5Confirmation(
                True,
                f"M5 candle {time:%H:%M} closed {close:.3f} {relation} {swing.price:.3f}",
                swing.price,
                time,
            )
    return M5Confirmation(
        False,
        f"no M5 close beyond the last swing within {cfg.max_bars_after_pullback} candles after the pullback"
        f" (swings known: {[round(p.price, 3) for p in pivots]})",
    )


def _latest_known_swing(pivots: list[Pivot], candle_position: int) -> Optional[Pivot]:
    """Most recent pivot already confirmed before the candle at ``candle_position`` closed."""
    for pivot in reversed(pivots):
        if pivot.confirmed_position < candle_position:
            return pivot
    return None
