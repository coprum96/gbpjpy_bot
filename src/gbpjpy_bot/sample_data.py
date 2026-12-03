"""Synthetic GBPJPY M1 scenarios for demos and tests (NOT market data).

``build_long_scenario`` draws a textbook long setup so the whole checklist can
be exercised without real data.  Times are UTC; 2024-01-16 is a Tuesday and
Israel is UTC+2 in January, so the final decision instant (``09:20 UTC``) is
``11:20`` Israel time - inside the 10:00-13:00 entry window.

Story (UTC)::

    01-15 00:00 .. 01-16 05:20   H1 up-trend (HH + HL zig-zags)
    01-16 07:20 -> 07:52         impulse 189.55 -> 189.90 (35 pips)
    07:52 -> 08:37               pullback into the PSY zone 189.70-189.80 (low 189.705)
    08:37 -> 08:57               bounce to a lower high 189.745
    08:57 -> 09:15               dip / base
    09:15 .. 09:19               bearish M1 candle, bullish engulfing candle (high 189.765),
                                 break of that high, M5 candle closing above 189.745

At ``as_of = 2024-01-16 09:20 UTC`` all ten checks pass (SL ~9.7 pips, TP = PSY 190.00 zone
edge 189.950, R:R ~1.9).  ``build_short_scenario`` mirrors prices around 190.000.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from gbpjpy_bot.data.csv_loader import write_candles_csv
from gbpjpy_bot.models import CANDLE_COLUMNS

WICK = 0.002
MIRROR_AXIS = 190.0
SCENARIO_START = pd.Timestamp("2024-01-15 00:00", tz="UTC")
SCENARIO_AS_OF = pd.Timestamp("2024-01-16 09:20", tz="UTC")
"""Decision instant at which the long scenario is complete (the last candle is stamped 09:19)."""

_D1 = "2024-01-15"
_D2 = "2024-01-16"

_BASE_WAYPOINTS: list[tuple[str, float]] = [
    (f"{_D1} 00:00", 188.300),
    (f"{_D1} 06:20", 188.900),
    (f"{_D1} 10:20", 188.550),
    (f"{_D1} 16:20", 189.150),
    (f"{_D1} 20:20", 188.850),
    (f"{_D2} 02:20", 189.450),
    (f"{_D2} 05:20", 189.150),
    (f"{_D2} 07:20", 189.550),
]
_IMPULSE_DIRECT: list[tuple[str, float]] = [(f"{_D2} 07:52", 189.900)]
_IMPULSE_WITH_EARLIER_REACTION: list[tuple[str, float]] = [
    (f"{_D2} 07:33", 189.840),
    (f"{_D2} 07:42", 189.770),  # dips into the zone and closes back above it: zone gets "worked off"
    (f"{_D2} 07:52", 189.900),
]
_PULLBACK: list[tuple[str, float]] = [
    (f"{_D2} 08:37", 189.705),
    (f"{_D2} 08:57", 189.745),
    (f"{_D2} 09:07", 189.720),
    (f"{_D2} 09:15", 189.741),
]
# (time, open, high, low, close) written by hand: bearish candle, bullish engulfing, follow-through
_FINAL_CANDLES: list[tuple[str, float, float, float, float]] = [
    (f"{_D2} 09:15", 189.741, 189.743, 189.733, 189.735),
    (f"{_D2} 09:16", 189.733, 189.765, 189.731, 189.762),
    (f"{_D2} 09:17", 189.762, 189.772, 189.760, 189.770),
    (f"{_D2} 09:18", 189.770, 189.778, 189.768, 189.775),
    (f"{_D2} 09:19", 189.775, 189.783, 189.773, 189.780),
]


def build_long_scenario(
    *, earlier_reaction: bool = False, spread_points: float = 15.0
) -> pd.DataFrame:
    """Return the M1 candle frame of the long scenario (UTC, ends with the 09:19 candle).

    Args:
        earlier_reaction: add a first touch of the 189.75 zone *before* the impulse top, so the
            zone counts as "worked off" (check 4 fails).
        spread_points: value of the ``spread`` column (MT5 points; 15 = 1.5 pips).
    """
    impulse = _IMPULSE_WITH_EARLIER_REACTION if earlier_reaction else _IMPULSE_DIRECT
    waypoints = _BASE_WAYPOINTS + impulse + _PULLBACK
    times = np.array([pd.Timestamp(t, tz="UTC").value / 6e10 for t, _ in waypoints])
    prices = np.array([p for _, p in waypoints])

    index = pd.date_range(SCENARIO_START, pd.Timestamp(f"{_D2} 09:15", tz="UTC"), freq="1min", inclusive="left")
    minute = index.asi8 / 6e10
    open_ = np.round(np.interp(minute, times, prices), 3)
    close = np.round(np.interp(minute + 1, times, prices), 3)
    path = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + WICK,
            "low": np.minimum(open_, close) - WICK,
            "close": close,
        },
        index=index,
    )

    final_index = pd.DatetimeIndex([pd.Timestamp(row[0], tz="UTC") for row in _FINAL_CANDLES])
    final = pd.DataFrame(
        [row[1:] for row in _FINAL_CANDLES], index=final_index, columns=["open", "high", "low", "close"]
    )

    frame = pd.concat([path, final])
    frame["tick_volume"] = 10.0 + (np.arange(len(frame)) % 5)
    frame["spread"] = float(spread_points)
    frame.index.name = "time"
    return frame.loc[:, list(CANDLE_COLUMNS)].astype("float64")


# Variant where the engulfing candle is the LAST candle of the M5 bucket: the M5 confirmation and the M1 trigger
# complete at the same minute (09:20) and the entry level 189.765 has not been broken yet.
_PENDING_FINAL_CANDLES: list[tuple[str, float, float, float, float]] = [
    (f"{_D2} 09:15", 189.741, 189.743, 189.733, 189.735),
    (f"{_D2} 09:16", 189.735, 189.739, 189.731, 189.738),
    (f"{_D2} 09:17", 189.738, 189.743, 189.736, 189.741),
    (f"{_D2} 09:18", 189.741, 189.743, 189.731, 189.733),
    (f"{_D2} 09:19", 189.733, 189.765, 189.731, 189.762),
]

# Continuations after the pending setup: (minutes, target close).  Entry 189.765, SL ~189.670, TP 189.950.
_OUTCOME_PATHS: dict[str, list[tuple[int, float]]] = {
    "win": [(3, 189.790), (5, 189.900), (6, 189.975)],  # +1R (~189.89) reached, then take-profit
    "loss": [(2, 189.780), (3, 189.700), (4, 189.620)],  # breaks the level, then falls through the stop-loss
    "be": [(4, 189.800), (3, 189.905), (4, 189.700), (4, 189.650)],  # +1R reached, back to the moved stop, lower
}


def build_pending_long_scenario(*, outcome: str = "win", spread_points: float = 15.0) -> pd.DataFrame:
    """Long setup that completes (10/10) at ``2024-01-16 09:20 UTC`` with an unbroken entry level.

    Args:
        outcome: ``"win"``, ``"loss"`` or ``"be"`` - how the price moves after the setup (for backtest tests).
        spread_points: value of the ``spread`` column.

    Raises:
        ValueError: for an unknown ``outcome``.
    """
    if outcome not in _OUTCOME_PATHS:
        raise ValueError(f"outcome must be one of {sorted(_OUTCOME_PATHS)}")
    base = build_long_scenario(spread_points=spread_points)
    kept = base.loc[base.index < pd.Timestamp(f"{_D2} 09:15", tz="UTC")]
    final_index = pd.DatetimeIndex([pd.Timestamp(r[0], tz="UTC") for r in _PENDING_FINAL_CANDLES])
    final = pd.DataFrame(
        [r[1:] for r in _PENDING_FINAL_CANDLES], index=final_index, columns=["open", "high", "low", "close"]
    )
    rows: list[tuple[float, float, float, float]] = []
    last = float(final["close"].iloc[-1])
    for minutes, target in _OUTCOME_PATHS[outcome]:
        for step in range(1, minutes + 1):
            close = round(last + (target - last) * step / minutes, 3)
            open_ = round(last if step == 1 else rows[-1][3], 3)
            rows.append((open_, max(open_, close) + WICK, min(open_, close) - WICK, close))
        last = target
    start = pd.Timestamp(f"{_D2} 09:20", tz="UTC")
    tail = pd.DataFrame(rows, index=pd.date_range(start, periods=len(rows), freq="1min"), columns=["open", "high", "low", "close"])
    frame = pd.concat([kept[["open", "high", "low", "close"]], final, tail])
    frame["tick_volume"] = 10.0 + (np.arange(len(frame)) % 5)
    frame["spread"] = float(spread_points)
    frame.index.name = "time"
    return frame.loc[:, list(CANDLE_COLUMNS)].astype("float64")


def mirror_scenario(frame: pd.DataFrame, axis: float = MIRROR_AXIS) -> pd.DataFrame:
    """Reflect prices around ``axis`` (long setup becomes the equivalent short setup)."""
    out = frame.copy()
    out["open"] = 2 * axis - frame["open"]
    out["close"] = 2 * axis - frame["close"]
    out["high"] = 2 * axis - frame["low"]
    out["low"] = 2 * axis - frame["high"]
    return out.round(3)


def build_short_scenario(
    *, earlier_reaction: bool = False, spread_points: float = 15.0
) -> pd.DataFrame:
    """Mirror image of :func:`build_long_scenario` (same timestamps, short setup)."""
    return mirror_scenario(
        build_long_scenario(earlier_reaction=earlier_reaction, spread_points=spread_points)
    )


def write_sample_csv(path: Union[str, Path], *, short: bool = False, outcome: Optional[str] = None) -> Path:
    """Write the scenario as canonical CSV and return its path.

    Args:
        path: target file.
        short: mirrored short setup.
        outcome: if given (``win``/``loss``/``be``) write the *pending* setup with that continuation
            (:func:`build_pending_long_scenario`) so ``backtest`` has a trade to simulate.
    """
    if outcome is not None:
        frame = build_pending_long_scenario(outcome=outcome)
        frame = mirror_scenario(frame) if short else frame
    else:
        frame = build_short_scenario() if short else build_long_scenario()
    target = Path(path)
    write_candles_csv(frame, target)
    return target
