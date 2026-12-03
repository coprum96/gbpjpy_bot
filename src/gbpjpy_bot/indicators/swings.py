"""Swing pivots (fractals) with N bars on each side.

A **pivot high** at bar ``i`` needs ``high[i]`` to be strictly greater than the
highs of the ``N`` bars on its left and greater-or-equal to the highs of the
``N`` bars on its right (so a double top yields one pivot, the first).  Pivot
lows are the mirror image.

Look-ahead safety: a pivot at position ``i`` is only *known* once ``N`` more
bars have closed, i.e. from position ``i + N`` on (``confirmed_position``).
:func:`find_pivots` never reports a pivot whose right-hand window is not yet
fully inside the data, so running it on a frame truncated at "now" is safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

PivotKind = Literal["high", "low"]


@dataclass(frozen=True)
class Pivot:
    """A confirmed swing point.

    Attributes:
        position: integer position of the pivot bar in the analysed frame.
        time: open time of the pivot bar.
        kind: ``"high"`` or ``"low"``.
        price: the pivot bar's high (for ``"high"``) or low (for ``"low"``).
        confirmed_position: position of the bar whose close confirms the pivot.
        confirmed_time: open time of that bar.
    """

    position: int
    time: pd.Timestamp
    kind: PivotKind
    price: float
    confirmed_position: int
    confirmed_time: pd.Timestamp


def find_pivots(frame: pd.DataFrame, bars_each_side: int) -> list[Pivot]:
    """Find all confirmed swing highs and lows.

    Args:
        frame: candle frame (only ``high`` / ``low`` are used).
        bars_each_side: ``N``, the number of bars required on each side.

    Returns:
        Pivots ordered by ``position`` (a high precedes a low on the same bar).

    Raises:
        ValueError: if ``bars_each_side < 1``.
    """
    if bars_each_side < 1:
        raise ValueError("bars_each_side must be >= 1")
    n = bars_each_side
    length = len(frame)
    if length < 2 * n + 1:
        return []

    highs = frame["high"].to_numpy(dtype="float64")
    lows = frame["low"].to_numpy(dtype="float64")
    windows_high = sliding_window_view(highs, n)  # row j covers bars [j, j+n)
    windows_low = sliding_window_view(lows, n)
    max_win = windows_high.max(axis=1)
    min_win = windows_low.min(axis=1)

    # candidate bars i in [n, length - n - 1]; left window = row i-n, right window = row i+1
    positions = np.arange(n, length - n)
    left_max = max_win[positions - n]
    right_max = max_win[positions + 1]
    left_min = min_win[positions - n]
    right_min = min_win[positions + 1]

    is_high = (highs[positions] > left_max) & (highs[positions] >= right_max)
    is_low = (lows[positions] < left_min) & (lows[positions] <= right_min)

    index = frame.index
    pivots: list[Pivot] = []
    for pos, high_flag, low_flag in zip(positions.tolist(), is_high.tolist(), is_low.tolist()):
        if high_flag:
            pivots.append(
                Pivot(pos, index[pos], "high", float(highs[pos]), pos + n, index[pos + n])
            )
        if low_flag:
            pivots.append(Pivot(pos, index[pos], "low", float(lows[pos]), pos + n, index[pos + n]))
    return pivots


def pivots_of_kind(pivots: list[Pivot], kind: PivotKind) -> list[Pivot]:
    """Filter ``pivots`` to one kind, preserving order."""
    return [p for p in pivots if p.kind == kind]


def last_pivot(
    pivots: list[Pivot],
    kind: PivotKind,
    *,
    confirmed_by: Optional[int] = None,
) -> Optional[Pivot]:
    """Return the most recent pivot of ``kind``.

    Args:
        pivots: output of :func:`find_pivots`.
        kind: ``"high"`` or ``"low"``.
        confirmed_by: if given, only pivots with ``confirmed_position <=
            confirmed_by`` are considered (what was known at that bar).
    """
    for pivot in reversed(pivots):
        if pivot.kind != kind:
            continue
        if confirmed_by is not None and pivot.confirmed_position > confirmed_by:
            continue
        return pivot
    return None
