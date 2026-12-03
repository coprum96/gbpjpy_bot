"""Tests for swing-pivot detection."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.indicators.swings import find_pivots, last_pivot, pivots_of_kind

from conftest import make_candles, random_walk_candles


def _from_highs(highs: list[float], minutes: int = 5) -> pd.DataFrame:
    """Candles whose low is always ``high - 1``."""
    return make_candles(
        "2024-03-04 09:00", [(h - 0.5, h, h - 1.0, h - 0.5) for h in highs], minutes=minutes
    )


def test_known_pivots_n2() -> None:
    #           0   1   2   3   4   5   6   7   8  9
    highs = [10, 11, 12, 11, 10, 11, 13, 11, 10, 9]
    frame = _from_highs(highs)
    pivots = find_pivots(frame, 2)
    assert [(p.kind, p.position) for p in pivots] == [("high", 2), ("low", 4), ("high", 6)]
    top = pivots[0]
    assert top.price == 12.0
    assert top.time == frame.index[2]
    assert top.confirmed_position == 4
    assert top.confirmed_time == frame.index[4]
    assert pivots[1].price == 9.0  # the low of bar 4 (high 10 - 1)


def test_three_bars_each_side_like_the_config_default() -> None:
    highs = [1, 2, 3, 9, 3, 2, 1, 2, 3, 4]
    pivots = find_pivots(_from_highs(highs), 3)
    assert [(p.kind, p.position) for p in pivots if p.kind == "high"] == [("high", 3)]


def test_equal_highs_yield_a_single_pivot_the_first() -> None:
    frame = _from_highs([1, 2, 5, 5, 2, 1, 1])
    highs = pivots_of_kind(find_pivots(frame, 2), "high")
    assert [p.position for p in highs] == [2]


def test_equal_lows_yield_a_single_pivot_the_first() -> None:
    rows = [(5, 6, 5, 5.5), (4, 5, 4, 4.5), (3, 4, 1, 3.5), (3, 4, 1, 3.5), (4, 5, 4, 4.5), (5, 6, 5, 5.5), (5, 6, 5, 5.5)]
    frame = make_candles("2024-03-04 09:00", rows)
    lows = pivots_of_kind(find_pivots(frame, 2), "low")
    assert [p.position for p in lows] == [2]


def test_last_bars_are_never_reported_until_confirmed() -> None:
    frame = _from_highs([1, 2, 3, 9])  # 9 is the newest bar: cannot be confirmed
    assert find_pivots(frame, 2) == []


def test_too_short_frame_returns_empty() -> None:
    assert find_pivots(_from_highs([1, 2, 3, 2]), 2) == []
    assert find_pivots(_from_highs([]), 3) == []


def test_invalid_bars_each_side() -> None:
    with pytest.raises(ValueError):
        find_pivots(_from_highs([1, 2, 3]), 0)


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_no_lookahead_truncation_gives_subset(n: int) -> None:
    frame = random_walk_candles(250)
    full = find_pivots(frame, n)
    assert len(full) > 5
    for cut in (30, 77, 140, 249):
        partial = find_pivots(frame.iloc[:cut], n)
        expected = [p for p in full if p.confirmed_position < cut]
        assert partial == expected


def test_pivots_are_sorted_by_position() -> None:
    pivots = find_pivots(random_walk_candles(300), 3)
    positions = [p.position for p in pivots]
    assert positions == sorted(positions)


def test_last_pivot_and_confirmed_by() -> None:
    highs = [10, 11, 12, 11, 10, 11, 13, 11, 10, 9]
    pivots = find_pivots(_from_highs(highs), 2)
    latest_high = last_pivot(pivots, "high")
    assert latest_high is not None and latest_high.position == 6
    # at bar 5 the pivot at 6 was not yet confirmed (confirmed at bar 8)
    earlier = last_pivot(pivots, "high", confirmed_by=5)
    assert earlier is not None and earlier.position == 2
    assert last_pivot(pivots, "high", confirmed_by=3) is None
    assert last_pivot([], "low") is None
