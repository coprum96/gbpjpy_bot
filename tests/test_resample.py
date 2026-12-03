"""Tests for M1 -> higher-timeframe resampling."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.data.resample import closed_bars, resample_ohlcv
from gbpjpy_bot.models import validate_candles

from conftest import flat_minutes, make_candles, random_walk_candles


def _m1_ramp(start: str, count: int) -> pd.DataFrame:
    """M1 candles whose values make aggregation easy to verify."""
    rows = []
    for i in range(count):
        base = 100.0 + i
        rows.append((base, base + 0.5, base - 0.5, base + 0.2, float(i + 1), float(i)))
    return make_candles(start, rows)


def test_m5_aggregation_values() -> None:
    m1 = _m1_ramp("2024-03-04 09:00", 10)  # exactly two M5 buckets
    m5 = resample_ohlcv(m1, "M5")
    assert list(m5.index) == [pd.Timestamp("2024-03-04 09:00", tz="UTC"), pd.Timestamp("2024-03-04 09:05", tz="UTC")]
    first = m5.iloc[0]
    assert first["open"] == 100.0  # open of 09:00
    assert first["high"] == 104.5  # max high 09:00..09:04
    assert first["low"] == 99.5
    assert first["close"] == pytest.approx(104.2)  # close of 09:04
    assert first["tick_volume"] == 1 + 2 + 3 + 4 + 5
    assert first["spread"] == 4.0  # spread of the last M1 candle
    validate_candles(m5)


def test_incomplete_last_bucket_is_dropped() -> None:
    m1 = _m1_ramp("2024-03-04 09:00", 12)  # 09:10 bucket has only 2 candles
    m5 = resample_ohlcv(m1, "M5")
    assert len(m5) == 2
    assert m5.index[-1] == pd.Timestamp("2024-03-04 09:05", tz="UTC")


def test_as_of_limits_what_is_visible() -> None:
    m1 = _m1_ramp("2024-03-04 09:00", 30)
    at = pd.Timestamp("2024-03-04 09:07", tz="UTC")
    m5 = resample_ohlcv(m1, "M5", as_of=at)
    assert list(m5.index) == [pd.Timestamp("2024-03-04 09:00", tz="UTC")]
    # exactly on the bucket boundary the bucket is complete
    m5_boundary = resample_ohlcv(m1, "M5", as_of=pd.Timestamp("2024-03-04 09:10", tz="UTC"))
    assert len(m5_boundary) == 2


def test_no_lookahead_truncated_equals_full_with_as_of() -> None:
    m1 = random_walk_candles(600, minutes=1)
    at = m1.index[333] + pd.Timedelta(minutes=1)
    full = resample_ohlcv(m1, "M15", as_of=at)
    truncated = resample_ohlcv(m1.loc[m1.index < at], "M15")
    pd.testing.assert_frame_equal(full, truncated)


def test_gaps_do_not_create_empty_buckets() -> None:
    a = flat_minutes("2024-03-04 09:00", 5, 100.0)
    b = flat_minutes("2024-03-04 12:00", 5, 101.0)
    m5 = resample_ohlcv(pd.concat([a, b]), "M5")
    assert list(m5.index) == [pd.Timestamp("2024-03-04 09:00", tz="UTC"), pd.Timestamp("2024-03-04 12:00", tz="UTC")]
    assert not m5.isna().any().any()


def test_h1_alignment_and_completeness() -> None:
    m1 = flat_minutes("2024-03-04 08:30", 150, 100.0)  # 08:30 .. 10:59
    h1 = resample_ohlcv(m1, "H1")
    # 08:00 bucket is partial (starts 08:30) but its end passed: it is kept as the data it has;
    # the 10:00 bucket is complete at 11:00; 09:00 complete.
    assert list(h1.index) == [
        pd.Timestamp("2024-03-04 08:00", tz="UTC"),
        pd.Timestamp("2024-03-04 09:00", tz="UTC"),
        pd.Timestamp("2024-03-04 10:00", tz="UTC"),
    ]
    assert h1["tick_volume"].tolist() == [300.0, 600.0, 600.0]


def test_same_timeframe_returns_copy() -> None:
    m1 = _m1_ramp("2024-03-04 09:00", 5)
    out = resample_ohlcv(m1, "M1")
    pd.testing.assert_frame_equal(out, m1)
    assert out is not m1


def test_non_multiple_timeframe_raises() -> None:
    m5 = make_candles("2024-03-04 09:00", [(1, 1, 1, 1)] * 6, minutes=5)
    with pytest.raises(ValueError, match="multiple"):
        resample_ohlcv(m5, "M5", source_timeframe="M15")
    with pytest.raises(ValueError):
        resample_ohlcv(m5, "W1", source_timeframe="M5")


def test_empty_frame() -> None:
    empty = resample_ohlcv(_m1_ramp("2024-03-04 09:00", 3).iloc[0:0], "M5")
    assert empty.empty


def test_closed_bars() -> None:
    m5 = make_candles("2024-03-04 09:00", [(1, 1, 1, 1)] * 4, minutes=5)
    at = pd.Timestamp("2024-03-04 09:12", tz="UTC")
    visible = closed_bars(m5, "M5", at)
    assert list(visible.index) == [pd.Timestamp("2024-03-04 09:00", tz="UTC"), pd.Timestamp("2024-03-04 09:05", tz="UTC")]
    exact = closed_bars(m5, "M5", pd.Timestamp("2024-03-04 09:15", tz="UTC"))
    assert len(exact) == 3
