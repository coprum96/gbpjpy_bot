"""Tests for the impulse / pullback structure."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.strategy.structure import find_structure

from conftest import make_candles

PIP = 0.01

# 08:00 .. 08:25 (M5). Impulse 189.50 -> 189.90 (40 pips), extreme in the 08:15 candle.
M5_LONG = make_candles(
    "2024-03-04 08:00",
    [
        (189.55, 189.58, 189.50, 189.56),
        (189.56, 189.65, 189.55, 189.64),
        (189.64, 189.75, 189.62, 189.74),
        (189.74, 189.90, 189.72, 189.88),
        (189.88, 189.89, 189.80, 189.82),
        (189.82, 189.84, 189.78, 189.79),
    ],
    minutes=5,
)
# M1 after the extreme candle closed (08:20 ..): pullback low 189.70 at 08:24
M1_AFTER = make_candles(
    "2024-03-04 08:20",
    [
        (189.85, 189.86, 189.80, 189.81),
        (189.81, 189.82, 189.78, 189.79),
        (189.79, 189.80, 189.75, 189.76),
        (189.76, 189.77, 189.72, 189.73),
        (189.73, 189.74, 189.70, 189.72),
        (189.72, 189.76, 189.71, 189.75),
    ],
)


def _long(**kwargs):
    defaults = dict(timeframe="M5", lookback_bars=24, min_impulse_pips=15, pip_size=PIP)
    defaults.update(kwargs)
    return find_structure(M5_LONG, M1_AFTER, "long", **defaults)


def test_long_structure_numbers() -> None:
    s = _long()
    assert s.valid
    assert s.extreme_price == pytest.approx(189.90)
    assert s.extreme_time == pd.Timestamp("2024-03-04 08:15", tz="UTC")
    assert s.start_price == pytest.approx(189.50)
    assert s.impulse_pips == pytest.approx(40.0)
    assert s.window_start == pd.Timestamp("2024-03-04 08:20", tz="UTC")
    assert s.pullback_price == pytest.approx(189.70)
    assert s.pullback_time == pd.Timestamp("2024-03-04 08:24", tz="UTC")
    assert s.pullback_pips == pytest.approx(20.0)
    assert s.pullback_pct == pytest.approx(50.0)


def test_impulse_below_minimum_is_invalid() -> None:
    s = _long(min_impulse_pips=45)
    assert not s.valid and "no M5 impulse" in s.reason


def test_extreme_outside_lookback_is_ignored() -> None:
    s = _long(lookback_bars=2)  # only the last two M5 candles are scanned
    assert not s.valid


def test_too_few_candles_is_invalid() -> None:
    s = find_structure(M5_LONG.iloc[:1], M1_AFTER, "long", timeframe="M5", lookback_bars=24, min_impulse_pips=1, pip_size=PIP)
    assert not s.valid


def test_no_m1_after_the_extreme_means_zero_pullback() -> None:
    s = find_structure(
        M5_LONG.iloc[:4], M1_AFTER.iloc[0:0], "long", timeframe="M5", lookback_bars=24, min_impulse_pips=15, pip_size=PIP
    )
    assert s.valid and s.pullback_time is None
    assert s.pullback_pips == 0.0 and s.pullback_pct == 0.0


def test_pullback_ignores_m1_candles_before_the_extreme_closed() -> None:
    early_low = make_candles("2024-03-04 08:10", [(189.0, 189.1, 188.9, 189.0)])  # inside the extreme's M5 candle
    m1 = pd.concat([early_low, M1_AFTER])
    s = find_structure(M5_LONG, m1, "long", timeframe="M5", lookback_bars=24, min_impulse_pips=15, pip_size=PIP)
    assert s.pullback_price == pytest.approx(189.70)


def test_short_is_the_mirror_image() -> None:
    def mirror(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out["open"], out["close"] = 380 - frame["open"], 380 - frame["close"]
        out["high"], out["low"] = 380 - frame["low"], 380 - frame["high"]
        return out

    s = find_structure(
        mirror(M5_LONG), mirror(M1_AFTER), "short", timeframe="M5", lookback_bars=24, min_impulse_pips=15, pip_size=PIP
    )
    assert s.valid
    assert s.extreme_price == pytest.approx(190.10)
    assert s.start_price == pytest.approx(190.50)
    assert s.impulse_pips == pytest.approx(40.0)
    assert s.pullback_price == pytest.approx(190.30)
    assert s.pullback_pct == pytest.approx(50.0)
