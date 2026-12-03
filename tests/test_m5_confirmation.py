"""Tests for the M5 confirmation, run on the synthetic long/short scenarios."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.data.resample import resample_ohlcv
from gbpjpy_bot.sample_data import SCENARIO_AS_OF, build_long_scenario, build_short_scenario
from gbpjpy_bot.strategy.m5_confirmation import find_m5_confirmation
from gbpjpy_bot.strategy.structure import find_structure

from conftest import override

PIP = 0.01


def _run(cfg, m1_full, as_of, direction):
    m1 = m1_full.loc[m1_full.index < as_of]
    m5 = resample_ohlcv(m1, "M5", as_of=as_of)
    m5c = cfg.m5_confirmation
    structure = find_structure(
        m5,
        m1,
        direction,
        timeframe="M5",
        lookback_bars=m5c.impulse_lookback_bars,
        min_impulse_pips=m5c.min_impulse_pips,
        pip_size=PIP,
    )
    return structure, find_m5_confirmation(m5, structure, direction, m5c, timeframe="M5", pip_size=PIP)


def test_long_confirmation_closes_above_the_lower_high(base_cfg) -> None:
    structure, result = _run(base_cfg, build_long_scenario(), SCENARIO_AS_OF, "long")
    assert structure.valid
    assert result.found
    assert result.candle_time == pd.Timestamp("2024-01-16 09:15", tz="UTC")
    assert result.swing_price == pytest.approx(189.747)
    assert "above swing high" in result.reason


def test_short_confirmation_mirror(base_cfg) -> None:
    _, result = _run(base_cfg, build_short_scenario(), SCENARIO_AS_OF, "short")
    assert result.found
    assert result.swing_price == pytest.approx(190.253)
    assert "below swing low" in result.reason


def test_not_confirmed_before_the_breakout_candle_closes(base_cfg) -> None:
    earlier = pd.Timestamp("2024-01-16 09:10", tz="UTC")  # M5 candle 09:05 is the last closed one
    _, result = _run(base_cfg, build_long_scenario(), earlier, "long")
    assert not result.found
    assert "no M5 close beyond the last swing" in result.reason


def test_confirmation_candle_must_be_one_of_the_first_n_after_the_pullback(base_cfg) -> None:
    cfg = override(base_cfg, m5_confirmation__max_bars_after_pullback=3)
    _, result = _run(cfg, build_long_scenario(), SCENARIO_AS_OF, "long")
    assert not result.found


def test_shallow_pullback_is_rejected(base_cfg) -> None:
    cfg = override(base_cfg, m5_confirmation__min_pullback_pips=50)
    _, result = _run(cfg, build_long_scenario(), SCENARIO_AS_OF, "long")
    assert not result.found and "pullback" in result.reason and "< minimum" in result.reason


def test_without_the_swing_rule_any_candle_in_trade_direction_counts(base_cfg) -> None:
    cfg = override(base_cfg, m5_confirmation__require_close_beyond_last_swing=False)
    _, result = _run(cfg, build_long_scenario(), SCENARIO_AS_OF, "long")
    assert result.found and result.swing_price is None
    assert result.candle_time == pd.Timestamp("2024-01-16 08:40", tz="UTC")  # first bullish candle after the low


def test_invalid_structure_is_reported(base_cfg) -> None:
    cfg = override(base_cfg, m5_confirmation__min_impulse_pips=500)
    _, result = _run(cfg, build_long_scenario(), SCENARIO_AS_OF, "long")
    assert not result.found and "no pullback structure" in result.reason
