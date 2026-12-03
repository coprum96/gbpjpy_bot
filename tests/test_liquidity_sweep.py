"""Tests for the liquidity-sweep bonus flag."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.strategy.liquidity_sweep import find_liquidity_sweep

from conftest import make_candles, override

PIP = 0.01
CALM = (100.01, 100.02, 100.00, 100.01)  # local extreme: low 100.00, high 100.02


def _frame(extra, calm=22, minutes=1):
    return make_candles("2024-03-04 09:00", [CALM] * calm + list(extra), minutes=minutes)


def _find(cfg, frames, direction="long", **kw):
    return find_liquidity_sweep(frames, direction, cfg.liquidity_sweep, pip_size=PIP, **kw)


def test_long_sweep_pierces_and_closes_back_immediately(base_cfg) -> None:
    frame = _frame([(100.01, 100.02, 99.95, 100.01)])  # 5-pip pierce, closes back inside
    result = _find(base_cfg, {"M1": frame})
    assert result.found and result.timeframe == "M1"
    assert result.pierce_pips == pytest.approx(5.0)
    assert result.time == frame.index[-1]


def test_close_back_within_three_candles_counts(base_cfg) -> None:
    below = (99.97, 99.98, 99.95, 99.96)
    back = (99.96, 100.02, 99.96, 100.01)
    assert _find(base_cfg, {"M1": _frame([below, below, back])}).found  # third candle closes back
    assert not _find(base_cfg, {"M1": _frame([below, below, below, back])}).found  # fourth is too late


def test_pierce_must_be_within_one_to_eight_pips(base_cfg) -> None:
    assert not _find(base_cfg, {"M1": _frame([(100.01, 100.02, 99.995, 100.01)])}).found  # 0.5 pip
    assert not _find(base_cfg, {"M1": _frame([(100.01, 100.02, 99.90, 100.01)])}).found  # 10 pips
    assert _find(base_cfg, {"M1": _frame([(100.01, 100.02, 99.99, 100.01)])}).found  # exactly 1 pip
    assert _find(base_cfg, {"M1": _frame([(100.01, 100.02, 99.92, 100.01)])}).found  # exactly 8 pips


def test_short_sweeps_highs(base_cfg) -> None:
    frame = _frame([(100.01, 100.07, 100.00, 100.01)])  # pierces 100.02 by 5 pips
    assert _find(base_cfg, {"M1": frame}, "short").found
    assert not _find(base_cfg, {"M1": frame}, "long").found


def test_candles_before_since_are_ignored(base_cfg) -> None:
    frame = _frame([(100.01, 100.02, 99.95, 100.01)])
    after = frame.index[-1] + pd.Timedelta(minutes=1)
    assert not _find(base_cfg, {"M1": frame}, since=after).found
    assert _find(base_cfg, {"M1": frame}, since=frame.index[-1]).found


def test_most_recent_timeframe_wins(base_cfg) -> None:
    m1 = _frame([(100.01, 100.02, 99.95, 100.01)])
    m5 = _frame([(100.01, 100.02, 99.95, 100.01)], minutes=5)
    result = _find(base_cfg, {"M1": m1, "M5": m5})
    assert result.found and result.timeframe == "M5"  # its candle opens later on the clock


def test_not_enough_history_missing_frame_and_disabled(base_cfg) -> None:
    short = make_candles("2024-03-04 09:00", [CALM] * 5)
    assert not _find(base_cfg, {"M1": short}).found
    assert not _find(base_cfg, {}).found
    disabled = override(base_cfg, liquidity_sweep__enabled=False)
    assert "disabled" in _find(disabled, {"M1": _frame([(100.01, 100.02, 99.95, 100.01)])}).reason
