"""Tests for the M1 engulfing trigger."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.strategy.m1_trigger import find_m1_trigger, is_engulfing

from conftest import make_candles, override

PIP = 0.01
FLAT = (100.00, 100.01, 99.99, 100.00)
BEAR = (100.00, 100.01, 99.89, 99.90)  # previous candle: down
BULL_ENGULF = (99.89, 100.13, 99.88, 100.12)  # body 23 pips of a 25-pip range, covers the body above
START = "2024-03-04 09:00"


def _frame(rows):
    return make_candles(START, rows)


def _engulf(cfg, prev, cur, direction="long"):
    return is_engulfing(prev[0], prev[3], cur[0], cur[1], cur[2], cur[3], direction, cfg.m1_trigger, PIP)


def test_bullish_engulfing_is_recognised(base_cfg) -> None:
    assert _engulf(base_cfg, BEAR, BULL_ENGULF)


def test_body_must_cover_the_previous_body(base_cfg) -> None:
    not_covering = (99.92, 100.00, 99.91, 99.99)  # opens above the previous close, closes below its open
    assert not _engulf(base_cfg, BEAR, not_covering)


def test_previous_candle_must_be_bearish_for_a_bullish_engulfing(base_cfg) -> None:
    previous_bullish = (99.90, 100.01, 99.89, 100.00)
    assert not _engulf(base_cfg, previous_bullish, (99.99, 100.13, 99.98, 100.12))


def test_body_must_be_at_least_two_pips(base_cfg) -> None:
    prev = (100.00, 100.01, 99.99, 99.995)
    tiny = (99.99, 100.015, 99.99, 100.01)  # body 2 pips - 0.001 = passes? (0.02 exactly)
    assert _engulf(base_cfg, prev, (99.99, 100.015, 99.99, 100.01))  # exactly 2.0 pips is accepted
    assert not _engulf(base_cfg, prev, (99.99, 100.012, 99.99, 100.009))  # 1.9 pips
    assert tiny[3] - tiny[0] == pytest.approx(0.02)


def test_body_must_be_at_least_half_of_the_range(base_cfg) -> None:
    long_wicks = (99.89, 100.30, 99.60, 100.12)  # body 23 of a 70-pip range = 33%
    assert not _engulf(base_cfg, BEAR, long_wicks)


def test_zero_range_candle_is_rejected(base_cfg) -> None:
    assert not _engulf(base_cfg, BEAR, (100.0, 100.0, 100.0, 100.0))


def test_bearish_engulfing_mirror(base_cfg) -> None:
    prev_bull = (100.00, 100.11, 99.99, 100.10)
    bear_engulf = (100.11, 100.12, 99.87, 99.88)
    assert _engulf(base_cfg, prev_bull, bear_engulf, "short")
    assert not _engulf(base_cfg, prev_bull, bear_engulf, "long")


def test_find_pending_trigger_uses_the_candle_high(base_cfg) -> None:
    m1 = _frame([FLAT, FLAT, BEAR, BULL_ENGULF])
    trigger = find_m1_trigger(m1, "long", base_cfg.m1_trigger, pip_size=PIP)
    assert trigger.found
    assert trigger.candle_time == pd.Timestamp("2024-03-04 09:03", tz="UTC")
    assert trigger.entry_price == pytest.approx(100.13)
    assert not trigger.triggered and trigger.triggered_time is None
    assert trigger.expires_at == pd.Timestamp("2024-03-04 09:09", tz="UTC")  # closes 09:04 + 5 candles
    assert "pending" in trigger.reason


def test_trigger_reports_when_the_entry_level_was_broken(base_cfg) -> None:
    follow = (100.12, 100.14, 100.10, 100.13)  # high 100.14 > 100.13
    m1 = _frame([FLAT, BEAR, BULL_ENGULF, (100.12, 100.12, 100.08, 100.09), follow])
    trigger = find_m1_trigger(m1, "long", base_cfg.m1_trigger, pip_size=PIP)
    assert trigger.found and trigger.triggered
    assert trigger.triggered_time == pd.Timestamp("2024-03-04 09:04", tz="UTC")
    assert "already broken at 09:04" in trigger.reason


def test_trigger_expires_after_valid_candles(base_cfg) -> None:
    quiet = [(100.12, 100.12, 100.10, 100.11)] * 5
    still_valid = _frame([FLAT, BEAR, BULL_ENGULF] + quiet)  # engulfing is 5 candles old
    assert find_m1_trigger(still_valid, "long", base_cfg.m1_trigger, pip_size=PIP).found
    expired = _frame([FLAT, BEAR, BULL_ENGULF] + quiet + [(100.11, 100.12, 100.10, 100.11)])
    result = find_m1_trigger(expired, "long", base_cfg.m1_trigger, pip_size=PIP)
    assert not result.found and "no bullish engulfing" in result.reason


def test_validity_window_follows_config(base_cfg) -> None:
    cfg = override(base_cfg, m1_trigger__valid_candles=1)
    quiet = [(100.12, 100.12, 100.10, 100.11)] * 2
    m1 = _frame([FLAT, BEAR, BULL_ENGULF] + quiet)
    assert not find_m1_trigger(m1, "long", cfg.m1_trigger, pip_size=PIP).found


def test_most_recent_engulfing_wins(base_cfg) -> None:
    second_bear = (100.14, 100.15, 100.03, 100.04)
    second_bull = (100.03, 100.27, 100.02, 100.26)
    m1 = _frame([BEAR, BULL_ENGULF, second_bear, second_bull])
    trigger = find_m1_trigger(m1, "long", base_cfg.m1_trigger, pip_size=PIP)
    assert trigger.entry_price == pytest.approx(100.27)


def test_candles_before_not_before_are_ignored(base_cfg) -> None:
    m1 = _frame([FLAT, BEAR, BULL_ENGULF, (100.12, 100.12, 100.10, 100.11)])
    after_it = pd.Timestamp("2024-03-04 09:03", tz="UTC")
    assert not find_m1_trigger(m1, "long", base_cfg.m1_trigger, pip_size=PIP, not_before=after_it).found
    at_it = pd.Timestamp("2024-03-04 09:02", tz="UTC")
    assert find_m1_trigger(m1, "long", base_cfg.m1_trigger, pip_size=PIP, not_before=at_it).found


def test_entry_offset_is_applied(base_cfg) -> None:
    cfg = override(base_cfg, m1_trigger__entry_offset_pips=0.5)
    trigger = find_m1_trigger(_frame([FLAT, BEAR, BULL_ENGULF]), "long", cfg.m1_trigger, pip_size=PIP)
    assert trigger.entry_price == pytest.approx(100.135)


def test_short_trigger_enters_on_the_low(base_cfg) -> None:
    prev_bull = (100.00, 100.11, 99.99, 100.10)
    bear_engulf = (100.11, 100.12, 99.87, 99.88)
    trigger = find_m1_trigger(_frame([FLAT, prev_bull, bear_engulf]), "short", base_cfg.m1_trigger, pip_size=PIP)
    assert trigger.found and trigger.entry_price == pytest.approx(99.87)
    assert "bearish engulfing" in trigger.reason


def test_too_few_candles(base_cfg) -> None:
    assert not find_m1_trigger(_frame([FLAT]), "long", base_cfg.m1_trigger, pip_size=PIP).found
