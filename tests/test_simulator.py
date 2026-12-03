"""Tests for the M1 order simulator (entry, SL/TP precedence, spread, breakeven)."""

from __future__ import annotations

import pytest

from gbpjpy_bot.backtest.simulator import MarketArrays, simulate_order
from gbpjpy_bot.config import BreakevenCfg
from conftest import make_candles

PIP = 0.01
OFF = BreakevenCfg(enabled=False, trigger_r=1.0, offset_pips=0.0)
BE1 = BreakevenCfg(enabled=True, trigger_r=1.0, offset_pips=0.0)


def _arrays(base_cfg, rows, spread_points: float = 1e-6) -> MarketArrays:  # ~zero spread (0 would mean 'unknown')
    rows = [(*r, 1.0, spread_points) for r in rows]
    return MarketArrays.from_frame(make_candles("2024-01-16 09:00", rows), base_cfg)


def _long(arr, **kw):
    params = dict(valid_candles=3, breakeven=OFF, pip_size=PIP)
    params.update(kw)
    return simulate_order(arr, 0, "long", entry=100.00, sl=99.90, tp=100.20, **params)


def test_order_that_never_triggers_is_not_filled(base_cfg) -> None:
    arr = _arrays(base_cfg, [(99.95, 99.99, 99.9, 99.95)] * 5)
    assert not _long(arr).filled


def test_order_expires_after_valid_candles(base_cfg) -> None:
    flat = (99.95, 99.99, 99.92, 99.95)
    arr = _arrays(base_cfg, [flat, flat, flat, (99.95, 100.05, 99.95, 100.0)])
    assert not _long(arr, valid_candles=3).filled
    assert _long(arr, valid_candles=4).filled


def test_long_fills_at_level_plus_spread_and_hits_take_profit(base_cfg) -> None:
    arr = _arrays(base_cfg, [(99.95, 100.01, 99.95, 100.0), (100.0, 100.25, 100.0, 100.2)], spread_points=15.0)
    result = _long(arr)
    assert result.filled and result.fill_price == pytest.approx(100.015)  # level + 1.5 pips
    assert result.finished and result.outcome == "win" and result.exit_price == 100.20 and result.exit_index == 1


def test_short_fills_at_the_bid_and_exits_on_the_ask(base_cfg) -> None:
    # short entry 100.00 sl 100.10 tp 99.80; ask = bid + 1.5 pips
    arr = _arrays(
        base_cfg,
        [(100.05, 100.05, 99.99, 100.0), (100.0, 100.0, 99.90, 99.92), (99.92, 99.94, 99.78, 99.80)],
        spread_points=15.0,
    )
    result = simulate_order(arr, 0, "short", 100.00, 100.10, 99.80, valid_candles=3, breakeven=OFF, pip_size=PIP)
    assert result.filled and result.fill_price == pytest.approx(100.0)
    # TP is reached on the ask: low 99.78 + 0.015 = 99.795 <= 99.80
    assert result.outcome == "win" and result.exit_index == 2


def test_short_stop_uses_the_ask(base_cfg) -> None:
    # bid high 100.09 is below the stop, but the ask (100.09 + 0.015) is above it
    arr = _arrays(base_cfg, [(100.05, 100.05, 99.99, 100.0), (100.0, 100.09, 99.99, 100.05)], spread_points=15.0)
    result = simulate_order(arr, 0, "short", 100.00, 100.10, 99.80, valid_candles=3, breakeven=OFF, pip_size=PIP)
    assert result.outcome == "loss" and result.exit_price == pytest.approx(100.10)


def test_stop_loss_wins_when_both_levels_are_reachable_in_one_candle(base_cfg) -> None:
    arr = _arrays(base_cfg, [(99.95, 100.01, 99.95, 100.0), (100.0, 100.30, 99.80, 100.0)])
    assert _long(arr).outcome == "loss"


def test_gap_through_the_stop_exits_at_the_open(base_cfg) -> None:
    arr = _arrays(base_cfg, [(99.95, 100.01, 99.95, 100.0), (99.80, 99.85, 99.70, 99.75)])
    result = _long(arr)
    assert result.outcome == "loss" and result.exit_price == 99.80


def test_breakeven_moves_the_stop_from_the_next_candle(base_cfg) -> None:
    # entry 100.00, risk 10 pips -> +1R = 100.10. Candle 1 reaches 100.12 AND falls back to 99.95:
    # the move is only effective from candle 2, so candle 1 does not stop us out at breakeven.
    arr = _arrays(
        base_cfg,
        [(99.95, 100.01, 99.95, 100.0), (100.0, 100.12, 99.95, 100.0), (100.0, 100.01, 99.99, 100.0), (100.0, 100.0, 99.90, 99.92)],
    )
    result = _long(arr, breakeven=BE1)
    assert result.outcome == "be" and result.be_moved and result.exit_price == pytest.approx(100.0)
    assert result.exit_index == 2  # candle 2 touches 99.99 <= 100.00 (the moved stop)


def test_without_breakeven_the_same_path_ends_in_a_loss(base_cfg) -> None:
    arr = _arrays(
        base_cfg,
        [(99.95, 100.01, 99.95, 100.0), (100.0, 100.12, 99.95, 100.0), (100.0, 100.01, 99.99, 100.0), (100.0, 100.0, 99.85, 99.88)],
    )
    assert _long(arr, breakeven=OFF).outcome == "loss"


def test_trade_open_at_the_end_of_data_is_unfinished(base_cfg) -> None:
    arr = _arrays(base_cfg, [(99.95, 100.01, 99.95, 100.0), (100.0, 100.05, 99.95, 100.0)])
    result = _long(arr)
    assert result.filled and not result.finished
