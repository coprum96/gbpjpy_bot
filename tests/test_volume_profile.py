"""Tests for the volume profile / POC."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from gbpjpy_bot.indicators.volume_profile import compute_volume_profile, session_poc
from gbpjpy_bot.timeutils import get_zoneinfo

from conftest import flat_minutes, make_candles

BIN = 0.01
UTC = get_zoneinfo("UTC")


def test_single_flat_candle() -> None:
    frame = make_candles("2024-03-04 09:00", [(155.005, 155.005, 155.005, 155.005, 50)])
    profile = compute_volume_profile(frame, BIN, 70)
    assert profile is not None
    assert profile.poc_price == pytest.approx(155.005)
    assert profile.total_volume == 50
    assert profile.value_area_low == pytest.approx(155.00)
    assert profile.value_area_high == pytest.approx(155.01)


def test_volume_is_spread_over_touched_bins_and_poc_is_densest() -> None:
    # A spans bins 155.00..155.03 (4 bins, 100 each); B sits in bin 155.02 (+300)
    frame = make_candles(
        "2024-03-04 09:00",
        [(155.00, 155.04, 155.00, 155.04, 400), (155.02, 155.03, 155.02, 155.03, 300)],
    )
    profile = compute_volume_profile(frame, BIN, 70)
    assert profile is not None
    assert profile.volumes.tolist() == pytest.approx([100, 100, 400, 100])
    assert profile.first_bin == 15500
    assert profile.total_volume == pytest.approx(700)
    assert profile.poc_price == pytest.approx(155.025)
    # 70% of 700 = 490: POC 400 + one neighbour (tie -> upper) = 500
    assert profile.value_area_low == pytest.approx(155.02)
    assert profile.value_area_high == pytest.approx(155.04)


def test_value_area_expands_towards_the_heavier_side() -> None:
    # bins (low->high): 10, 20, 100 (POC), 5, 5 ; total 140 ; 70% = 98 -> POC alone is enough
    rows = [
        (155.00, 155.00, 155.00, 155.00, 10),
        (155.01, 155.01, 155.01, 155.01, 20),
        (155.02, 155.02, 155.02, 155.02, 100),
        (155.03, 155.03, 155.03, 155.03, 5),
        (155.04, 155.04, 155.04, 155.04, 5),
    ]
    frame = make_candles("2024-03-04 09:00", rows)
    narrow = compute_volume_profile(frame, BIN, 70)
    assert narrow is not None
    assert (narrow.value_area_low, narrow.value_area_high) == pytest.approx((155.02, 155.03))
    # 90% = 126: POC 100, +20 (lower neighbour beats 5) = 120, then 10 (lower) beats 5 (upper) = 130
    wide = compute_volume_profile(frame, BIN, 90)
    assert wide is not None
    assert (wide.value_area_low, wide.value_area_high) == pytest.approx((155.00, 155.03))
    full = compute_volume_profile(frame, BIN, 100)
    assert full is not None
    assert (full.value_area_low, full.value_area_high) == pytest.approx((155.00, 155.05))


def test_poc_tie_is_broken_towards_the_volume_weighted_mean() -> None:
    rows = [
        (155.000, 155.000, 155.000, 155.000, 100),  # bin 155.00
        (155.100, 155.100, 155.100, 155.100, 100),  # bin 155.10 (equal peak)
        (155.110, 155.110, 155.110, 155.110, 60),  # pulls the mean upward
    ]
    profile = compute_volume_profile(make_candles("2024-03-04 09:00", rows), BIN, 70)
    assert profile is not None
    assert profile.poc_price == pytest.approx(155.105)


def test_uniform_candle_spreads_volume_evenly() -> None:
    frame = make_candles("2024-03-04 09:00", [(155.00, 155.10, 155.00, 155.10, 1000)])
    profile = compute_volume_profile(frame, BIN, 70)
    assert profile is not None
    assert profile.volumes.tolist() == pytest.approx([100.0] * 10)
    assert profile.poc_price in (pytest.approx(155.045), pytest.approx(155.055))


def test_edge_prices_do_not_leak_into_extra_bins() -> None:
    # a candle exactly spanning one bin edge-to-edge occupies only that bin
    frame = make_candles("2024-03-04 09:00", [(155.01, 155.02, 155.01, 155.02, 80)])
    profile = compute_volume_profile(frame, BIN, 70)
    assert profile is not None
    assert len(profile.volumes) == 1
    assert profile.poc_price == pytest.approx(155.015)


def test_no_volume_returns_none_and_bad_args_raise() -> None:
    frame = make_candles("2024-03-04 09:00", [(155.0, 155.1, 154.9, 155.0, 0)])
    assert compute_volume_profile(frame, BIN, 70) is None
    assert compute_volume_profile(frame.iloc[0:0], BIN, 70) is None
    with pytest.raises(ValueError):
        compute_volume_profile(frame, 0, 70)
    with pytest.raises(ValueError):
        compute_volume_profile(frame, BIN, 0)
    with pytest.raises(ValueError):
        compute_volume_profile(frame, BIN, 101)


def test_matches_naive_reference_implementation() -> None:
    rng = np.random.default_rng(3)
    n = 200
    lows = 155 + rng.random(n) * 0.5
    highs = lows + rng.random(n) * 0.2
    vols = rng.integers(1, 50, n).astype(float)
    frame = pd.DataFrame(
        {"open": lows, "high": highs, "low": lows, "close": highs, "tick_volume": vols, "spread": 0.0},
        index=pd.date_range("2024-03-04", periods=n, freq="1min", tz="UTC"),
    )
    profile = compute_volume_profile(frame, BIN, 70)
    assert profile is not None
    reference: dict[int, float] = {}
    for low, high, vol in zip(lows, highs, vols):
        lo_b = int(np.floor(low / BIN + 1e-6))
        hi_b = max(lo_b, int(np.ceil(high / BIN - 1e-6)) - 1)
        for b in range(lo_b, hi_b + 1):
            reference[b] = reference.get(b, 0.0) + vol / (hi_b - lo_b + 1)
    for offset, volume in enumerate(profile.volumes):
        assert volume == pytest.approx(reference.get(profile.first_bin + offset, 0.0))
    assert profile.total_volume == pytest.approx(vols.sum())


# --------------------------------------------------------------------------- session_poc
def _days_frame(prices: dict[str, float], bars: int = 120, volumes: dict[str, float] | None = None) -> pd.DataFrame:
    """One block of ``bars`` flat M1 candles starting 08:00 UTC on each date, at that day's price."""
    parts = []
    for day, price in prices.items():
        vol = (volumes or {}).get(day, 10.0)
        parts.append(flat_minutes(f"{day} 08:00", bars, price, volume=vol))
    return pd.concat(parts)


PRICES = {
    "2024-03-04": 150.005,
    "2024-03-05": 151.005,
    "2024-03-06": 152.005,
    "2024-03-07": 153.005,
    "2024-03-08": 154.005,
}
AS_OF = pd.Timestamp("2024-03-08 10:00", tz="UTC")


def _poc(frame: pd.DataFrame, **kwargs):
    defaults = dict(day_tz=UTC, num_days=1, bin_size=BIN, value_area_pct=70)
    defaults.update(kwargs)
    return session_poc(frame, AS_OF, **defaults)


def test_daily_poc_uses_previous_completed_day_only() -> None:
    result = _poc(_days_frame(PRICES))
    assert result is not None
    assert result.days == (date(2024, 3, 7),)
    assert result.poc_price == pytest.approx(153.005)


def test_multi_day_poc_uses_heaviest_price_in_window() -> None:
    frame = _days_frame(PRICES, volumes={"2024-03-06": 50.0})
    result = _poc(frame, num_days=3)
    assert result is not None
    assert result.days == (date(2024, 3, 5), date(2024, 3, 6), date(2024, 3, 7))
    assert result.poc_price == pytest.approx(152.005)
    assert result.total_volume == pytest.approx(120 * (10 + 50 + 10))


def test_not_enough_completed_days_returns_none() -> None:
    assert _poc(_days_frame(PRICES), num_days=5) is None  # only 4 completed days exist
    assert _poc(_days_frame(PRICES), num_days=4) is not None


def test_future_data_never_changes_the_result() -> None:
    past = _days_frame(PRICES)  # ends with the 09:59 candle (closes exactly at AS_OF)
    future = flat_minutes("2024-03-08 10:00", 60, 199.005, volume=1000.0)  # must be invisible
    with_future = pd.concat([past, future])
    for include_current in (False, True):
        a = _poc(with_future, include_current_day=include_current)
        b = _poc(past, include_current_day=include_current)
        assert a is not None and b is not None
        assert a.poc_price == b.poc_price
        assert a.total_volume == b.total_volume
    developing = _poc(with_future, include_current_day=True)
    assert developing is not None and developing.total_volume == pytest.approx(120 * 10)


def test_current_candle_that_has_not_closed_is_excluded() -> None:
    frame = _days_frame(PRICES)
    early = pd.Timestamp("2024-03-08 08:30", tz="UTC")
    result = session_poc(
        frame, early, day_tz=UTC, num_days=1, bin_size=BIN, value_area_pct=70, include_current_day=True
    )
    assert result is not None
    assert result.total_volume == pytest.approx(30 * 10)  # candles 08:00..08:29


def test_include_current_day_builds_a_developing_profile() -> None:
    result = _poc(_days_frame(PRICES), include_current_day=True)
    assert result is not None
    assert result.days == (date(2024, 3, 8),)
    assert result.poc_price == pytest.approx(154.005)
    two = _poc(_days_frame(PRICES), include_current_day=True, num_days=2)
    assert two is not None and two.days == (date(2024, 3, 7), date(2024, 3, 8))


def test_include_current_day_without_current_data_returns_none() -> None:
    frame = _days_frame({k: v for k, v in PRICES.items() if k != "2024-03-08"})
    assert _poc(frame, include_current_day=True) is None


def test_stub_days_are_ignored_via_min_day_bars() -> None:
    tiny_day = flat_minutes("2024-03-09 00:00", 10, 199.005, volume=1000.0)  # short stub session
    as_of = pd.Timestamp("2024-03-10 09:00", tz="UTC")
    full = pd.concat([_days_frame(PRICES), tiny_day]).sort_index()
    common = dict(day_tz=UTC, num_days=1, bin_size=BIN, value_area_pct=70)
    ignoring = session_poc(full, as_of, min_day_bars=60, **common)
    counting = session_poc(full, as_of, min_day_bars=0, **common)
    assert ignoring is not None and counting is not None
    assert ignoring.days == (date(2024, 3, 8),)  # stub skipped, last real day used
    assert counting.days == (date(2024, 3, 9),)  # without the filter the stub wins


def test_day_boundary_follows_the_configured_timezone() -> None:
    athens = get_zoneinfo("Europe/Athens")  # UTC+2 in early March
    index = pd.date_range("2024-03-06 20:00", "2024-03-08 04:59", freq="1min", tz="UTC", name="time")
    frame = pd.DataFrame(
        {"open": 150.005, "high": 150.005, "low": 150.005, "close": 150.005, "tick_volume": 5.0, "spread": 0.0},
        index=index,
    )
    result = session_poc(
        frame,
        pd.Timestamp("2024-03-08 05:00", tz="UTC"),  # local 07:00 on 03-08
        day_tz=athens,
        num_days=1,
        bin_size=BIN,
        value_area_pct=70,
        min_day_bars=1000,
    )
    assert result is not None
    # local 03-07 spans 22:00 UTC (03-06) .. 22:00 UTC (03-07) = 1440 candles; 03-06 local has only 120
    assert result.days == (date(2024, 3, 7),)
    assert result.total_volume == pytest.approx(1440 * 5.0)


def test_empty_and_invalid_inputs() -> None:
    assert _poc(_days_frame(PRICES).iloc[0:0]) is None
    with pytest.raises(ValueError):
        _poc(_days_frame(PRICES), num_days=0)
