"""Tests for time / pip helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.timeutils import (
    get_zoneinfo,
    localize_naive_to_utc,
    pips_to_price,
    points_to_pips,
    price_to_pips,
    resolve_timezone,
    timeframe_delta,
    timeframe_minutes,
    to_utc_timestamp,
    utc_offset_hours,
)

ATHENS = get_zoneinfo("Europe/Athens")


def test_timeframe_minutes() -> None:
    assert [timeframe_minutes(t) for t in ("M1", "M5", "M15", "H1")] == [1, 5, 15, 60]
    assert timeframe_minutes("h1") == 60
    assert timeframe_delta("M15") == pd.Timedelta(minutes=15)


def test_unknown_timeframe() -> None:
    with pytest.raises(ValueError):
        timeframe_minutes("W1")


def test_pip_conversions() -> None:
    assert price_to_pips(0.15, 0.01) == pytest.approx(15.0)
    assert pips_to_price(15, 0.01) == pytest.approx(0.15)
    assert points_to_pips(18, 0.001, 0.01) == pytest.approx(1.8)


def test_resolve_timezone_server_token() -> None:
    assert resolve_timezone("server", "Europe/Athens").key == "Europe/Athens"
    assert resolve_timezone("UTC").key == "UTC"
    with pytest.raises(ValueError):
        resolve_timezone("server")
    with pytest.raises(ValueError):
        resolve_timezone("Nope/Nowhere")


def test_localize_winter_and_summer_offsets() -> None:
    winter = localize_naive_to_utc(pd.DatetimeIndex(["2024-01-15 10:00"]), ATHENS)
    summer = localize_naive_to_utc(pd.DatetimeIndex(["2024-07-15 10:00"]), ATHENS)
    assert winter[0] == pd.Timestamp("2024-01-15 08:00", tz="UTC")  # UTC+2
    assert summer[0] == pd.Timestamp("2024-07-15 07:00", tz="UTC")  # UTC+3


def test_localize_handles_dst_end_repeated_hour() -> None:
    # Athens: 2024-10-27 04:00 EEST -> 03:00 EET, so wall-clock 03:xx happens twice.
    naive = pd.DatetimeIndex(
        ["2024-10-27 02:00", "2024-10-27 03:00", "2024-10-27 03:00", "2024-10-27 04:00"]
    )
    utc = localize_naive_to_utc(naive, ATHENS)
    assert list(utc) == [
        pd.Timestamp("2024-10-26 23:00", tz="UTC"),
        pd.Timestamp("2024-10-27 00:00", tz="UTC"),
        pd.Timestamp("2024-10-27 01:00", tz="UTC"),
        pd.Timestamp("2024-10-27 02:00", tz="UTC"),
    ]


def test_localize_dst_start_gap_is_shifted() -> None:
    # Athens: 2024-03-31 03:00 EET -> 04:00 EEST; 03:30 does not exist.
    utc = localize_naive_to_utc(pd.DatetimeIndex(["2024-03-31 03:30"]), ATHENS)
    assert utc[0] == pd.Timestamp("2024-03-31 01:00", tz="UTC")


def test_localize_keeps_aware_index_in_utc() -> None:
    aware = pd.DatetimeIndex(["2024-01-01 12:00"], tz="Asia/Jerusalem")
    assert localize_naive_to_utc(aware, ATHENS)[0] == pd.Timestamp("2024-01-01 10:00", tz="UTC")


def test_to_utc_timestamp() -> None:
    assert to_utc_timestamp("2024-01-15 10:00", ATHENS) == pd.Timestamp("2024-01-15 08:00", tz="UTC")
    assert to_utc_timestamp("2024-01-15 10:00+00:00", ATHENS) == pd.Timestamp("2024-01-15 10:00", tz="UTC")


def test_utc_offset_hours() -> None:
    assert utc_offset_hours(ATHENS, pd.Timestamp("2024-01-15 10:00", tz="UTC")) == 2.0
    assert utc_offset_hours(ATHENS, pd.Timestamp("2024-07-15 10:00", tz="UTC")) == 3.0
    assert utc_offset_hours(get_zoneinfo("Asia/Jerusalem"), pd.Timestamp("2024-01-15", tz="UTC")) == 2.0
