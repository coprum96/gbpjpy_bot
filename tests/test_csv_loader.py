"""Tests for the candle CSV loader / writer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from gbpjpy_bot.data.csv_loader import load_candles_csv, write_candles_csv
from gbpjpy_bot.models import CANDLE_COLUMNS
from gbpjpy_bot.timeutils import get_zoneinfo

UTC = get_zoneinfo("UTC")
ATHENS = get_zoneinfo("Europe/Athens")


def _write(tmp_path: Path, text: str, name: str = "m1.csv") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_canonical_utc_with_z_suffix(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "time,open,high,low,close,tick_volume,spread\n"
        "2024-03-04T07:00:00Z,189.512,189.534,189.498,189.520,87,18\n"
        "2024-03-04T07:01:00Z,189.520,189.540,189.510,189.530,64,20\n",
    )
    frame = load_candles_csv(path, ATHENS)  # tz must be ignored: offsets are explicit
    assert list(frame.columns) == list(CANDLE_COLUMNS)
    assert frame.index[0] == pd.Timestamp("2024-03-04 07:00", tz="UTC")
    assert frame.iloc[0].to_dict() == {
        "open": 189.512,
        "high": 189.534,
        "low": 189.498,
        "close": 189.520,
        "tick_volume": 87.0,
        "spread": 18.0,
    }


def test_canonical_naive_times_use_given_timezone(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "time,open,high,low,close,tick_volume,spread\n2024-01-15 10:00:00,1,2,0.5,1.5,5,0\n",
    )
    frame = load_candles_csv(path, ATHENS)
    assert frame.index[0] == pd.Timestamp("2024-01-15 08:00", tz="UTC")
    assert load_candles_csv(path, UTC).index[0] == pd.Timestamp("2024-01-15 10:00", tz="UTC")


def test_mt5_export_tab_separated_in_server_time(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2024.03.04\t09:00:00\t189.512\t189.534\t189.498\t189.520\t87\t0\t18\n"
        "2024.03.04\t09:01:00\t189.520\t189.540\t189.510\t189.530\t64\t0\t20\n",
    )
    frame = load_candles_csv(path, ATHENS)
    assert frame.index[0] == pd.Timestamp("2024-03-04 07:00", tz="UTC")  # EET = UTC+2
    assert frame["tick_volume"].tolist() == [87.0, 64.0]  # TICKVOL, not VOL
    assert frame["spread"].tolist() == [18.0, 20.0]


def test_mt5_export_comma_separated(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<TICKVOL>,<VOL>,<SPREAD>\n"
        "2024.07.01,12:00:00,1.0,2.0,0.5,1.5,10,0,3\n",
    )
    frame = load_candles_csv(path, ATHENS)
    assert frame.index[0] == pd.Timestamp("2024-07-01 09:00", tz="UTC")  # EEST = UTC+3


def test_mt4_style_volume_column_is_tick_volume(tmp_path: Path) -> None:
    path = _write(tmp_path, "time,open,high,low,close,volume\n2024-01-01 00:00,1,2,0.5,1.5,42\n")
    assert load_candles_csv(path, UTC)["tick_volume"].iloc[0] == 42.0


def test_missing_optional_columns_default_to_zero(tmp_path: Path) -> None:
    path = _write(tmp_path, "time,open,high,low,close\n2024-01-01 00:00,1,2,0.5,1.5\n")
    frame = load_candles_csv(path, UTC)
    assert frame["tick_volume"].iloc[0] == 0.0 and frame["spread"].iloc[0] == 0.0


def test_unsorted_rows_are_sorted_and_duplicates_keep_last(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "time,open,high,low,close,tick_volume,spread\n"
        "2024-03-04T07:02:00Z,3,3,3,3,1,0\n"
        "2024-03-04T07:00:00Z,1,1,1,1,1,0\n"
        "2024-03-04T07:01:00Z,2,2,2,2,1,0\n"
        "2024-03-04T07:01:00Z,2.5,2.5,2.5,2.5,9,0\n",
    )
    frame = load_candles_csv(path, UTC)
    assert frame.index.is_monotonic_increasing and frame.index.is_unique
    assert frame["close"].tolist() == [1.0, 2.5, 3.0]


def test_missing_price_column_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "time,open,high,low\n2024-01-01 00:00,1,2,0.5\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_candles_csv(path, UTC)


def test_missing_time_column_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "open,high,low,close\n1,2,0.5,1.5\n")
    with pytest.raises(ValueError, match="time"):
        load_candles_csv(path, UTC)


def test_inconsistent_ohlc_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "time,open,high,low,close\n2024-01-01 00:00,1,0.9,0.5,1.0\n")
    with pytest.raises(ValueError, match="OHLC"):
        load_candles_csv(path, UTC)


def test_mixed_offset_and_naive_times_raise(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "time,open,high,low,close\n2024-01-01T00:00:00Z,1,2,0.5,1.5\n2024-01-01 00:01:00,1,2,0.5,1.5\n",
    )
    with pytest.raises(ValueError, match="mixes"):
        load_candles_csv(path, UTC)


def test_header_only_and_empty_files_return_empty_frame(tmp_path: Path) -> None:
    assert load_candles_csv(_write(tmp_path, "time,open,high,low,close\n", "a.csv"), UTC).empty
    assert load_candles_csv(_write(tmp_path, "", "b.csv"), UTC).empty


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_candles_csv(tmp_path / "absent.csv", UTC)


def test_write_then_read_roundtrip(tmp_path: Path) -> None:
    index = pd.date_range("2024-03-04 07:00", periods=3, freq="1min", tz="UTC", name="time")
    frame = pd.DataFrame(
        {
            "open": [1.0, 1.1, 1.2],
            "high": [1.2, 1.3, 1.4],
            "low": [0.9, 1.0, 1.1],
            "close": [1.1, 1.2, 1.3],
            "tick_volume": [10.0, 20.0, 30.0],
            "spread": [15.0, 16.0, 17.0],
        },
        index=index,
    )
    path = tmp_path / "out" / "m1.csv"
    write_candles_csv(frame, path)
    loaded = load_candles_csv(path, ATHENS)  # explicit 'Z' offsets -> tz irrelevant
    pd.testing.assert_frame_equal(loaded, frame, check_freq=False)
