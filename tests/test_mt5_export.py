"""Strict MT5 export loader: format, time conversion, integrity checks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from gbpjpy_bot.data.mt5_export import DataProblem, REQUIRED_COLUMNS, load_mt5_export

from conftest import override
from mt5_helpers import MT5_HEADER, forex_weeks, write_mt5_export


@pytest.fixture(scope="module")
def weeks() -> pd.DataFrame:
    return forex_weeks("2024-01-07", 3)  # winter: Sunday 22:00 UTC opens, no DST changes


def load(cfg, path):
    return load_mt5_export(path, cfg)


def lines_of(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def rewrite(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------ happy path
def test_loads_a_clean_export_and_reports_ok(base_cfg, weeks, tmp_path) -> None:
    path = write_mt5_export(weeks, tmp_path / "gbpjpy.csv")  # server = Europe/Athens
    frame, report = load(base_cfg, path)
    assert len(frame) == len(weeks)
    assert frame.index.equals(weeks.index)  # offset 0 to Israel + Athens server = exact UTC in winter
    assert list(frame.columns) == ["open", "high", "low", "close", "tick_volume", "spread"]
    assert not report.hard_problems and not report.soft_problems
    assert report.window_coverage_pct == pytest.approx(100.0)
    assert report.weekly_open.weeks == 2 and report.weekly_open.passed
    text = report.render()
    assert "Israel time = server time +0 h" in text and "DATA CHECKS: all passed" in text
    assert "first candle: server 2024-01-08 00:00 -> Israel 2024-01-08 00:00" in text and "UTC 2024-01-07 22:00" in text


def test_the_israel_offset_is_a_config_value_and_shifts_utc(base_cfg, weeks, tmp_path) -> None:
    path = write_mt5_export(weeks, tmp_path / "gbpjpy.csv", fixed_offset_hours=3.0)  # a server three hours ahead of UTC
    cfg = override(base_cfg, study__server_time__server_to_israel_offset_hours=-1.0)  # Israel (UTC+2) = server - 1 h
    frame, report = load(cfg, path)
    assert frame.index.equals(weeks.index)
    assert "Israel time = server time -1 h" in report.render()
    assert report.weekly_open.passed
    wrong, wrong_report = load(override(base_cfg, study__server_time__server_to_israel_offset_hours=0.0), path)
    assert wrong.index[0] == weeks.index[0] + pd.Timedelta(hours=1)  # a wrong offset shifts every candle by the error ...
    assert not wrong_report.weekly_open.passed  # ... and the weekly-open check notices
    assert any("weekly-open" in p for p in wrong_report.soft_problems)


def test_server_timezone_mode_uses_the_dst_rule(base_cfg, tmp_path) -> None:
    summer = forex_weeks("2024-06-02", 2)  # EU and Israel both on summer time (UTC+3)
    path = write_mt5_export(summer, tmp_path / "gbpjpy.csv")
    frame, report = load(override(base_cfg, study__server_time__mode="server_timezone"), path)
    assert frame.index.equals(summer.index)
    assert "broker.server_timezone 'Europe/Athens'" in report.render()


def test_spread_statistics_and_zero_spread_share(base_cfg, weeks, tmp_path) -> None:
    frame = weeks.copy()
    frame.iloc[:100, frame.columns.get_loc("spread")] = 0.0
    _, report = load(base_cfg, write_mt5_export(frame, tmp_path / "a.csv"))
    assert report.zero_spread_share == pytest.approx(100 / len(frame))
    assert report.spread_pips_median == pytest.approx(1.8)  # 18 points = 1.8 pips


# ------------------------------------------------------------------------------ hard problems
def test_missing_file(base_cfg, tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load(base_cfg, tmp_path / "nope.csv")


def test_comma_separated_file_is_rejected(base_cfg, weeks, tmp_path) -> None:
    path = write_mt5_export(weeks.iloc[:50], tmp_path / "a.csv")
    path.write_text(path.read_text().replace("\t", ","))
    with pytest.raises(DataProblem, match="tab-separated"):
        load(base_cfg, path)


def test_missing_column_is_named(base_cfg, weeks, tmp_path) -> None:
    path = write_mt5_export(weeks.iloc[:50], tmp_path / "a.csv")
    path.write_text(path.read_text().replace("<SPREAD>", "<SPRD>"))
    with pytest.raises(DataProblem, match="SPREAD"):
        load(base_cfg, path)


def test_duplicate_timestamps_stop_the_load(base_cfg, weeks, tmp_path) -> None:
    path = write_mt5_export(weeks.iloc[:200], tmp_path / "a.csv")
    rows = lines_of(path)
    rows.insert(60, rows[60])
    rewrite(path, rows)
    with pytest.raises(DataProblem) as info:
        load(base_cfg, path)
    assert "1 duplicate timestamp" in str(info.value)
    assert info.value.report is not None and info.value.report.duplicates == 1


def test_rows_out_of_order_stop_the_load(base_cfg, weeks, tmp_path) -> None:
    path = write_mt5_export(weeks.iloc[:200], tmp_path / "a.csv")
    rows = lines_of(path)
    rows[50], rows[51] = rows[51], rows[50]
    rewrite(path, rows)
    with pytest.raises(DataProblem, match="time order") as info:
        load(base_cfg, path)
    assert info.value.report.out_of_order == 1  # type: ignore[union-attr]


def test_inconsistent_ohlc_and_bad_values_stop_the_load(base_cfg, weeks, tmp_path) -> None:
    path = write_mt5_export(weeks.iloc[:50], tmp_path / "a.csv")
    rows = lines_of(path)
    parts = rows[10].split("\t")
    parts[3] = "100.000"  # HIGH far below OPEN/CLOSE
    rows[10] = "\t".join(parts)
    rewrite(path, rows)
    with pytest.raises(DataProblem, match="inconsistent OHLC"):
        load(base_cfg, path)

    parts = rows[10].split("\t")
    parts[3] = "abc"
    rows[10] = "\t".join(parts)
    rewrite(path, rows)
    with pytest.raises(DataProblem, match="non-numeric HIGH"):
        load(base_cfg, path)


def test_negative_spread_and_bad_time_stop_the_load(base_cfg, weeks, tmp_path) -> None:
    path = write_mt5_export(weeks.iloc[:50], tmp_path / "a.csv")
    rows = lines_of(path)
    parts = rows[5].split("\t")
    parts[8] = "-3"
    rows[5] = "\t".join(parts)
    rewrite(path, rows)
    with pytest.raises(DataProblem, match="negative SPREAD"):
        load(base_cfg, path)
    parts[8] = "3"
    parts[0] = "2024-01-08"  # wrong date format
    rows[5] = "\t".join(parts)
    rewrite(path, rows)
    with pytest.raises(DataProblem, match="unparsable DATE/TIME"):
        load(base_cfg, path)


def test_required_columns_are_the_mt5_ones() -> None:
    assert REQUIRED_COLUMNS == ("DATE", "TIME", "OPEN", "HIGH", "LOW", "CLOSE", "TICKVOL", "VOL", "SPREAD")
    assert MT5_HEADER.count("\t") == len(REQUIRED_COLUMNS) - 1


# ------------------------------------------------------------------------------ gaps
def test_weekend_gaps_are_not_data_gaps(base_cfg, weeks, tmp_path) -> None:
    _, report = load(base_cfg, write_mt5_export(weeks, tmp_path / "a.csv"))
    assert report.weekend_gaps == 2 and report.data_gaps == 0


def test_hole_inside_an_entry_window_is_a_warning(base_cfg, weeks, tmp_path) -> None:
    # remove 20 minutes inside Tuesday 2024-01-09 10:00-13:00 Israel (= 08:00-11:00 UTC)
    hole = (weeks.index >= pd.Timestamp("2024-01-09 09:00", tz="UTC")) & (weeks.index < pd.Timestamp("2024-01-09 09:20", tz="UTC"))
    path = write_mt5_export(weeks[~hole], tmp_path / "a.csv")
    frame, report = load(base_cfg, path)
    assert len(frame) == len(weeks) - 20
    assert report.data_gaps == 1 and report.longest_gap_minutes == 21
    assert any("inside the entry windows" in p for p in report.soft_problems)
    assert "20 candles missing inside an entry window" in report.window_gaps[0]
    assert report.window_coverage_pct < 100.0


def test_short_hole_inside_a_window_is_tolerated_and_hole_outside_is_not_a_warning(base_cfg, weeks, tmp_path) -> None:
    short = (weeks.index >= pd.Timestamp("2024-01-09 09:00", tz="UTC")) & (weeks.index < pd.Timestamp("2024-01-09 09:03", tz="UTC"))
    outside = (weeks.index >= pd.Timestamp("2024-01-10 03:00", tz="UTC")) & (weeks.index < pd.Timestamp("2024-01-10 05:00", tz="UTC"))
    _, report = load(base_cfg, write_mt5_export(weeks[~(short | outside)], tmp_path / "a.csv"))
    assert report.data_gaps == 2
    assert not report.soft_problems  # 3 missing minutes <= 5, and 05:00-07:00 Israel is not a window


def test_a_dst_gap_candle_is_dropped_and_reported(base_cfg, tmp_path) -> None:
    march = forex_weeks("2024-03-24", 1)  # the week of Israel's spring clock change (Friday 2024-03-29, 02:00 -> 03:00)
    path = write_mt5_export(march, tmp_path / "a.csv")  # server clock is still on winter time that Friday
    frame, report = load(base_cfg, path)
    assert report.dropped_dst_gap == 60
    assert len(frame) == len(march) - 60
    assert "2024-03-29" in report.timezone_crosscheck  # the cross-check names the day on which the fixed offset is off
