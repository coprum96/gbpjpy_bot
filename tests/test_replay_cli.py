"""Tests for ``replay-at`` / ``make-sample`` and the synthetic scenarios."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from gbpjpy_bot.cli import main
from gbpjpy_bot.data.csv_loader import load_candles_csv
from gbpjpy_bot.models import validate_candles
from gbpjpy_bot.sample_data import (
    SCENARIO_AS_OF,
    build_long_scenario,
    build_short_scenario,
    write_sample_csv,
)
from gbpjpy_bot.timeutils import get_zoneinfo

from conftest import PROJECT_ROOT


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A throw-away project root with its own config, news file and sample data."""
    shutil.copy(PROJECT_ROOT / "config.yaml", tmp_path / "config.yaml")
    (tmp_path / "data" / "sample").mkdir(parents=True)
    shutil.copy(PROJECT_ROOT / "data" / "news.csv", tmp_path / "data" / "news.csv")
    write_sample_csv(tmp_path / "data" / "sample" / "GBPJPY_M1.csv")
    return tmp_path


def _run(project: Path, *args: str) -> int:
    return main(["--config", str(project / "config.yaml"), *args])


# --------------------------------------------------------------------------- replay-at
def test_replay_at_prints_all_ten_results(project, capsys) -> None:
    code = _run(project, "replay-at", "2024-01-16 09:19", "--tz", "UTC")
    out = capsys.readouterr().out
    assert code == 0
    assert out.count("[PASS]") == 10 and "[FAIL]" not in out
    for number in range(1, 11):
        assert f"{number:>2}. " in out
    assert "RESULT: 10/10 passed -> ENTRY ALLOWED" in out
    assert "Plan [long]: entry 189.765" in out


def test_replay_header_shows_utc_server_and_israel_clocks(project, capsys) -> None:
    _run(project, "replay-at", "2024-01-16 09:19", "--tz", "UTC")
    header = capsys.readouterr().out.splitlines()[0]
    assert "09:19 UTC" in header and "11:19 server (Europe/Athens)" in header and "11:19 Asia/Jerusalem" in header


def test_naive_timestamp_defaults_to_israel_time(project, capsys) -> None:
    code = _run(project, "replay-at", "2024-01-16 11:19")  # Israel = UTC+2 in January
    assert code == 0 and "10/10 passed" in capsys.readouterr().out


def test_server_timezone_option(project, capsys) -> None:
    assert _run(project, "replay-at", "2024-01-16 11:19", "--tz", "server") == 0
    assert "10/10 passed" in capsys.readouterr().out


def test_explicit_utc_offset_in_the_timestamp(project, capsys) -> None:
    assert _run(project, "replay-at", "2024-01-16T09:19:00Z") == 0
    assert "10/10 passed" in capsys.readouterr().out


def test_replay_earlier_instant_shows_failures(project, capsys) -> None:
    assert _run(project, "replay-at", "2024-01-16 09:09", "--tz", "UTC") == 0
    out = capsys.readouterr().out
    assert "[FAIL]  5." in out and "[FAIL]  6." in out
    assert "NO ENTRY" in out


def test_forced_direction_is_labelled(project, capsys) -> None:
    _run(project, "replay-at", "2024-01-16 09:19", "--tz", "UTC", "--direction", "short")
    out = capsys.readouterr().out
    assert "Direction: short [forced with --direction]" in out
    assert "[FAIL]  2." in out


def test_news_blackout_from_the_csv_file(project, capsys) -> None:
    (project / "data" / "news.csv").write_text(
        "timestamp,currency,impact,title\n2024-01-16 11:30,GBP,high,UK CPI\n", encoding="utf-8"
    )
    _run(project, "replay-at", "2024-01-16 09:19", "--tz", "UTC")
    out = capsys.readouterr().out
    assert "[FAIL] 10." in out and "UK CPI" in out and out.count("[PASS]") == 9


def test_missing_news_file_blocks_entries(project, capsys) -> None:
    (project / "data" / "news.csv").unlink()
    _run(project, "replay-at", "2024-01-16 09:19", "--tz", "UTC")
    assert "[FAIL] 10." in capsys.readouterr().out


def test_unknown_candle_time_is_an_error(project, capsys) -> None:
    code = _run(project, "replay-at", "2024-01-20 09:00", "--tz", "UTC")
    captured = capsys.readouterr()
    assert code == 2 and "no M1 candle opens at 2024-01-20 09:00" in captured.err


def test_bad_timestamp_and_bad_timezone_are_errors(project, capsys) -> None:
    assert _run(project, "replay-at", "not a time") == 2
    assert _run(project, "replay-at", "2024-01-16 09:19", "--tz", "Mars/Base") == 2
    assert "error:" in capsys.readouterr().err


def test_missing_csv_is_an_error(project, capsys) -> None:
    (project / "data" / "sample" / "GBPJPY_M1.csv").unlink()
    assert _run(project, "replay-at", "2024-01-16 09:19", "--tz", "UTC") == 2
    assert "not found" in capsys.readouterr().err


def test_csv_option_overrides_the_configured_file(project, tmp_path, capsys) -> None:
    other = tmp_path / "short.csv"
    write_sample_csv(other, short=True)
    assert _run(project, "replay-at", "2024-01-16 09:19", "--tz", "UTC", "--csv", str(other)) == 0
    assert "Direction: short [H1 trend]" in capsys.readouterr().out


def test_replay_writes_all_ten_checks_to_the_log_file(project) -> None:
    _run(project, "replay-at", "2024-01-16 09:19", "--tz", "UTC")
    log = (project / "logs" / "gbpjpy_bot.log").read_text(encoding="utf-8")
    assert sum(" check " in line and "PASS" in line for line in log.splitlines()) == 10
    assert "checklist 10/10 -> ENTRY ALLOWED" in log


# --------------------------------------------------------------------------- make-sample / module entry
def test_make_sample_writes_a_loadable_csv(tmp_path, capsys) -> None:
    shutil.copy(PROJECT_ROOT / "config.yaml", tmp_path / "config.yaml")
    assert main(["--config", str(tmp_path / "config.yaml"), "make-sample", "--short"]) == 0
    target = tmp_path / "data" / "sample" / "GBPJPY_M1.csv"
    frame = load_candles_csv(target, get_zoneinfo("UTC"))
    assert frame.index[-1] == pd.Timestamp("2024-01-16 09:19", tz="UTC")
    assert "short" in capsys.readouterr().out


def test_python_dash_m_entry_point() -> None:
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
    done = subprocess.run(
        [sys.executable, "-m", "gbpjpy_bot", "replay-at", "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd=PROJECT_ROOT,
        check=False,
    )
    assert done.returncode == 0 and "replay-at" in done.stdout


# --------------------------------------------------------------------------- scenarios
def test_scenarios_are_valid_candle_frames() -> None:
    for frame in (build_long_scenario(), build_short_scenario(), build_long_scenario(earlier_reaction=True)):
        validate_candles(frame)
        assert frame.index[0] == pd.Timestamp("2024-01-15 00:00", tz="UTC")
        assert frame.index[-1] == SCENARIO_AS_OF - pd.Timedelta(minutes=1)
        assert frame.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=1)).all()


def test_short_scenario_is_the_mirror_of_the_long_one() -> None:
    long, short = build_long_scenario(), build_short_scenario()
    pd.testing.assert_series_equal(short["close"], 380.0 - long["close"], check_names=False, atol=1e-9)
    pd.testing.assert_series_equal(short["high"], 380.0 - long["low"], check_names=False, atol=1e-9)


def test_earlier_reaction_variant_only_differs_before_the_impulse_top() -> None:
    a, b = build_long_scenario(), build_long_scenario(earlier_reaction=True)
    assert (a.index == b.index).all()
    differing = a.index[(a["close"] != b["close"]).to_numpy()]
    assert differing.min() >= pd.Timestamp("2024-01-16 07:20", tz="UTC")
    assert differing.max() <= pd.Timestamp("2024-01-16 07:52", tz="UTC")


# ------------------------------------------------------------------ step 5: paper / demo-live
def test_paper_command_runs_the_engine_and_writes_journals(project, capsys) -> None:
    write_sample_csv(project / "data" / "sample" / "GBPJPY_M1.csv", outcome="win")
    assert _run(project, "paper", "-q") == 0
    out = capsys.readouterr().out
    assert "1 trade(s) closed, 1 win(s)" in out and "Balance 1000.00 ->" in out
    paper_dir = project / "journal" / "paper"
    assert (paper_dir / "trades.csv").exists() and (paper_dir / "journal.sqlite").exists() and (paper_dir / "risk_state.json").exists()
    assert not (project / "journal" / "trades.csv").exists()  # the live journal location stays untouched


def test_paper_command_starts_fresh_unless_asked_to_keep(project, capsys) -> None:
    write_sample_csv(project / "data" / "sample" / "GBPJPY_M1.csv", outcome="win")
    assert _run(project, "paper", "-q") == 0
    assert _run(project, "paper", "-q") == 0
    rows = (project / "journal" / "paper" / "trades.csv").read_text().strip().splitlines()
    assert len(rows) == 2  # header + one trade, not two trades


def test_demo_live_refuses_the_csv_broker_type(project, capsys) -> None:
    text = (project / "config.yaml").read_text().replace('type: "mt5"', 'type: "csv"')
    (project / "config.yaml").write_text(text)
    assert _run(project, "demo-live") == 2
    assert 'broker.type: "mt5"' in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="needs a machine without the MT5 terminal")
def test_demo_live_explains_that_mt5_needs_windows(project, capsys) -> None:
    assert _run(project, "demo-live") == 2
    assert "Windows" in capsys.readouterr().err


# ------------------------------------------------------------------------- step 6: study
def test_study_without_the_export_explains_where_to_put_it(project, capsys) -> None:
    assert _run(project, "study") == 2
    err = capsys.readouterr().err
    assert "MT5 export not found" in err and "never falls back to the synthetic sample" in err


def test_study_check_data_only_prints_the_data_report(project, capsys) -> None:
    from mt5_helpers import forex_weeks, write_mt5_export

    write_mt5_export(forex_weeks("2024-01-07", 2), project / "data" / "GBPJPY_M1.csv")
    assert _run(project, "study", "--check-data-only") == 0
    out = capsys.readouterr().out
    assert "SERVER TIME -> ISRAEL" in out and "DATA CHECKS: all passed" in out


def test_study_stops_on_duplicate_rows_and_on_window_holes(project, capsys) -> None:
    from mt5_helpers import forex_weeks, write_mt5_export

    frame = forex_weeks("2024-01-07", 2)
    path = write_mt5_export(frame, project / "data" / "GBPJPY_M1.csv")
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows[:100] + [rows[99]] + rows[100:]) + "\n")
    assert _run(project, "study", "--check-data-only", "--accept-data-warnings") == 2  # duplicates are never accepted
    assert "duplicate timestamp" in capsys.readouterr().out

    hole = (frame.index >= pd.Timestamp("2024-01-09 09:00", tz="UTC")) & (frame.index < pd.Timestamp("2024-01-09 09:30", tz="UTC"))
    write_mt5_export(frame[~hole], path)
    assert _run(project, "study", "--check-data-only") == 2
    captured = capsys.readouterr()
    assert "inside the entry windows" in captured.out and "STOPPED" in captured.err
    assert _run(project, "study", "--check-data-only", "--accept-data-warnings") == 0  # a hole may be accepted explicitly
