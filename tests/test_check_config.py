"""``check-config``: server-time assessment, report text, CLI."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

from gbpjpy_bot.checkconfig import assess_server_time, render_check_config
from gbpjpy_bot.cli import main

from conftest import PROJECT_ROOT

TOL = 120.0


def test_correct_zone_in_winter_and_summer() -> None:
    # Europe/Athens: UTC+2 in winter, UTC+3 in summer.
    winter = assess_server_time(pd.Timestamp("2026-01-14 12:00:05"), pd.Timestamp("2026-01-14 10:00:00", tz="UTC"), "Europe/Athens", tolerance_seconds=TOL)
    assert winter.status == "ok" and winter.implied_offset_hours == 2.0
    summer = assess_server_time(pd.Timestamp("2026-07-14 12:00:00"), pd.Timestamp("2026-07-14 09:00:00", tz="UTC"), "Europe/Athens", tolerance_seconds=TOL)
    assert summer.status == "ok" and summer.implied_offset_hours == 3.0


def test_wrong_zone_is_a_mismatch() -> None:
    # the server runs UTC+3 but the config says a zone that is UTC+2 right now
    result = assess_server_time(pd.Timestamp("2026-01-14 13:00:00"), pd.Timestamp("2026-01-14 10:00:00", tz="UTC"), "Europe/Athens", tolerance_seconds=TOL)
    assert result.status == "mismatch"
    assert result.difference_seconds == pytest.approx(3600)  # converted time is one hour ahead of UTC
    assert "MISMATCH" in result.message and "broker.server_timezone" in result.message


def test_old_tick_cannot_be_verified() -> None:
    result = assess_server_time(pd.Timestamp("2026-01-14 05:41:13"), pd.Timestamp("2026-01-14 10:00:00", tz="UTC"), "Europe/Athens", tolerance_seconds=TOL)
    assert result.status == "unverifiable" and "market closed" in result.message


def test_render_without_mt5_shows_three_clocks(base_cfg) -> None:
    text, code = render_check_config(base_cfg, "config.yaml", system_utc=pd.Timestamp("2026-01-14 10:00:00", tz="UTC"), mt5_note="MT5 not available")
    assert code == 0
    assert "UTC (this computer)" in text and "2026-01-14 10:00:00" in text
    assert "Asia/Jerusalem (this computer)" in text and "2026-01-14 12:00:00" in text
    assert "server clock expected from config" in text and "MT5 not available" in text


def test_render_with_mt5_time_and_account(base_cfg) -> None:
    now = pd.Timestamp("2026-01-14 10:00:00", tz="UTC")
    text, code = render_check_config(base_cfg, "config.yaml", system_utc=now, reported=pd.Timestamp("2026-01-14 12:00:03"), account_type="DEMO")
    assert code == 0
    assert "MT5 server time (as reported)" in text and "2026-01-14 12:00:03" in text
    assert "converted to UTC" in text and "in Asia/Jerusalem" in text and "+2 h" in text
    assert "MT5 account type: DEMO" in text


def test_render_flags_mismatch_and_non_demo_with_exit_code_2(base_cfg) -> None:
    now = pd.Timestamp("2026-01-14 10:00:00", tz="UTC")
    _, bad_time = render_check_config(base_cfg, "config.yaml", system_utc=now, reported=pd.Timestamp("2026-01-14 13:00:00"), account_type="DEMO")
    assert bad_time == 2
    text, bad_account = render_check_config(base_cfg, "config.yaml", system_utc=now, reported=pd.Timestamp("2026-01-14 12:00:00"), account_type="REAL")
    assert bad_account == 2 and "NOT DEMO" in text


def test_cli_offline(capsys) -> None:
    assert main(["--config", str(PROJECT_ROOT / "config.yaml"), "check-config", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "Config OK" in out and "Asia/Jerusalem" in out and "--offline" in out


@pytest.mark.skipif(sys.platform == "win32", reason="on Windows this would contact a real terminal")
def test_cli_without_mt5_reports_it_and_still_succeeds(capsys) -> None:
    assert main(["--config", str(PROJECT_ROOT / "config.yaml"), "check-config"]) == 0
    assert "MT5 not available" in capsys.readouterr().out
