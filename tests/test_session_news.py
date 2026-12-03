"""Tests for the session window and the news blackout."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from gbpjpy_bot.strategy.news import NewsCalendar, NewsEvent, check_news_blackout, load_news
from gbpjpy_bot.strategy.session import check_session

from conftest import override


def _utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


# --------------------------------------------------------------------------- session
@pytest.mark.parametrize(
    "when_utc,expected",
    [
        ("2024-01-16 07:59", False),  # 09:59 Israel (UTC+2)
        ("2024-01-16 08:00", True),  # 10:00 - start is inclusive
        ("2024-01-16 10:59", True),  # 12:59
        ("2024-01-16 11:00", False),  # 13:00 - end is exclusive
        ("2024-01-16 13:59", False),  # 15:59
        ("2024-01-16 14:00", True),  # 16:00 - second window
        ("2024-01-16 16:59", True),  # 18:59
        ("2024-01-16 17:00", False),  # 19:00
        ("2024-07-16 07:00", True),  # 10:00 Israel (UTC+3, summer time)
        ("2024-07-16 06:59", False),
        ("2024-01-20 08:00", False),  # Saturday
        ("2024-01-21 08:00", False),  # Sunday
    ],
)
def test_entry_windows(base_cfg, when_utc, expected) -> None:
    result = check_session(_utc(when_utc), base_cfg.session)
    assert result.passed is expected


def test_reason_names_day_time_and_window(base_cfg) -> None:
    inside = check_session(_utc("2024-01-16 08:30"), base_cfg.session)
    assert "Tue 10:30" in inside.reason and "10:00-13:00" in inside.reason
    outside = check_session(_utc("2024-01-16 12:00"), base_cfg.session)
    assert "Tue 14:00" in outside.reason and "10:00-13:00, 16:00-19:00 Asia/Jerusalem" in outside.reason


def test_windows_and_days_come_from_config(base_cfg) -> None:
    cfg = override(base_cfg, session__trading_days=[1], session__windows=[{"start": "10:00", "end": "11:00"}])
    assert check_session(_utc("2024-01-16 08:30"), cfg.session).passed  # Tue 10:30 Israel
    assert not check_session(_utc("2024-01-16 09:30"), cfg.session).passed  # Tue 11:30
    assert not check_session(_utc("2024-01-17 08:30"), cfg.session).passed  # Wed


@pytest.mark.parametrize(
    "when_utc,expected",
    [
        ("2024-01-16 05:00", True),  # Tue 07:00 Israel: no time filter in any_time mode
        ("2024-01-16 12:00", True),  # Tue 14:00
        ("2024-01-16 21:29", True),  # Tue 23:29
        ("2024-01-16 21:30", False),  # Tue 23:30 - rollover block starts
        ("2024-01-16 22:30", False),  # Tue 00:30 next day (Wed) - still blocked across midnight
        ("2024-01-16 22:59", False),  # Wed 00:59
        ("2024-01-16 23:00", True),  # Wed 01:00 - block over
        ("2024-01-19 19:59", True),  # Fri 21:59
        ("2024-01-19 20:00", False),  # Fri 22:00 - Friday cut-off
        ("2024-01-20 08:00", False),  # Saturday
    ],
)
def test_any_time_mode_keeps_rollover_friday_and_day_filters(base_cfg, when_utc, expected) -> None:
    cfg = override(base_cfg, session__mode="any_time")
    assert check_session(_utc(when_utc), cfg.session).passed is expected


def test_windows_mode_also_applies_rollover_and_friday_blocks(base_cfg) -> None:
    cfg = override(base_cfg, session__windows=[{"start": "00:00", "end": "23:59"}])
    assert not check_session(_utc("2024-01-16 22:30"), cfg.session).passed  # Wed 00:30 rollover
    assert not check_session(_utc("2024-01-19 20:30"), cfg.session).passed  # Fri 22:30
    assert check_session(_utc("2024-01-18 20:30"), cfg.session).passed  # Thu 22:30 is fine


def test_blocks_can_be_disabled(base_cfg) -> None:
    cfg = override(
        base_cfg,
        session__mode="any_time",
        session__rollover_block={"enabled": False, "start": "23:30", "end": "01:00"},
        session__friday_block={"enabled": False, "weekday": 4, "after": "22:00"},
    )
    assert check_session(_utc("2024-01-16 22:30"), cfg.session).passed
    assert check_session(_utc("2024-01-19 20:30"), cfg.session).passed


# --------------------------------------------------------------------------- news loading
def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "news.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_news_parses_times_in_the_file_timezone(base_cfg, tmp_path) -> None:
    path = _write(
        tmp_path,
        "timestamp,currency,impact,title\n"
        "2024-01-16 09:30,gbp,High,UK CPI\n"
        "2024-01-16T12:00:00+00:00,JPY,high,BoJ\n"
        "\n",
    )
    calendar = load_news(path, base_cfg.news_blackout)
    assert calendar.error is None and len(calendar.events) == 2
    cpi, boj = calendar.events
    assert cpi.time == _utc("2024-01-16 07:30")  # Israel is UTC+2 in January
    assert (cpi.currency, cpi.impact, cpi.title) == ("GBP", "high", "UK CPI")
    assert boj.time == _utc("2024-01-16 12:00")


def test_header_only_file_is_an_empty_calendar(base_cfg, tmp_path) -> None:
    calendar = load_news(_write(tmp_path, "timestamp,currency,impact,title\n"), base_cfg.news_blackout)
    assert calendar.error is None and calendar.events == ()


def test_missing_file_bad_header_and_bad_timestamp_report_errors(base_cfg, tmp_path) -> None:
    assert "not found" in (load_news(tmp_path / "nope.csv", base_cfg.news_blackout).error or "")
    bad_header = load_news(_write(tmp_path, "when,ccy\n1,2\n"), base_cfg.news_blackout)
    assert "missing columns" in (bad_header.error or "")
    bad_time = load_news(_write(tmp_path, "timestamp,currency,impact,title\nsoon,GBP,high,x\n"), base_cfg.news_blackout)
    assert "bad timestamp" in (bad_time.error or "") and "line 2" in (bad_time.error or "")


def test_project_news_template_loads(base_cfg) -> None:
    calendar = load_news(base_cfg.resolve_path(base_cfg.news_blackout.file), base_cfg.news_blackout)
    assert calendar.error is None


# --------------------------------------------------------------------------- blackout
EVENT_TIME = _utc("2024-01-16 09:30")
CALENDAR = NewsCalendar(
    (
        NewsEvent(EVENT_TIME, "GBP", "high", "UK CPI"),
        NewsEvent(_utc("2024-01-16 13:00"), "USD", "high", "NFP"),
        NewsEvent(_utc("2024-01-16 15:00"), "JPY", "low", "minor data"),
    )
)


@pytest.mark.parametrize(
    "when,blocked",
    [
        ("2024-01-16 09:14", False),
        ("2024-01-16 09:15", True),  # 15 min before - inclusive
        ("2024-01-16 09:30", True),
        ("2024-01-16 09:45", True),  # 15 min after - inclusive
        ("2024-01-16 09:46", False),
    ],
)
def test_blackout_boundaries(base_cfg, when, blocked) -> None:
    result = check_news_blackout(_utc(when), CALENDAR, base_cfg.news_blackout)
    assert result.passed is (not blocked)


def test_reason_describes_the_event(base_cfg) -> None:
    result = check_news_blackout(EVENT_TIME, CALENDAR, base_cfg.news_blackout)
    assert "GBP high 'UK CPI'" in result.reason


def test_other_currencies_and_low_impact_are_ignored(base_cfg) -> None:
    assert check_news_blackout(_utc("2024-01-16 13:00"), CALENDAR, base_cfg.news_blackout).passed  # USD
    assert check_news_blackout(_utc("2024-01-16 15:00"), CALENDAR, base_cfg.news_blackout).passed  # low impact JPY


def test_window_length_comes_from_config(base_cfg) -> None:
    cfg = override(base_cfg, news_blackout__minutes_before=5, news_blackout__minutes_after=0)
    assert check_news_blackout(_utc("2024-01-16 09:20"), CALENDAR, cfg.news_blackout).passed
    assert not check_news_blackout(_utc("2024-01-16 09:25"), CALENDAR, cfg.news_blackout).passed
    assert check_news_blackout(_utc("2024-01-16 09:31"), CALENDAR, cfg.news_blackout).passed


def test_disabled_blackout_always_passes(base_cfg) -> None:
    cfg = override(base_cfg, news_blackout__enabled=False)
    assert check_news_blackout(EVENT_TIME, CALENDAR, cfg.news_blackout).passed


def test_unreadable_calendar_blocks_by_default_and_can_be_ignored(base_cfg) -> None:
    broken = NewsCalendar(error="news file not found: news.csv")
    blocked = check_news_blackout(EVENT_TIME, broken, base_cfg.news_blackout)
    assert not blocked.passed and "blocking entries" in blocked.reason
    allow = override(base_cfg, news_blackout__missing_file_action="allow")
    assert check_news_blackout(EVENT_TIME, broken, allow.news_blackout).passed
