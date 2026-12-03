"""compare-examples, replay-at decision line, HistoryCache equivalence and the new CLI commands."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gbpjpy_bot.cli import main
from gbpjpy_bot.data.history import HistoryCache
from gbpjpy_bot.examples import compare_examples, format_comparison, load_examples
from gbpjpy_bot.sample_data import build_long_scenario, build_pending_long_scenario, write_sample_csv
from gbpjpy_bot.strategy.checklist import evaluate_checklist
from gbpjpy_bot.strategy.context import build_context
from gbpjpy_bot.strategy.m1_trigger import engulfing_flags, is_engulfing
from conftest import PROJECT_ROOT, override, random_walk_candles

HEADER = "id,date,entry_time_israel,direction,entry,sl,tp,result,note\n"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    shutil.copy(PROJECT_ROOT / "config.yaml", tmp_path / "config.yaml")
    (tmp_path / "data" / "sample").mkdir(parents=True)
    (tmp_path / "willem_examples").mkdir()
    shutil.copy(PROJECT_ROOT / "data" / "news.csv", tmp_path / "data" / "news.csv")
    write_sample_csv(tmp_path / "data" / "sample" / "GBPJPY_M1.csv", outcome="win")
    (tmp_path / "willem_examples" / "examples.csv").write_text(HEADER, encoding="utf-8")
    return tmp_path


def _run(project: Path, *args: str) -> int:
    return main(["--config", str(project / "config.yaml"), *args])


def _write_examples(project: Path, body: str) -> None:
    (project / "willem_examples" / "examples.csv").write_text(HEADER + body, encoding="utf-8")


# --------------------------------------------------------------------------- the shipped template
def test_template_has_exactly_the_requested_columns() -> None:
    first_line = (PROJECT_ROOT / "willem_examples" / "examples.csv").read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "id,date,entry_time_israel,direction,entry,sl,tp,result,note"
    assert (PROJECT_ROOT / "willem_examples" / "README.md").exists()


# --------------------------------------------------------------------------- loading
def test_load_examples_parses_israel_time_to_utc(base_cfg, project) -> None:
    _write_examples(project, 'a,2024-01-16,11:20,long,189.765,189.668,189.950,win,"zone, pin bar"\nb,2024-07-16,11:20,short,190.1,,,be,\n')
    examples = load_examples(project / "willem_examples" / "examples.csv", base_cfg)
    assert [e.id for e in examples] == ["a", "b"]
    assert examples[0].entry_time == pd.Timestamp("2024-01-16 09:20", tz="UTC")  # Israel is UTC+2 in January
    assert examples[1].entry_time == pd.Timestamp("2024-07-16 08:20", tz="UTC")  # UTC+3 in July
    assert examples[0].note == "zone, pin bar" and examples[1].sl is None and examples[1].result == "be"


@pytest.mark.parametrize(
    "row,message",
    [
        ("a,2024-01-16,11:20,up,189.7,,,win,", "direction"),
        ("a,2024-01-16,11:20,long,abc,,,win,", "entry"),
        ("a,2024-01-16,11:20,long,189.7,,,maybe,", "result"),
        ("a,not-a-date,11:20,long,189.7,,,win,", "date/time"),
        ("a,2024-01-16,11:20,long,189.7,x,,win,", "'sl'"),
    ],
)
def test_load_examples_reports_bad_rows(base_cfg, project, row, message) -> None:
    _write_examples(project, row + "\n")
    with pytest.raises(ValueError, match=message):
        load_examples(project / "willem_examples" / "examples.csv", base_cfg)


def test_load_examples_missing_file_and_columns(base_cfg, tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_examples(tmp_path / "nope.csv", base_cfg)
    bad = tmp_path / "bad.csv"
    bad.write_text("id,date\n1,2024-01-16\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        load_examples(bad, base_cfg)


# --------------------------------------------------------------------------- comparing
def _example_file(base_cfg, tmp_path, body: str):
    path = tmp_path / "ex.csv"
    path.write_text(HEADER + body, encoding="utf-8")
    return load_examples(path, base_cfg)


def test_matching_example_is_entered_with_zero_entry_difference(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="win")
    examples = _example_file(base_cfg, tmp_path, "1,2024-01-16,11:20,long,189.765,189.668,189.950,win,\n")
    [comp] = compare_examples(base_cfg, frame, examples)
    assert comp.would_enter and comp.failed_numbers == () and comp.entry_diff_pips == pytest.approx(0.0, abs=1e-6)
    assert comp.data_warning == ""


def test_example_entered_a_few_candles_before_the_stated_minute_still_matches(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="win")
    examples = _example_file(base_cfg, tmp_path, "1,2024-01-16,11:23,long,189.770,,,win,\n")  # 3 minutes after
    [comp] = compare_examples(base_cfg, frame, examples)
    assert comp.would_enter and comp.entry_diff_pips == pytest.approx(-0.5, abs=1e-6)


def test_wrong_direction_reports_failed_checks_and_estimated_entry(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="win")
    examples = _example_file(base_cfg, tmp_path, "1,2024-01-16,11:20,short,189.700,,,loss,\n")
    [comp] = compare_examples(base_cfg, frame, examples)
    assert not comp.would_enter and 2 in comp.failed_numbers and comp.report is not None
    assert comp.entry_is_estimate  # no bearish trigger: the bot's "entry" is only the last close


def test_example_without_data_is_reported(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="win")
    examples = _example_file(base_cfg, tmp_path, "1,2024-03-16,11:20,long,189.765,,,win,\n")
    [comp] = compare_examples(base_cfg, frame, examples)
    assert comp.status == "no data" and not comp.would_enter


def test_price_sanity_warning(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="win")
    examples = _example_file(base_cfg, tmp_path, "1,2024-01-16,11:20,long,195.000,,,win,\n")
    [comp] = compare_examples(base_cfg, frame, examples)
    assert "outside the CSV candle" in comp.data_warning


def test_format_has_table_and_summary_line(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="win")
    body = (
        "1,2024-01-16,11:20,long,189.765,,,win,\n"
        "2,2024-01-16,11:20,short,189.700,,,loss,\n"
        "3,2024-03-16,11:20,long,189.765,,,win,\n"
    )
    text = format_comparison(base_cfg, compare_examples(base_cfg, frame, _example_file(base_cfg, tmp_path, body)))
    lines = text.splitlines()
    assert lines[0].split()[0] == "id" and "bot enters" in lines[0] and "failed checks" in lines[0] and "entry diff pips" in lines[0]
    assert "SUMMARY: the bot matched 1 of 3 examples" in lines[-1] and "1 without M1 data" in lines[-1]
    assert "[2] not entered - #2" in text


# --------------------------------------------------------------------------- CLI
def test_compare_examples_command(project, capsys) -> None:
    assert _run(project, "compare-examples") == 0
    assert "No examples yet" in capsys.readouterr().out
    _write_examples(project, "1,2024-01-16,11:20,long,189.765,189.668,189.950,win,\n")
    assert _run(project, "compare-examples") == 0
    out = capsys.readouterr().out
    assert "yes" in out and "SUMMARY: the bot matched 1 of 1 examples" in out
    assert _run(project, "compare-examples", "--details") == 0
    assert "full checklist" in capsys.readouterr().out


def test_compare_examples_bad_file_exits_2(project, capsys) -> None:
    _write_examples(project, "1,2024-01-16,11:20,sideways,189.765,,,win,\n")
    assert _run(project, "compare-examples") == 2
    assert "direction" in capsys.readouterr().err


def test_replay_at_prints_decision_when_entering_and_when_not(project, capsys) -> None:
    assert _run(project, "replay-at", "2024-01-16 09:19", "--tz", "UTC") == 0
    out = capsys.readouterr().out
    assert "BOT DECISION: WOULD ENTER long at 189.765" in out
    assert _run(project, "replay-at", "2024-01-16 09:19", "--tz", "UTC", "--direction", "short") == 0
    out = capsys.readouterr().out
    assert "BOT DECISION: WOULD NOT ENTER - failed" in out and "#2 M15 agrees with H1" in out


def test_replay_notes_when_the_entry_level_was_already_broken(base_cfg) -> None:
    ctx = build_context(base_cfg, build_long_scenario(), pd.Timestamp("2024-01-16 09:20", tz="UTC"))
    line = evaluate_checklist(ctx, log=False).decision_line()
    assert line.startswith("WOULD ENTER") and "already broken at 09:17" in line


def test_backtest_command(project, capsys) -> None:
    assert _run(project, "backtest", "--sweep", "--no-csv") == 0
    out = capsys.readouterr().out
    assert "windows vs any_time" in out and "by hour of day" in out and "best 15 of 72" in out
    assert _run(project, "backtest", "--mode", "windows", "--start", "2024-01-16 10:00", "--end", "2024-01-16 12:00") == 0
    assert (project / "journal" / "backtest" / "trades_windows.csv").exists()


# --------------------------------------------------------------------------- cache equivalence
def test_cached_context_equals_uncached_context(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="win")
    as_of = pd.Timestamp("2024-01-16 09:20", tz="UTC")
    plain = evaluate_checklist(build_context(base_cfg, frame, as_of), log=False)
    cached = evaluate_checklist(build_context(base_cfg, frame, as_of, cache=HistoryCache(frame)), log=False)
    assert plain.as_dict() == cached.as_dict()


def test_cache_never_shows_unclosed_candles() -> None:
    frame = random_walk_candles(600, minutes=1)
    cache = HistoryCache(frame)
    as_of = frame.index[300] + pd.Timedelta(minutes=2)  # 12 minutes into an M15 bucket? check generally
    for timeframe, minutes in (("M5", 5), ("M15", 15), ("H1", 60)):
        bars = cache.bars(timeframe, as_of)
        assert bars.empty or bars.index[-1] + pd.Timedelta(minutes=minutes) <= as_of
    assert cache.bars("M1", as_of).index[-1] == as_of - pd.Timedelta(minutes=1)


def test_poc_memo_is_filled_per_day(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="win")
    cache = HistoryCache(frame)
    build_context(base_cfg, frame, pd.Timestamp("2024-01-16 09:20", tz="UTC"), cache=cache)
    assert len(cache.poc_zones) == 1


# --------------------------------------------------------------------------- vectorised engulfing flags
@pytest.mark.parametrize("direction", ["long", "short"])
def test_engulfing_flags_match_the_scalar_function(base_cfg, direction) -> None:
    frame = random_walk_candles(1500, seed=11, minutes=1)
    flags = engulfing_flags(frame, direction, base_cfg.m1_trigger, pip_size=0.01)
    o, h, l, c = (frame[col].to_numpy() for col in ("open", "high", "low", "close"))
    expected = np.zeros(len(frame), dtype=bool)
    for i in range(1, len(frame)):
        expected[i] = is_engulfing(o[i - 1], c[i - 1], o[i], h[i], l[i], c[i], direction, base_cfg.m1_trigger, 0.01)
    assert flags.sum() > 0 and (flags == expected).all()


# --------------------------------------------------------------------------- allowed directions
def test_check_01_respects_allowed_directions(base_cfg) -> None:
    frame = build_long_scenario()
    ctx = build_context(override(base_cfg, trading__allowed_directions=["short"]), frame, pd.Timestamp("2024-01-16 09:20", tz="UTC"))
    report = evaluate_checklist(ctx, log=False)
    assert 1 in report.failed_numbers and "allowed_directions" in report.items[0].result.reason
    assert evaluate_checklist(build_context(base_cfg, frame, pd.Timestamp("2024-01-16 09:20", tz="UTC")), log=False).all_passed
