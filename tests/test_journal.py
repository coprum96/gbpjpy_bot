"""Journal CSV files and their use by the backtest."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from gbpjpy_bot.backtest.engine import collect_candidates, run_variant
from gbpjpy_bot.backtest.runner import run_backtest
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.journal import SIGNAL_COLUMNS, TRADE_COLUMNS, Journal
from gbpjpy_bot.sample_data import build_long_scenario, build_pending_long_scenario
from gbpjpy_bot.strategy.checklist import evaluate_checklist
from gbpjpy_bot.strategy.context import build_context
from conftest import override

AS_OF = pd.Timestamp("2024-01-16 09:20", tz="UTC")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _journal(cfg, tmp_path: Path) -> Journal:
    return Journal.from_config(cfg, directory=tmp_path, source="test")


def test_signal_row_has_all_ten_checks_reasons_and_bonus(base_cfg, tmp_path) -> None:
    report = evaluate_checklist(build_context(base_cfg, build_pending_long_scenario(), AS_OF), log=False)
    journal = _journal(base_cfg, tmp_path)
    journal.log_signal(report, action="entered", reason="ok", lot=0.06, risk_usd=4.37)
    [row] = _rows(journal.signals_path)
    assert list(row) == SIGNAL_COLUMNS
    assert row["time_utc"] == "2024-01-16 09:20" and row["time_israel"] == "2024-01-16 11:20"
    assert all(row[f"check_{n:02d}"] == "True" and row[f"check_{n:02d}_reason"] for n in range(1, 11))
    assert row["passed_count"] == "10" and row["bonus_sweep"] == "False"
    assert (row["action"], row["lot"], row["risk_usd"], row["source"]) == ("entered", "0.06", "4.37", "test")


def test_failed_checks_are_recorded(base_cfg, tmp_path) -> None:
    ctx = build_context(base_cfg, build_long_scenario(), AS_OF, direction="short")
    journal = _journal(base_cfg, tmp_path)
    journal.log_signal(evaluate_checklist(ctx, log=False), action="checklist_failed")
    [row] = _rows(journal.signals_path)
    assert row["check_02"] == "False" and "H1 trend is long" in row["check_02_reason"]


def test_bonus_flag_can_be_switched_off(base_cfg, tmp_path) -> None:
    cfg = override(base_cfg, journal__include_bonus_sweep_flag=False)
    report = evaluate_checklist(build_context(cfg, build_pending_long_scenario(), AS_OF), log=False)
    journal = _journal(cfg, tmp_path)
    journal.log_signal(report, action="entered")
    assert _rows(journal.signals_path)[0]["bonus_sweep"] == ""


def test_header_written_once_and_rows_appended(base_cfg, tmp_path) -> None:
    report = evaluate_checklist(build_context(base_cfg, build_pending_long_scenario(), AS_OF), log=False)
    journal = _journal(base_cfg, tmp_path)
    journal.log_signal(report, action="a")
    _journal(base_cfg, tmp_path).log_signal(report, action="b")  # a new writer appends to the same file
    lines = journal.signals_path.read_text(encoding="utf-8").splitlines()
    assert sum(1 for line in lines if line.startswith("source,")) == 1 and len(lines) == 3


def test_foreign_header_is_refused(base_cfg, tmp_path) -> None:
    report = evaluate_checklist(build_context(base_cfg, build_pending_long_scenario(), AS_OF), log=False)
    journal = _journal(base_cfg, tmp_path)
    journal.signals_path.write_text("some,other,layout\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="different column layout"):
        journal.log_signal(report, action="x")
    assert journal.signals_path.read_text(encoding="utf-8").count("\n") == 2  # untouched


def test_backtest_journals_signals_and_trades(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="win")
    candidates = collect_candidates(base_cfg, frame)
    journal = _journal(base_cfg, tmp_path)
    result = run_variant(base_cfg, candidates, MarketArrays.from_frame(frame, base_cfg), journal=journal)
    [trade] = _rows(journal.trades_path)
    assert list(trade) == TRADE_COLUMNS
    assert trade["outcome"] == "win" and trade["direction"] == "long" and trade["entry_time"] == "2024-01-16 09:20"
    assert float(trade["lot"]) == result.trades[0].lot
    [signal] = _rows(journal.signals_path)
    assert signal["action"] == "entered" and signal["passed_count"] == "10"


def test_risk_refusals_are_journaled(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="win")
    cfg = override(base_cfg, risk__below_min_volume_action="skip", risk__small_account={"balance_threshold_usd": 200, "max_lot": 0.01}, backtest__initial_balance=50.0)
    journal = _journal(cfg, tmp_path)
    run_variant(cfg, collect_candidates(cfg, frame), MarketArrays.from_frame(frame, cfg), journal=journal)
    [signal] = _rows(journal.signals_path)
    assert signal["action"] == "risk_refused" and "action=skip" in signal["action_reason"]
    assert not journal.trades_path.exists()


def test_run_backtest_writes_fresh_journals(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="loss")
    run_backtest(base_cfg, frame, out_dir=tmp_path)
    signals = _rows(tmp_path / "journal_windows" / "signals.csv")
    assert {row["action"] for row in signals} == {"entered"} and all(row["check_01_reason"] for row in signals)
    run_backtest(base_cfg, frame, out_dir=tmp_path)  # a second run replaces the journal, never appends
    assert len(_rows(tmp_path / "journal_windows" / "signals.csv")) == len(signals)
    assert (tmp_path / "journal_any_time" / "trades.csv").exists()


def test_rejected_signals_are_journaled_with_all_ten_checks(base_cfg, tmp_path) -> None:
    cfg = override(base_cfg, trading__allowed_directions=["short"])  # check 1 now fails for the long setup
    run_backtest(cfg, build_pending_long_scenario(outcome="win"), out_dir=tmp_path)
    signals = _rows(tmp_path / "journal_windows" / "signals.csv")
    assert signals and {row["action"] for row in signals} == {"rejected"}
    assert signals[0]["check_01"] == "False" and "allowed_directions" in signals[0]["check_01_reason"]
    assert all(signals[0][f"check_{n:02d}_reason"] for n in range(1, 11))
    assert not (tmp_path / "journal_windows" / "trades.csv").exists()


def test_no_journal_without_an_output_directory(base_cfg) -> None:
    text = run_backtest(base_cfg, build_pending_long_scenario(outcome="win"))
    assert "Journals:" not in text
