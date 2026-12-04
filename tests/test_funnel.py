"""Funnel report: it only observes - candidates and trades are unchanged - and its numbers add up."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from gbpjpy_bot.backtest.engine import DecisionEvent, collect_candidates, run_variant
from gbpjpy_bot.backtest.funnel import (
    ALL,
    InstantFunnel,
    build_decision_table,
    classify_event,
    normalize_reason,
    pick_examples,
    run_funnel,
    write_funnel_outputs,
)
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.cli import main
from gbpjpy_bot.sample_data import build_pending_long_scenario

from conftest import override


# ================================================================================================ reasons
def test_normalize_reason_groups_numbers_and_keeps_timeframes() -> None:
    assert normalize_reason("SL 27.4 > 20 pips. SL 190.123 = swing 190.1 - 3.5 pips", 110) == "SL # > # pips"
    assert normalize_reason("SL 31.0 > 20 pips. other", 110) == "SL # > # pips"
    assert normalize_reason("M15 short contradicts the H1 long (M15 close 190.2 (x))", 110) == "M15 short contradicts the H1 long"
    assert normalize_reason("no M5 close beyond the last swing (swings known: [190.1, 190.2])", 110) == "no M5 close beyond the last swing"
    assert normalize_reason("spread 1.8 <= 4 pips; Tue 20:15 outside windows", 110) == "spread # <= # pips; <day> #:# outside windows"
    assert normalize_reason("x" * 200, 30).endswith("...") and len(normalize_reason("x" * 200, 30)) == 30


# ================================================================================ observer changes nothing
def test_observer_leaves_candidates_and_trades_unchanged(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="win")
    plain = collect_candidates(base_cfg, frame)
    funnel = InstantFunnel(base_cfg)
    watched = collect_candidates(base_cfg, frame, observer=funnel)
    assert [(c.as_of, c.engulf_index, c.age) for c in plain.candidates] == [(c.as_of, c.engulf_index, c.age) for c in watched.candidates]
    assert plain.evaluated == watched.evaluated == funnel.records
    assert funnel.survivors == funnel.kept_records == len(plain.candidates)  # the funnel reproduces the engine's selection

    arrays = MarketArrays.from_frame(frame, base_cfg)
    events: list[DecisionEvent] = []
    a = run_variant(base_cfg, plain, arrays)
    b = run_variant(base_cfg, plain, arrays, observer=events.append)
    assert [t.r_multiple for t in a.trades] == [t.r_multiple for t in b.trades]
    assert a.counters == b.counters
    assert [e.outcome for e in events] == ["trade"]


def test_stage1_counts_add_up_per_step_and_population(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="win")
    funnel = InstantFunnel(base_cfg)
    cs = collect_candidates(base_cfg, frame, observer=funnel)
    for pop in funnel.populations:
        steps = list(funnel.steps[pop].values())
        previous_left = funnel.instants[pop]
        for tally in steps:
            assert tally.entered <= previous_left  # a step never sees more than the previous one let through
            if tally.entered:
                previous_left = tally.entered - tally.rejected
        if funnel.instants[pop]:
            assert previous_left == funnel.kept[pop]
    assert funnel.instants[ALL] == sum(funnel.instants[w] for w in funnel.populations if w != ALL)
    assert funnel.kept[ALL] == len(cs.candidates)
    broken = funnel.steps[ALL]["t_broken"]
    assert broken.rejected == funnel.instants[ALL] - len(cs.candidates)  # the later ages of the engulfing candle were already traded through
    assert "entry level already broken" in next(iter(broken.reasons))
    assert funnel.window_mismatch == 0 and funnel.check9_mismatch == 0


# ============================================================================================ full report
def test_run_funnel_on_the_pending_scenario(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="win")
    result = run_funnel(base_cfg, frame)
    text = result.render()
    assert "INTERNAL MISMATCH" not in text
    for heading in ("STAGE 1", "STAGE 2", "OVERALL", "WINDOW 10:00-13:00", "WINDOW 16:00-19:00", "BUG REVIEW", "EXAMPLE REJECTED"):
        assert heading in text
    table = result.tables[ALL]
    assert (table.entered, table.trades) == (1, 1)
    assert table.steps[-1].entered - table.steps[-1].rejected == table.trades  # the funnel ends at the trades
    assert result.tables["10:00-13:00"].trades == 1 and result.tables["16:00-19:00"].entered == 0
    assert "[OK  ] SL formula" in text and "[OK  ] plan arithmetic" in text
    assert "[OK  ] window label of every decision instant recomputed independently: 0 mismatch" in text


def test_a_tight_sl_limit_rejects_at_check_7_with_the_exact_reason_and_an_example(base_cfg, tmp_path) -> None:
    frame = build_pending_long_scenario(outcome="win")
    cfg = override(base_cfg, stop_loss__max_distance_pips=5.0)
    result = run_funnel(cfg, frame)
    table = result.tables[ALL]
    steps = {t.key: t for t in table.steps}
    assert steps["c7"].rejected == 1 and steps["c7"].fails_any == 1 and steps["c7"].sole == 1
    assert steps["c8"].rejected == 0 and table.trades == 0
    assert next(iter(steps["c7"].reasons)) == "SL # > # pips"
    assert "REASON (exact)   : SL 9.7 > 5 pips." in result.text  # exact numbers, for the chart comparison
    assert "2024-01-16 11:20 Israel = 09:20 UTC" in result.text
    row = result.candidate_rows[0]
    assert row["step"] == "c7" and row["decision_israel"] == "2024-01-16 11:20" and row["sl_pips"] == pytest.approx(9.7, abs=0.05)

    paths = write_funnel_outputs(tmp_path, result)
    assert sorted(p.name for p in paths) == ["funnel_candidates.csv", "funnel_report.txt", "funnel_steps.csv"]
    steps_csv = pd.read_csv(tmp_path / "funnel_steps.csv")
    assert set(steps_csv["stage"]) == {1, 2} and {"entered", "rejected", "left", "top_reasons"} <= set(steps_csv.columns)


# ===================================================================================== classification
def _event(base_cfg, **kwargs) -> DecisionEvent:
    frame = build_pending_long_scenario(outcome="win")
    cand = collect_candidates(base_cfg, frame).candidates[0]
    index = kwargs.pop("engulf_index", cand.engulf_index)
    return DecisionEvent(dataclasses.replace(cand, engulf_index=index), **kwargs)


def test_risk_refusals_are_split_into_sizing_and_daily_limits(base_cfg) -> None:
    sizing = _event(base_cfg, outcome="risk_refused", detail="minimum lot 0.01 would risk 1.30% (> 1%) - skipped")
    daily = [
        _event(base_cfg, outcome="risk_refused", detail=detail)
        for detail in ("trading day ended: 2 stopped trades in a row", "3 trades today (max 3)", "daily loss -10.00 USD reached the -1% limit")
    ]
    assert classify_event(sizing, base_cfg)[0] == "risk_size"
    assert [classify_event(e, base_cfg)[0] for e in daily] == ["risk_daily"] * 3
    busy = _event(base_cfg, outcome="busy", busy_would_pass=True, busy_until=pd.Timestamp("2024-01-16 10:00", tz="UTC"))
    key, reason = classify_event(busy, base_cfg)
    assert key == "busy" and "2024-01-16 10:00 UTC" in reason
    table = build_decision_table([sizing, busy, *daily], base_cfg, ALL, "test")
    steps = {t.key: t for t in table.steps}
    assert (steps["busy"].rejected, steps["risk_size"].rejected, steps["risk_daily"].rejected) == (1, 1, 3)
    assert table.entered == 5 and table.busy_would_pass == 1
    assert steps["risk_size"].entered == 4 and steps["risk_daily"].entered == 3  # sequential: each step sees what the earlier ones left


def test_examples_prefer_different_reasons_and_never_repeat_a_candle(base_cfg) -> None:
    events = [_event(base_cfg, outcome="risk_refused", detail="3 trades today (max 3)", engulf_index=100 + i) for i in range(6)]
    events.append(_event(base_cfg, outcome="risk_refused", detail="minimum lot 0.01 would risk 1.30% (> 1%) - skipped", engulf_index=500))
    events.append(_event(base_cfg, outcome="unfilled", engulf_index=600))
    picks = pick_examples(events, base_cfg, 3)
    assert len(picks) == 3
    assert {p[1] for p in picks} == {"risk_daily", "risk_size", "unfilled"}  # one per reason before any reason repeats
    many = pick_examples(events, base_cfg, 5)
    assert len({p[0].candidate.engulf_index for p in many}) == len(many) == 5


# ===================================================================================================== CLI
def test_funnel_command_without_the_export_explains_it(tmp_path, capsys) -> None:
    import shutil

    from conftest import PROJECT_ROOT

    shutil.copy(PROJECT_ROOT / "config.yaml", tmp_path / "config.yaml")
    (tmp_path / "data").mkdir()
    shutil.copy(PROJECT_ROOT / "data" / "news.csv", tmp_path / "data" / "news.csv")
    assert main(["--config", str(tmp_path / "config.yaml"), "funnel"]) == 2
    assert "MT5 export not found" in capsys.readouterr().err


def test_funnel_command_end_to_end_on_an_mt5_export(tmp_path, capsys) -> None:
    import shutil

    from conftest import PROJECT_ROOT
    from mt5_helpers import write_mt5_export

    shutil.copy(PROJECT_ROOT / "config.yaml", tmp_path / "config.yaml")
    (tmp_path / "data").mkdir()
    shutil.copy(PROJECT_ROOT / "data" / "news.csv", tmp_path / "data" / "news.csv")
    write_mt5_export(build_pending_long_scenario(outcome="win"), tmp_path / "data" / "GBPJPY_M1.csv")
    code = main(["--config", str(tmp_path / "config.yaml"), "funnel", "--accept-data-warnings"])
    out = capsys.readouterr().out
    assert code == 0
    assert "STAGE 1" in out and "BUG REVIEW" in out and "Wrote 3 file(s)" in out
    assert (tmp_path / "journal" / "study" / "funnel_report.txt").is_file()
