"""Presets: what they may change, what they change, the DEMO guard under every preset, and the side-by-side study."""

from __future__ import annotations

import shutil

import pandas as pd
import pytest

from gbpjpy_bot.backtest.funnel import ALL, STAGE1_STEPS, STAGE2_STEPS, run_funnel, run_funnel_presets, write_preset_funnel_outputs
from gbpjpy_bot.backtest.presets_study import (
    group_presets,
    hold_out_verdicts,
    assert_m1_share_matches,
    quick_count,
    load_scan_cache,
    run_compare,
    scan_cache_key,
    _load_m1_share,
    _write_m1_share,
    scan_signature,
    worst_periods,
)
from gbpjpy_bot.backtest.study import run_study
from gbpjpy_bot.broker.base import NotDemoAccountError
from gbpjpy_bot.cli import main
from gbpjpy_bot.config import Config, apply_overrides, load_config
from gbpjpy_bot.models import Trade
from gbpjpy_bot.presets import (
    PRESET_ALLOWED_SECTIONS,
    apply_preset,
    preset_diff,
    preset_names,
    render_preset_diff,
    validate_presets,
)
from gbpjpy_bot.sample_data import build_pending_long_scenario

from conftest import PROJECT_ROOT, override
from test_mt5_broker import FakeMT5, make_broker

NAMES = ["strict", "medium", "loose", "demo_lab"]
LADDER = {
    "a_retouch_1": {"psy_zones.worked_off.max_prior_touches"},
    "a_retouch_2": {"psy_zones.worked_off.max_prior_touches"},
    "b_bars_24": {"m5_confirmation.max_bars_after_pullback"},
    "b_trigger_10": {"m1_trigger.valid_candles"},
    "c_fixed_r_1_0": {"take_profit.mode", "take_profit.min_rr"},
    "c_fixed_r_1_5": {"take_profit.mode", "take_profit.fixed_r"},
    "c_next_zone_far": {"take_profit.mode"},
    "d_sl30_rr1": {"stop_loss.max_distance_pips", "take_profit.min_rr"},
    "cd_fixed_r_1_0_sl30": {"take_profit.mode", "take_profit.min_rr", "stop_loss.max_distance_pips"},
    "cd_fixed_r_1_5_sl30": {"take_profit.mode", "take_profit.fixed_r", "stop_loss.max_distance_pips"},
}
ALL_NAMES = NAMES + list(LADDER)
RISK_KEYS = ("risk_per_trade_pct", "max_trades_per_day", "max_consecutive_stops", "daily_loss_limit_pct")


def _with_presets(cfg: Config, presets: dict) -> Config:
    data = cfg.model_dump(mode="python")
    data["presets"] = presets
    new = Config.model_validate(data)
    new._root = cfg.root
    return new


# ====================================================================================== definitions
def test_the_four_presets_exist_and_strict_is_the_current_settings(base_cfg) -> None:
    assert preset_names(base_cfg) == NAMES
    assert base_cfg.presets["strict"].overrides == {}
    assert apply_preset(base_cfg, "strict") is base_cfg
    assert preset_diff(base_cfg, apply_preset(base_cfg, "strict")) == []


def test_risk_is_identical_in_strict_medium_and_loose_and_demo_lab_is_as_specified(base_cfg) -> None:
    strict = base_cfg.risk
    assert (strict.risk_per_trade_pct, strict.max_trades_per_day, strict.max_consecutive_stops, strict.daily_loss_limit_pct) == (0.5, 3, 2, 1.0)
    for name in ("medium", "loose"):
        assert apply_preset(base_cfg, name).risk == strict
    lab = apply_preset(base_cfg, "demo_lab").risk
    assert lab.risk_per_trade_pct == 1.0 and lab.daily_loss_limit_pct == 5.0 and lab.max_trades_per_day == 5
    assert lab.max_consecutive_stops >= 1000  # "2 stops in a row" rule effectively off
    assert lab.max_open_positions == strict.max_open_positions == 1


def test_demo_lab_filters_equal_loose_and_only_risk_differs_from_loose(base_cfg) -> None:
    changed = {key for key, _, _ in preset_diff(apply_preset(base_cfg, "loose"), apply_preset(base_cfg, "demo_lab"))}
    # demo_run dry-run keys may appear only when they differ from base defaults.
    assert {f"risk.{k}" for k in RISK_KEYS} <= changed
    assert all(k.startswith("risk.") or k.startswith("demo_run.dry_run_") for k in changed)
    lab = apply_preset(base_cfg, "demo_lab").demo_run
    assert lab.dry_run_max_trades_per_day == 5
    assert lab.dry_run_risk_per_trade_pct == pytest.approx(1.0)
    assert lab.dry_run_daily_stop_pct == pytest.approx(5.0)
    # Live DEMO order caps stay on the non-dry-run fields.
    assert lab.max_trades_per_day == base_cfg.demo_run.max_trades_per_day
    assert lab.risk_per_trade_pct == base_cfg.demo_run.risk_per_trade_pct


def test_medium_sits_between_strict_and_loose_on_each_relaxation(base_cfg) -> None:
    strict, medium, loose = (apply_preset(base_cfg, n) for n in ("strict", "medium", "loose"))
    assert strict.psy_zones.worked_off.max_prior_touches == 0  # strict keeps the current behaviour
    assert strict.psy_zones.worked_off.max_prior_touches < medium.psy_zones.worked_off.max_prior_touches < loose.psy_zones.worked_off.max_prior_touches
    assert strict.m5_confirmation.max_bars_after_pullback < medium.m5_confirmation.max_bars_after_pullback < loose.m5_confirmation.max_bars_after_pullback
    assert strict.m1_trigger.valid_candles < medium.m1_trigger.valid_candles < loose.m1_trigger.valid_candles
    assert strict.stop_loss.max_distance_pips < medium.stop_loss.max_distance_pips < loose.stop_loss.max_distance_pips
    assert strict.take_profit.min_rr >= medium.take_profit.min_rr >= loose.take_profit.min_rr
    assert (strict.take_profit.mode, medium.take_profit.mode, loose.take_profit.mode) == ("next_zone_edge", "next_zone_edge", "next_zone_far")
    assert strict.spread == medium.spread == loose.spread  # the funnel showed spread is not a factor
    assert len(preset_diff(strict, medium)) < len(preset_diff(strict, loose))


def test_every_preset_with_a_fixed_r_target_can_pass_check_8(base_cfg) -> None:
    """With ``fixed_r`` the planned R:R is exactly ``fixed_r``: a larger ``min_rr`` would reject every setup."""
    for name in ALL_NAMES:
        tp = apply_preset(base_cfg, name).take_profit
        if tp.mode == "fixed_r":
            assert tp.min_rr <= tp.fixed_r, name


def test_ladder_presets_each_change_exactly_their_one_relaxation(base_cfg) -> None:
    assert preset_names(base_cfg, ladder=True) == ALL_NAMES
    assert preset_names(base_cfg) == NAMES  # the ladder is hidden by default
    for name, keys in LADDER.items():
        assert base_cfg.presets[name].ladder is True
        assert {k for k, _, _ in preset_diff(base_cfg, apply_preset(base_cfg, name))} == keys, name
        assert apply_preset(base_cfg, name).risk == base_cfg.risk
    assert not any(base_cfg.presets[n].ladder for n in NAMES)


def test_presets_only_touch_allowed_sections_and_never_the_broker_or_session(base_cfg) -> None:
    for name in ALL_NAMES:
        for dotted in base_cfg.presets[name].overrides:
            assert dotted.split(".")[0] in PRESET_ALLOWED_SECTIONS
        changed = {k.split(".")[0] for k, _, _ in preset_diff(base_cfg, apply_preset(base_cfg, name))}
        assert changed <= PRESET_ALLOWED_SECTIONS
        resulting = apply_preset(base_cfg, name)
        assert resulting.broker == base_cfg.broker and resulting.session == base_cfg.session
        assert resulting.checklist.required_passes == 10


def test_the_diff_is_computed_from_the_resulting_configs(base_cfg) -> None:
    text = render_preset_diff(base_cfg)
    assert "stop_loss.max_distance_pips" in text and "risk.max_trades_per_day" in text
    assert "(identical to strict)" in text  # strict
    assert "DEMO guard is not a setting" in text
    assert render_preset_diff(base_cfg, ["medium"]).count("\n\nmedium:") == 1
    assert "psy_zones.worked_off.max_prior_touches" in text and "take_profit.mode" in text
    assert "a_retouch_1" not in text.split("(single-relaxation experiments not shown:")[0]  # hidden by default
    assert "single-relaxation experiments not shown" in text and "presets --all" in text
    everything = render_preset_diff(base_cfg, ladder=True)
    assert all(f"\n\n{name}:" in everything for name in ALL_NAMES[1:])
    assert "not shown" not in everything


# ======================================================================================= validation
def test_bad_presets_are_rejected_with_every_problem(base_cfg) -> None:
    data = {name: {"description": "x", "overrides": dict(p.overrides)} for name, p in base_cfg.presets.items()}
    data["strict"]["overrides"] = {"spread.max_pips": 9.0}
    data["medium"]["overrides"] = {"broker.type": "csv"}
    data["typo"] = {"description": "x", "overrides": {"stop_loss.nope": 1}}
    data["loose"]["overrides"] = {"stop_loss.max_distance_pips": -5.0}
    with pytest.raises(ValueError) as caught:
        validate_presets(_with_presets(base_cfg, data))
    message = str(caught.value)
    assert "strict must have no overrides" in message
    assert "'broker.type' is not allowed" in message
    assert "presets.typo: invalid override (KeyError" in message
    assert "loose: invalid override" in message


def test_a_missing_strict_preset_is_rejected(base_cfg) -> None:
    data = {"medium": {"description": "x", "overrides": {}}}
    with pytest.raises(ValueError, match="presets.strict is missing"):
        validate_presets(_with_presets(base_cfg, data))


def test_unknown_preset_name_is_an_error_on_the_command_line(capsys) -> None:
    assert main(["--config", str(PROJECT_ROOT / "config.yaml"), "--preset", "wild", "check-config", "--offline"]) == 2
    assert "unknown preset 'wild'" in capsys.readouterr().err


# ===================================================================================== DEMO guard
@pytest.mark.parametrize("name", ALL_NAMES)
@pytest.mark.parametrize("mode", [1, 2])
def test_no_preset_can_place_an_order_on_a_non_demo_account(base_cfg, name, mode) -> None:
    cfg = apply_preset(base_cfg, name)
    broker, fake = make_broker(cfg, FakeMT5(trade_mode=mode))
    with pytest.raises(NotDemoAccountError):
        broker.connect()
    assert "order_send" not in fake.calls
    # and a demo account that turns into a real one later is blocked before every order
    broker, fake = make_broker(cfg)
    broker.connect()
    fake.trade_mode = mode
    with pytest.raises(NotDemoAccountError):
        broker.open_position("GBPJPY", "long", 0.01, 189.0, 191.0, 770031, "x")
    assert fake.order_requests == []


def test_the_demo_guard_is_not_configuration() -> None:
    import inspect

    from gbpjpy_bot.broker import mt5_broker

    assert mt5_broker.DEMO_TRADE_MODE == 0
    source = inspect.getsource(mt5_broker.MT5Broker._require_demo)
    assert "cfg" not in source and "config" not in source  # the guard never reads a setting
    # No config key that can switch the hard DEMO guard off. ``demo_run`` is the live runner
    # section (magic / logs / kill-switch); it does not bypass _require_demo.
    guard_like = [k for k in Config.model_fields if "demo" in k.lower() and k != "demo_run"]
    assert guard_like == []


# ================================================================================= scan sharing
def test_scan_signature_ignores_swappable_filters_and_risk_but_not_confirmation_rules(base_cfg) -> None:
    same = override(base_cfg, stop_loss__max_distance_pips=30.0, take_profit__min_rr=0.8, spread__max_pips=6.0, risk__max_trades_per_day=5)
    assert scan_signature(same) == scan_signature(base_cfg)
    assert scan_signature(override(base_cfg, m5_confirmation__min_pullback_pips=3)) != scan_signature(base_cfg)
    assert scan_signature(override(base_cfg, no_chase_rule__min_pullback_pct_of_impulse=15)) != scan_signature(base_cfg)
    # the new relaxations change which candidates exist (or their plan), so they must not share a scan
    for change in (
        {"psy_zones__worked_off__max_prior_touches": 1},
        {"m5_confirmation__max_bars_after_pullback": 18},
        {"m1_trigger__valid_candles": 8},
        {"take_profit__mode": "next_zone_far"},
        {"take_profit__fixed_r": 1.5},
    ):
        assert scan_signature(override(base_cfg, **change)) != scan_signature(base_cfg), change
    configs = {n: apply_preset(base_cfg, n) for n in NAMES}
    assert group_presets(configs) == [["strict"], ["medium"], ["loose", "demo_lab"]]
    assert group_presets({n: apply_preset(base_cfg, n) for n in ("strict", "d_sl30_rr1", "a_retouch_1")}) == [["strict", "d_sl30_rr1"], ["a_retouch_1"]]


def test_a_shared_scan_gives_the_same_study_as_an_independent_one(base_cfg) -> None:
    """strict and 'sl_only' differ only in swappable filters: one scan (with the loosest spread) must serve both exactly."""
    presets = {
        "strict": {"description": "s", "overrides": {}},
        "sl_only": {"description": "t", "overrides": {"stop_loss.max_distance_pips": 5.0, "spread.max_pips": 2.0}},
        "wide": {"description": "w", "overrides": {"spread.max_pips": 6.0, "take_profit.min_rr": 0.5}},
    }
    cfg = _with_presets(base_cfg, presets)
    frame = build_pending_long_scenario(outcome="win")
    result = run_compare(cfg, frame)
    assert group_presets({n: apply_preset(cfg, n) for n in presets}) == [["strict", "sl_only", "wide"]]
    for name in presets:
        alone = run_study(apply_preset(cfg, name), frame)
        for key, trades in alone.trades.items():
            shared = result.runs[name].study.trades[key]
            assert [(t.signal_time, round(t.r_multiple, 9)) for t in shared] == [(t.signal_time, round(t.r_multiple, 9)) for t in trades], (name, key)
    assert len(result.runs["sl_only"].trades("full")) == 0  # a 5-pip SL limit rejects the 9.7-pip stop
    assert len(result.runs["strict"].trades("full")) == 1


def test_compare_prints_one_table_with_every_requested_row(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="win")
    result = run_compare(base_cfg, frame)
    text = result.text
    for label in (
        "Trades 10:00-13:00 (window alone)",
        "Trades 16:00-19:00 (window alone)",
        "Trades per week (full span)",
        "Win rate %",
        "Average R, net of spread",
        "Total R, net",
        "Max drawdown R",
        "Longest losing streak",
        "FIRST 70%: trades",
        "LAST 30%: average R / total R",
        "Worst day: R",
        "Worst day: % of starting balance",
        "Worst week: R",
        "Worst week: % of starting balance",
        "ASSUMPTIONS",
        "setting",  # the preset diff is printed first
    ):
        assert label in text, label
    assert list(result.table.columns) == NAMES
    first_line = next(line for line in text.splitlines() if line.startswith("PRESET COMPARISON"))
    assert "the same split for every preset" in first_line
    boundaries = {run.study.boundary for run in result.runs.values()}
    assert len(boundaries) == 1  # one split for all presets


# ===================================================================================== statistics
def _trade(number: int, r: float, usd: float, exit_utc: str) -> Trade:
    exit_time = pd.Timestamp(exit_utc, tz="UTC")
    start = exit_time - pd.Timedelta(minutes=30)
    return Trade(number, "long", start, start, exit_time, 190.0, 189.9, 190.2, 190.0, "win" if r > 0 else "loss", False, 0.01, 10.0, 20.0, 2.0, 0.0, usd, 1.0, r, "10:00-13:00", 11, False, "")


def test_worst_day_and_week_in_r_and_percent_of_the_starting_balance(base_cfg) -> None:
    trades = [
        _trade(1, -1.0, -10.0, "2024-01-15 09:00"),  # Mon
        _trade(2, -1.0, -10.0, "2024-01-15 10:00"),  # Mon  -> day -2R, -20 USD
        _trade(3, 1.0, 10.0, "2024-01-16 09:00"),  # Tue
        _trade(4, -1.0, -10.0, "2024-01-22 09:00"),  # next week: -1R
    ]
    worst = worst_periods(trades, base_cfg)
    assert worst["day"][0] == "2024-01-15" and worst["day"][1] == pytest.approx(-2.0)
    assert worst["day"][2] == pytest.approx(-2.0)  # -20 USD of 1000 USD
    assert worst["week"][0] == "2024-W03" and worst["week"][1] == pytest.approx(-1.0)  # Mon -2R + Tue +1R
    assert worst["week"][2] == pytest.approx(-1.0)
    assert worst_periods([], base_cfg)["day"][0] == "-"


class _FakeRun:
    def __init__(self, first: list[float], last: list[float]) -> None:
        self._trades = {"first": [_trade(i, r, r * 10, "2024-01-15 09:00") for i, r in enumerate(first)], "last": [_trade(i, r, r * 10, "2024-03-15 09:00") for i, r in enumerate(last)]}

    def trades(self, period: str) -> list[Trade]:
        return self._trades[period]


def test_a_preset_better_in_the_first_part_but_worse_in_the_hold_out_is_called_out_plainly() -> None:
    runs = {
        "strict": _FakeRun([1.0, -1.0, 1.0] * 20, [0.5, -1.0] * 20),  # +0.33 first, -0.25 last
        "medium": _FakeRun([2.0, -1.0, 1.0] * 20, [-1.0, -1.0, 0.5] * 20),  # +0.67 first, -0.5 last
        "loose": _FakeRun([-1.0, 0.5] * 30, [1.0, -0.5] * 30),  # worse first, better last
    }
    lines = hold_out_verdicts(runs, ["strict", "medium", "loose"], 1.96, 30)  # type: ignore[arg-type]
    text = "\n".join(lines)
    assert "medium vs strict: BETTER on the first 70%, WORSE on the last 30% -> better in the first 70% but WORSE in the last 30%" in text
    assert "loose vs strict: WORSE on the first 70%, BETTER on the last 30%" in text
    assert "caveat" not in text  # all parts have at least 30 trades


def test_small_samples_are_flagged_in_the_comparison() -> None:
    runs = {"strict": _FakeRun([1.0] * 3, [1.0] * 2), "medium": _FakeRun([2.0] * 3, [-1.0] * 2)}
    text = "\n".join(hold_out_verdicts(runs, ["strict", "medium"], 1.96, 30))  # type: ignore[arg-type]
    assert "fewer than 30 trades" in text and "within noise" in text


# ============================================================================== funnel / CLI plumbing
def test_funnel_period_first_leaves_the_hold_out_untouched(base_cfg) -> None:
    frame = build_pending_long_scenario(outcome="win")  # its only setup is in the last 30% of the span
    first = run_funnel(base_cfg, frame, period="first")
    last = run_funnel(base_cfg, frame, period="last")
    assert len(first.candidates.candidates) == 0 and len(last.candidates.candidates) == 1
    assert "PERIOD: first part of the split" in first.text and "PERIOD: last part" in last.text
    assert first.stage1.instants[next(iter(first.stage1.instants), "ALL")] >= 0
    with pytest.raises(ValueError):
        run_funnel(base_cfg, frame, period="middle")


def test_presets_command_and_preset_flag(tmp_path, capsys) -> None:
    shutil.copy(PROJECT_ROOT / "config.yaml", tmp_path / "config.yaml")
    cfg_arg = ["--config", str(tmp_path / "config.yaml")]
    assert main([*cfg_arg, "presets"]) == 0
    out = capsys.readouterr().out
    assert "demo_lab" in out and "risk.risk_per_trade_pct" in out
    assert main([*cfg_arg, "--preset", "demo_lab", "check-config", "--offline"]) == 0
    captured = capsys.readouterr()
    assert "PRESET 'demo_lab' active" in captured.err and "DEMO guard is unaffected" in captured.err


def test_compare_presets_command_end_to_end(tmp_path, capsys) -> None:
    from mt5_helpers import write_mt5_export

    shutil.copy(PROJECT_ROOT / "config.yaml", tmp_path / "config.yaml")
    (tmp_path / "data").mkdir()
    shutil.copy(PROJECT_ROOT / "data" / "news.csv", tmp_path / "data" / "news.csv")
    write_mt5_export(build_pending_long_scenario(outcome="win"), tmp_path / "data" / "GBPJPY_M1.csv")
    code = main(["--config", str(tmp_path / "config.yaml"), "compare-presets", "--accept-data-warnings", "--only", "strict", "demo_lab"])
    out = capsys.readouterr().out
    assert code == 0
    assert "SIDE BY SIDE" in out and "demo_lab" in out and "Worst week: R" in out
    folder = tmp_path / "journal" / "study" / "presets"
    assert {p.name for p in folder.iterdir()} >= {"presets_report.txt", "presets_table.csv", "presets_worst_periods.csv", "trades_strict.csv", "trades_demo_lab.csv"}


# ===================================================================================== quick-count
def _first_part_frame() -> pd.DataFrame:
    """The pending-long scenario followed by four flat days, so that the setup sits in the FIRST 70% of the span."""
    from conftest import flat_minutes

    scenario = build_pending_long_scenario(outcome="win")
    tail = flat_minutes(str(scenario.index[-1] + pd.Timedelta(minutes=1)), 4 * 24 * 60, float(scenario["close"].iloc[-1]))
    return pd.concat([scenario, tail])


def test_quick_count_matches_the_study_on_the_first_part_and_never_looks_at_the_last(base_cfg) -> None:
    frame = _first_part_frame()
    result = quick_count(base_cfg, frame, None, ["strict", "medium", "d_sl30_rr1"])
    for name in ("strict", "medium", "d_sl30_rr1"):
        study = run_study(apply_preset(base_cfg, name), frame)
        first_trades = study.trades["both_first_net"]
        assert result.counts[name].trades == len(first_trades), name
        assert result.counts[name].trades_per_week == pytest.approx(len(first_trades) / result.weeks)
    assert result.counts["strict"].trades == 1 and result.counts["strict"].candidate_setups == 1
    assert result.counts["strict"].scan_group == result.counts["d_sl30_rr1"].scan_group != result.counts["medium"].scan_group
    text = result.text
    assert "FIRST 70% only" in text and "hold-out is not scanned" in text
    assert "Trades per week" in text and "50% to break even" in text
    assert "LAST 30%" not in text and "Win rate" not in text


def test_quick_count_scans_only_the_first_part(base_cfg) -> None:
    last_only = build_pending_long_scenario(outcome="win")  # its setup is in the last 30% of its span
    result = quick_count(base_cfg, last_only, None, ["strict"])
    assert result.counts["strict"].candidate_instants == 0 and result.counts["strict"].trades == 0


def test_quick_count_flags_small_samples(base_cfg) -> None:
    text = quick_count(base_cfg, _first_part_frame(), None, ["strict"]).text
    assert "1*" in text and "fewer than 30 trades" in text


def _project_with_export(tmp_path, frame):
    from mt5_helpers import write_mt5_export

    shutil.copy(PROJECT_ROOT / "config.yaml", tmp_path / "config.yaml")
    (tmp_path / "data").mkdir()
    shutil.copy(PROJECT_ROOT / "data" / "news.csv", tmp_path / "data" / "news.csv")
    write_mt5_export(frame, tmp_path / "data" / "GBPJPY_M1.csv")
    return ["--config", str(tmp_path / "config.yaml")]


def test_quick_count_command(tmp_path, capsys) -> None:
    cfg_arg = _project_with_export(tmp_path, _first_part_frame())
    assert main([*cfg_arg, "quick-count", "--accept-data-warnings", "--preset", "strict"]) == 0
    one = capsys.readouterr().out
    assert "QUICK COUNT" in one and "strict" in one and "LAST 30%" not in one
    assert main([*cfg_arg, "quick-count", "--accept-data-warnings", "--presets", "main", "--period", "first"]) == 0
    many = capsys.readouterr().out
    assert all(name in many for name in NAMES)
    assert main([*cfg_arg, "--preset", "medium", "quick-count", "--accept-data-warnings"]) == 0  # default = the global preset
    assert "medium" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([*cfg_arg, "quick-count", "--period", "last"])  # the last 30% cannot be requested here
    assert main([*cfg_arg, "quick-count", "--accept-data-warnings", "--presets", "nope"]) == 2
    assert not (tmp_path / "journal" / "study").exists()  # no study/hold-out output
    assert (tmp_path / "results").is_dir()  # batch CSV lands under results/
    assert main([*cfg_arg, "quick-count", "--accept-data-warnings", "--presets", "strict", "medium", "--batch-size", "1", "--jobs", "1"]) == 0
    out = capsys.readouterr()
    assert "batch 1/" in out.err and "ETA" in out.err




def test_memmap_share_matches_parent_and_same_candidates(base_cfg, tmp_path) -> None:
    """The shared M1 view must be identical to the parent frame; collect_candidates must agree."""
    from gbpjpy_bot.backtest.engine import collect_candidates
    from gbpjpy_bot.backtest.study import split_boundary

    frame = _first_part_frame()
    share = tmp_path / "m1"
    _write_m1_share(frame, share)
    loaded = _load_m1_share(share)
    assert_m1_share_matches(frame, loaded)
    end = split_boundary(frame, base_cfg) - pd.Timedelta(nanoseconds=1)
    parent = collect_candidates(base_cfg, frame, end=end)
    shared = collect_candidates(base_cfg, loaded, end=end)
    assert [(c.as_of, c.engulf_index, c.age) for c in parent.candidates] == [
        (c.as_of, c.engulf_index, c.age) for c in shared.candidates
    ]
    assert parent.engulfing_instants == shared.engulfing_instants
    assert parent.evaluated == shared.evaluated


def test_strict_quick_count_on_real_first_part_if_present(base_cfg, tmp_path) -> None:
    """On the real MT5 export, strict must still find the known first-70% counts (209 candidates, 2 trades)."""
    real = PROJECT_ROOT / "data" / "GBPJPY_M1.csv"
    if not real.is_file():
        pytest.skip("real M1 export not present")
    from gbpjpy_bot.data.mt5_export import load_mt5_export
    from gbpjpy_bot.strategy.news import load_news

    frame, report = load_mt5_export(real, base_cfg)
    assert not report.hard_problems, report.hard_problems
    news = load_news(base_cfg.resolve_path(base_cfg.news_blackout.file), base_cfg.news_blackout)
    for jobs in (1, 2):
        result = quick_count(
            base_cfg,
            frame,
            news,
            ["strict"],
            jobs=jobs,
            batch_size=1,
            use_cache=False,
            cache_dir=tmp_path / f"cache_j{jobs}",
            results_dir=None,
        )
        assert result.counts["strict"].candidate_instants == 209, (jobs, result.counts["strict"])
        assert result.counts["strict"].trades == 2, (jobs, result.counts["strict"])


def test_quick_count_with_and_without_cache_are_identical(base_cfg, tmp_path) -> None:
    """Same first-70% numbers whether the scan is computed fresh or loaded from the on-disk cache."""
    frame = _first_part_frame()
    cache = tmp_path / "cache"
    names = ["strict", "d_sl30_rr1", "medium"]  # d_sl30_rr1 shares the strict scan (checks 7-9 only)
    fresh = quick_count(base_cfg, frame, None, names, use_cache=False, cache_dir=cache, results_dir=None, jobs=1, batch_size=2)
    # populate the cache on a second run
    filled = quick_count(base_cfg, frame, None, names, use_cache=True, cache_dir=cache, results_dir=tmp_path / "results", jobs=1, batch_size=2)
    assert list(cache.glob("*.pkl")), "scan cache should have written at least one .pkl"
    lines: list[str] = []
    cached = quick_count(
        base_cfg, frame, None, names, use_cache=True, cache_dir=cache, results_dir=None, jobs=1, batch_size=3, progress=lines.append
    )
    assert any("from cache" in line for line in lines)
    for name in names:
        assert (fresh.counts[name].candidate_instants, fresh.counts[name].candidate_setups, fresh.counts[name].trades) == (
            cached.counts[name].candidate_instants,
            cached.counts[name].candidate_setups,
            cached.counts[name].trades,
        )
        assert filled.counts[name].trades == fresh.counts[name].trades
    # presets that only change SL / R:R share one cache entry
    assert fresh.counts["strict"].scan_group == fresh.counts["d_sl30_rr1"].scan_group
    assert len({p.stem for p in cache.glob("*.pkl")}) == 2  # strict group + medium group
    assert (tmp_path / "results" / f"quick_count_{__import__('datetime').date.today():%Y%m%d}.csv").is_file()


# ================================================================================ funnel per preset
def test_funnel_counts_distinct_setups_per_step(base_cfg) -> None:
    frame = _first_part_frame()
    result = run_funnel(base_cfg, frame, period="first")
    stage1 = result.stage1
    steps = list(stage1.steps[ALL].values())
    assert steps[0].setups_in == len(stage1.setups[ALL]) >= 1
    assert all(t.setups_in <= t.entered for t in steps)
    assert all(a.setups_in >= b.setups_in for a, b in zip(steps, steps[1:]))  # a setup cannot enter a later step without the earlier one
    table = result.tables[ALL]
    assert table.steps[0].setups_in == table.setups
    assert all(a.setups_in >= b.setups_in for a, b in zip(table.steps, table.steps[1:]))
    assert "Setups in" in result.text and "Instants in" in result.text
    assert {"setups_in"} <= set(result.step_rows[0])


def test_funnel_presets_grid_shows_instants_and_setups_reaching_each_step(base_cfg, tmp_path) -> None:
    frame = _first_part_frame()
    names = ["strict", "b_trigger_10", "d_sl30_rr1"]
    result = run_funnel_presets(base_cfg, names, frame, period="first")
    text = result.text
    assert "FUNNEL PER PRESET (period: first" in text and "-> candidates" in text and "-> TRADES" in text
    assert all(name in text for name in names)
    rows = {(r["step"], r["preset"]): (r["instants"], r["setups"]) for r in result.grid_rows}
    n_steps = len(STAGE1_STEPS) + 1 + len(STAGE2_STEPS) + 1
    assert len(result.grid_rows) == n_steps * len(names)
    # a longer trigger validity gives more instants per engulfing candle, but the same distinct setups at the start
    first_step = STAGE1_STEPS[0][1].strip()
    assert rows[(first_step, "b_trigger_10")][0] == 2 * rows[(first_step, "strict")][0]
    assert rows[(first_step, "b_trigger_10")][1] == rows[(first_step, "strict")][1]
    # presets that differ only in SL / R:R share the whole of stage 1 and differ only in stage 2
    for key, label in STAGE1_STEPS:
        assert rows[(label.strip(), "d_sl30_rr1")] == rows[(label.strip(), "strict")]
    written = write_preset_funnel_outputs(tmp_path, result)
    assert {p.name for p in written} >= {"funnel_presets_grid.csv", "funnel_report_strict.txt", "funnel_steps_d_sl30_rr1.csv"}


def test_quick_count_jobs_matches_single_process(base_cfg, tmp_path) -> None:
    frame = _first_part_frame()
    names = ["strict", "medium", "loose", "d_sl30_rr1"]
    one = quick_count(base_cfg, frame, None, names, jobs=1, batch_size=2, use_cache=False, cache_dir=tmp_path / "c1", results_dir=None)
    many = quick_count(base_cfg, frame, None, names, jobs=2, batch_size=2, use_cache=False, cache_dir=tmp_path / "c2", results_dir=None)
    for name in names:
        assert (one.counts[name].candidate_instants, one.counts[name].trades) == (
            many.counts[name].candidate_instants,
            many.counts[name].trades,
        )
