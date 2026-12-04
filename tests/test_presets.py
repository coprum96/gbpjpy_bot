"""Presets: what they may change, what they change, the DEMO guard under every preset, and the side-by-side study."""

from __future__ import annotations

import shutil

import pandas as pd
import pytest

from gbpjpy_bot.backtest.funnel import run_funnel
from gbpjpy_bot.backtest.presets_study import (
    group_presets,
    hold_out_verdicts,
    run_compare,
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
    assert changed == {f"risk.{k}" for k in RISK_KEYS}


def test_medium_sits_between_strict_and_loose_on_the_shared_filters(base_cfg) -> None:
    strict, medium, loose = (apply_preset(base_cfg, n) for n in ("strict", "medium", "loose"))
    assert strict.stop_loss.max_distance_pips < medium.stop_loss.max_distance_pips < loose.stop_loss.max_distance_pips
    assert strict.take_profit.min_rr > medium.take_profit.min_rr > loose.take_profit.min_rr
    assert strict.spread.max_pips < medium.spread.max_pips < loose.spread.max_pips
    assert len(preset_diff(strict, medium)) < len(preset_diff(strict, loose))


def test_presets_only_touch_allowed_sections_and_never_the_broker_or_session(base_cfg) -> None:
    for name in NAMES:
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
@pytest.mark.parametrize("name", NAMES)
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
    assert not any("demo" in key.lower() for key in Config.model_fields)  # no config key for it


# ================================================================================= scan sharing
def test_scan_signature_ignores_swappable_filters_and_risk_but_not_confirmation_rules(base_cfg) -> None:
    same = override(base_cfg, stop_loss__max_distance_pips=30.0, take_profit__min_rr=0.8, spread__max_pips=6.0, risk__max_trades_per_day=5)
    assert scan_signature(same) == scan_signature(base_cfg)
    assert scan_signature(override(base_cfg, m5_confirmation__min_pullback_pips=3)) != scan_signature(base_cfg)
    assert scan_signature(override(base_cfg, no_chase_rule__min_pullback_pct_of_impulse=15)) != scan_signature(base_cfg)
    configs = {n: apply_preset(base_cfg, n) for n in NAMES}
    assert group_presets(configs) == [["strict"], ["medium"], ["loose", "demo_lab"]]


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
