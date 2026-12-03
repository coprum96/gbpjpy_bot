"""Tests for position sizing and the hard daily limits."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.risk.manager import RiskManager, SymbolSpec, compute_lot
from conftest import override

SPEC = SymbolSpec(volume_min=0.01, volume_step=0.01, volume_max=100.0, pip_value_per_lot=6.5)  # 0.065 USD / pip / 0.01 lot


def _t(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


# --------------------------------------------------------------------------- sizing
def test_lot_is_rounded_down_to_the_step(base_cfg) -> None:
    # 1000 USD * 0.5% = 5 USD; 15 pips * 6.5 = 97.5 USD per lot -> 0.0513 -> 0.05
    result = compute_lot(base_cfg.risk, 1000.0, 15.0, SPEC)
    assert result.allowed and result.lot == 0.05
    assert result.risk_usd == pytest.approx(0.05 * 97.5)
    assert result.risk_pct <= 0.5 + 1e-9


def test_lot_never_rounds_up(base_cfg) -> None:
    # 5 USD / (10 pips * 6.5) = 0.0769 lot -> 0.07
    assert compute_lot(base_cfg.risk, 1000.0, 10.0, SPEC).lot == 0.07


def test_small_account_is_capped_at_001_lot(base_cfg) -> None:
    # 190 USD, 0.5% = 0.95 USD; 5-pip SL -> 0.0292 lot -> 0.02, capped to 0.01
    result = compute_lot(base_cfg.risk, 190.0, 5.0, SPEC)
    assert result.allowed and result.lot == 0.01 and "capped" in result.reason
    # exactly at the threshold the cap no longer applies
    assert compute_lot(base_cfg.risk, 200.0, 2.0, SPEC).lot > 0.01


def test_micro_account_uses_min_lot_when_real_risk_is_at_most_1pct(base_cfg) -> None:
    # 50 USD: budget 0.25 USD; 15 pips at 0.01 lot = 0.975 USD = 1.95% -> too much
    refused = compute_lot(base_cfg.risk, 50.0, 15.0, SPEC)
    assert not refused.allowed and "1.95%" in refused.reason
    # 150 USD: budget 0.75; computed lot 0.0077 < 0.01; min lot risks 0.975 USD = 0.65% -> allowed
    allowed = compute_lot(base_cfg.risk, 150.0, 15.0, SPEC)
    assert allowed.allowed and allowed.lot == 0.01
    assert allowed.risk_pct == pytest.approx(0.65) and "minimum lot" in allowed.reason


def test_skip_action_never_trades_below_the_minimum(base_cfg) -> None:
    cfg = override(base_cfg, risk__below_min_volume_action="skip")
    result = compute_lot(cfg.risk, 150.0, 15.0, SPEC)
    assert not result.allowed and "action=skip" in result.reason


def test_volume_max_and_bad_input(base_cfg) -> None:
    tiny = SymbolSpec(0.01, 0.01, 0.5, 6.5)
    assert compute_lot(base_cfg.risk, 1_000_000.0, 10.0, tiny).lot == 0.5
    assert not compute_lot(base_cfg.risk, 1000.0, 0.0, SPEC).allowed
    assert not compute_lot(base_cfg.risk, 0.0, 10.0, SPEC).allowed


# --------------------------------------------------------------------------- daily limits
def _enter(manager: RiskManager, when: str, balance: float = 1000.0, *, passed: bool = True, sl: float = 10.0):
    return manager.evaluate_entry(now=_t(when), balance=balance, checklist_passed=passed, sl_pips=sl, spec=SPEC)


def test_block_when_checklist_is_not_10_of_10(base_cfg) -> None:
    decision = _enter(RiskManager(base_cfg.risk), "2024-01-16 08:00", passed=False)
    assert not decision.allowed and "checklist" in decision.reason


def test_max_one_open_position(base_cfg) -> None:
    manager = RiskManager(base_cfg.risk)
    assert _enter(manager, "2024-01-16 08:00").allowed
    manager.register_entry(_t("2024-01-16 08:00"), 1000.0)
    decision = _enter(manager, "2024-01-16 08:30")
    assert not decision.allowed and "already open" in decision.reason


def test_max_three_trades_per_day(base_cfg) -> None:
    manager = RiskManager(base_cfg.risk)
    for hour in (8, 9, 10):
        assert _enter(manager, f"2024-01-16 {hour:02d}:00").allowed
        manager.register_entry(_t(f"2024-01-16 {hour:02d}:00"), 1000.0)
        manager.register_exit(_t(f"2024-01-16 {hour:02d}:30"), 1000.0, +1.0, "win")
    decision = _enter(manager, "2024-01-16 11:00")
    assert not decision.allowed and "3 trades today" in decision.reason


def test_day_ends_after_two_stops_in_a_row_and_resets_next_israel_day(base_cfg) -> None:
    manager = RiskManager(base_cfg.risk)
    for hour in (8, 9):
        manager.register_entry(_t(f"2024-01-16 {hour:02d}:00"), 1000.0)
        manager.register_exit(_t(f"2024-01-16 {hour:02d}:30"), 1000.0, -1.0, "loss")
    blocked = _enter(manager, "2024-01-16 12:00")  # 14:00 Israel, same day
    assert not blocked.allowed and "2 stopped trades in a row" in blocked.reason
    # 2024-01-16 22:30 UTC is already 00:30 on the 17th in Israel -> a new day
    assert _enter(manager, "2024-01-16 22:30").allowed


def test_a_win_or_breakeven_breaks_the_stop_streak(base_cfg) -> None:
    manager = RiskManager(base_cfg.risk)
    outcomes = [("loss", -1.0), ("be", 0.0), ("loss", -1.0)]
    for i, (outcome, pnl) in enumerate(outcomes):
        manager.register_entry(_t(f"2024-01-16 0{7 + i}:00"), 1000.0)
        manager.register_exit(_t(f"2024-01-16 0{7 + i}:30"), 1000.0, pnl, outcome)  # type: ignore[arg-type]
    assert manager.state.consecutive_stops == 1 and not manager.state.ended_reason


def test_breakeven_counts_as_a_stop_only_when_configured(base_cfg) -> None:
    cfg = override(base_cfg, risk__count_breakeven_exit_as_stop=True)
    manager = RiskManager(cfg.risk)
    for hour in (8, 9):
        manager.register_entry(_t(f"2024-01-16 {hour:02d}:00"), 1000.0)
        manager.register_exit(_t(f"2024-01-16 {hour:02d}:30"), 1000.0, 0.0, "be")
    assert manager.state.ended_reason


def test_day_ends_at_minus_one_percent(base_cfg) -> None:
    manager = RiskManager(base_cfg.risk)
    manager.register_entry(_t("2024-01-16 08:00"), 1000.0)
    manager.register_exit(_t("2024-01-16 08:30"), 1000.0, -9.99, "win")  # not yet -1%
    assert _enter(manager, "2024-01-16 09:00").allowed
    manager.register_entry(_t("2024-01-16 09:00"), 990.0)
    manager.register_exit(_t("2024-01-16 09:30"), 990.0, -0.02, "win")  # -10.01 total
    decision = _enter(manager, "2024-01-16 10:00", balance=990.0)
    assert not decision.allowed and "daily loss" in decision.reason


def test_state_roundtrip_and_corrupt_file(base_cfg, tmp_path) -> None:
    manager = RiskManager(base_cfg.risk)
    manager.register_entry(_t("2024-01-16 08:00"), 1000.0)
    path = tmp_path / "state" / "risk.json"
    manager.save(path)
    restored = RiskManager(base_cfg.risk)
    restored.load(path)
    assert restored.state == manager.state and restored.open_positions == 1
    path.write_text("{not json", encoding="utf-8")
    fresh = RiskManager(base_cfg.risk)
    fresh.load(path)
    assert fresh.state.trades == 0
