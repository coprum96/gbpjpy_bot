"""Tests for the config loader."""

from __future__ import annotations

from datetime import time
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gbpjpy_bot.config import Config, load_config, parse_hhmm


def _write_variant(tmp_path: Path, source: Path, mutate) -> Path:
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    mutate(raw)
    target = tmp_path / "config.yaml"
    target.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return target


def test_project_config_loads(config_path: Path) -> None:
    cfg = load_config(config_path)
    assert isinstance(cfg, Config)
    assert cfg.instrument.symbol == "GBPJPY"
    assert cfg.root == config_path.parent.resolve()


def test_session_windows_are_10_13_and_16_19_israel_mon_fri(config_path: Path) -> None:
    cfg = load_config(config_path)
    assert cfg.session.timezone == "Asia/Jerusalem"
    assert cfg.session.mode == "windows"
    assert [(w.start, w.end) for w in cfg.session.windows] == [(time(10, 0), time(13, 0)), (time(16, 0), time(19, 0))]
    assert (cfg.session.rollover_block.start, cfg.session.rollover_block.end) == (time(23, 30), time(1, 0))
    assert cfg.session.friday_block.after == time(22, 0)
    assert cfg.session.trading_days == [0, 1, 2, 3, 4]
    assert cfg.session.close_positions_at_end is False


def test_micro_account_sizing_settings(config_path: Path) -> None:
    cfg = load_config(config_path)
    assert cfg.risk.below_min_volume_action == "use_min_lot_if_risk_le_1pct"
    assert cfg.risk.min_lot_max_risk_pct == 1.0
    assert cfg.risk.small_account.max_lot == 0.01
    assert cfg.broker.pip_value_fallback_usd_per_lot == pytest.approx(6.5)  # 0.065 USD per 0.01 lot


def test_credentials_are_env_var_names_only(config_path: Path) -> None:
    cfg = load_config(config_path)
    env = cfg.broker.credentials_env
    assert env.password == "MT5_PASSWORD"
    for name in (env.login, env.password, env.server, env.terminal_path):
        assert name.isupper() and name.replace("_", "").isalnum(), f"{name!r} is not an env-var name"


def test_all_configured_paths_are_relative(config_path: Path) -> None:
    cfg = load_config(config_path)
    for rel in (cfg.csv_data.m1, cfg.news_blackout.file, cfg.risk.state_file, cfg.journal.directory):
        assert not Path(rel).is_absolute()
        assert cfg.resolve_path(rel).is_relative_to(cfg.root)


def test_resolve_path_rejects_absolute(config_path: Path) -> None:
    cfg = load_config(config_path)
    with pytest.raises(ValueError):
        cfg.resolve_path("/etc/passwd")
    with pytest.raises(ValueError):
        cfg.resolve_path("C:\\Windows")


@pytest.mark.parametrize("text,expected", [("9:00", time(9, 0)), ("09:30", time(9, 30)), ("13:00", time(13, 0))])
def test_parse_hhmm(text: str, expected: time) -> None:
    assert parse_hhmm(text) == expected


@pytest.mark.parametrize("text", ["25:00", "9", "9:7", "abc", "12:60"])
def test_parse_hhmm_rejects_garbage(text: str) -> None:
    with pytest.raises(ValueError):
        parse_hhmm(text)


def test_unknown_key_is_rejected(tmp_path: Path, config_path: Path) -> None:
    path = _write_variant(tmp_path, config_path, lambda raw: raw["spread"].update(max_pipz=1))
    with pytest.raises(ValidationError):
        load_config(path)


def test_absolute_path_is_rejected(tmp_path: Path, config_path: Path) -> None:
    path = _write_variant(tmp_path, config_path, lambda raw: raw["csv_data"].update(m1="/abs/path.csv"))
    with pytest.raises(ValidationError):
        load_config(path)


def test_unknown_timezone_is_rejected(tmp_path: Path, config_path: Path) -> None:
    path = _write_variant(tmp_path, config_path, lambda raw: raw["broker"].update(server_timezone="Mars/Base"))
    with pytest.raises(ValidationError):
        load_config(path)


def test_inverted_session_window_is_rejected(tmp_path: Path, config_path: Path) -> None:
    path = _write_variant(
        tmp_path, config_path, lambda raw: raw["session"]["windows"][0].update(start="14:00", end="13:00")
    )
    with pytest.raises(ValidationError):
        load_config(path)


def test_overlapping_session_windows_are_rejected(tmp_path: Path, config_path: Path) -> None:
    path = _write_variant(tmp_path, config_path, lambda raw: raw["session"]["windows"][1].update(start="12:00"))
    with pytest.raises(ValidationError):
        load_config(path)


def test_unknown_session_mode_is_rejected(tmp_path: Path, config_path: Path) -> None:
    path = _write_variant(tmp_path, config_path, lambda raw: raw["session"].update(mode="always"))
    with pytest.raises(ValidationError):
        load_config(path)


def test_mentor_based_defaults(config_path: Path) -> None:
    cfg = load_config(config_path)
    assert cfg.take_profit.min_rr == 1.2
    assert cfg.stop_loss.max_distance_pips == 20
    assert cfg.take_profit.breakeven.trigger_r == 1.0
    assert cfg.trading.allowed_directions == ["long", "short"]
    sweep = cfg.backtest.sweep
    assert sweep.min_rr == [1.0, 1.2, 1.5, 2.0]
    assert sweep.max_sl_pips == [10, 15, 20]
    assert sweep.breakeven_trigger_r == [None, 0.8, 1.0]


def test_apply_overrides_validates_and_rejects_typos(base_cfg) -> None:
    from gbpjpy_bot.config import apply_overrides

    assert apply_overrides(base_cfg, take_profit__min_rr=2.0).take_profit.min_rr == 2.0
    with pytest.raises(KeyError):
        apply_overrides(base_cfg, take_profit__min_rrr=2.0)
    with pytest.raises(ValidationError):
        apply_overrides(base_cfg, trading__allowed_directions=[])


def test_invalid_risk_action_is_rejected(tmp_path: Path, config_path: Path) -> None:
    path = _write_variant(
        tmp_path, config_path, lambda raw: raw["risk"].update(below_min_volume_action="yolo")
    )
    with pytest.raises(ValidationError):
        load_config(path)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_checklist_must_require_all_ten(tmp_path: Path, config_path: Path) -> None:
    path = _write_variant(tmp_path, config_path, lambda raw: raw["checklist"].update(required_passes=9))
    with pytest.raises(ValidationError):
        load_config(path)
