"""RiskManager state file: atomic save, ``extra`` data, tolerant load."""

from __future__ import annotations

import logging

import pandas as pd

from gbpjpy_bot.risk.manager import RiskManager

NOW = pd.Timestamp("2024-01-16 09:00", tz="UTC")


def test_save_and_load_round_trip_with_extra(base_cfg, tmp_path) -> None:
    path = tmp_path / "state" / "risk_state.json"
    rm = RiskManager(base_cfg.risk)
    rm.register_entry(NOW, 1000.0)
    rm.register_exit(NOW, 1000.0, -10.0, "loss")
    rm.save(path, extra={"managed": {"7": {"ticket": 7}}, "trade_counter": 3})
    assert not list(path.parent.glob("*.tmp"))  # temp file was renamed away

    fresh = RiskManager(base_cfg.risk)
    extra = fresh.load(path)
    assert extra == {"managed": {"7": {"ticket": 7}}, "trade_counter": 3}
    assert fresh.state == rm.state and fresh.state.consecutive_stops == 1


def test_load_without_a_file_or_extra(base_cfg, tmp_path) -> None:
    rm = RiskManager(base_cfg.risk)
    assert rm.load(tmp_path / "missing.json") == {}
    rm.save(tmp_path / "plain.json")
    assert RiskManager(base_cfg.risk).load(tmp_path / "plain.json") == {}


def test_corrupt_file_is_ignored_with_a_warning(base_cfg, tmp_path, caplog) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    rm = RiskManager(base_cfg.risk)
    with caplog.at_level(logging.WARNING):
        assert rm.load(path) == {}
    assert rm.state.trades == 0
    assert caplog.records and caplog.records[0].levelno == logging.WARNING
