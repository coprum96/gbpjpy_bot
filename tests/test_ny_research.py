"""NY research: 60/20/20 split, selection rules, hold-out lock (no strategy/param freeze changes)."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from pathlib import Path

import pandas as pd
import pytest

from gbpjpy_bot.backtest.ny_research import (
    PeriodStats,
    ny_holdout_lock_path,
    run_ny_research,
    select_preset,
    three_way_boundaries,
    write_ny_holdout_lock,
)
from gbpjpy_bot.backtest.range_breakout_study import HoldoutLockError, apply_range_preset
from gbpjpy_bot.config import load_config
from gbpjpy_bot.timeutils import get_zoneinfo


def test_config_ny_research_candidates_and_session() -> None:
    cfg = load_config()
    assert cfg.ny_research.train_fraction == pytest.approx(0.6)
    assert cfg.ny_research.validation_fraction == pytest.approx(0.2)
    assert len(cfg.ny_research.candidates) == 6
    assert len(cfg.ny_research.candidates) <= 6
    assert "ny_israel" in cfg.range_breakout.sessions
    sess = cfg.range_breakout.sessions["ny_israel"]
    assert sess.entry_start == time(15, 0)
    assert sess.entry_end == time(20, 0)
    # Frozen London preset untouched.
    frozen = cfg.range_breakout.presets["trend_m15_ema50"].overrides
    assert frozen == {"trend_filter.enabled": True}
    # Candidates are not in the ny_lab prefix group.
    from gbpjpy_bot.backtest.range_breakout_study import ny_lab_preset_names

    ny_lab = set(ny_lab_preset_names(cfg))
    for name in cfg.ny_research.candidates:
        assert name.startswith("research_ny_")
        assert name not in ny_lab
        assert name in cfg.range_breakout.presets


def test_three_way_boundaries_chronological() -> None:
    idx = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC")
    m1 = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "spread": 0}, index=idx)
    bounds = three_way_boundaries(m1, "Asia/Jerusalem", train_fraction=0.6, validation_fraction=0.2)
    assert bounds.first < bounds.train_end < bounds.validation_end < bounds.last
    # Boundaries are Israel midnights in UTC.
    israel = get_zoneinfo("Asia/Jerusalem")
    assert bounds.train_end.tz_convert(israel).hour == 0
    assert bounds.validation_end.tz_convert(israel).hour == 0


def test_select_preset_requires_both_positive_and_min_trades() -> None:
    good = PeriodStats(100, 50.0, 0.1, 10.0, 2.0)
    ok_val = PeriodStats(60, 50.0, 0.05, 3.0, 1.5)
    accepted, reason = select_preset(good, ok_val, 150)
    assert accepted and reason == ""

    accepted, reason = select_preset(good, PeriodStats(60, 50.0, -0.1, -1.0, 2.0), 150)
    assert not accepted and "validation" in reason

    accepted, reason = select_preset(PeriodStats(100, 50.0, 0.1, -0.5, 2.0), ok_val, 150)
    assert not accepted and "train" in reason

    accepted, reason = select_preset(PeriodStats(50, 50.0, 0.1, 5.0, 1.0), PeriodStats(50, 50.0, 0.1, 5.0, 1.0), 150)
    assert not accepted and "trades" in reason


def test_ny_holdout_lock_refuses_second_run(tmp_path: Path) -> None:
    path = write_ny_holdout_lock(
        tmp_path,
        preset="research_ny_orb",
        config_hash_value="abc",
        data_fingerprint="fp",
        timestamp="2024-01-01T00:00:00+00:00",
    )
    assert path == ny_holdout_lock_path(tmp_path, "research_ny_orb")
    assert path.is_file()
    with pytest.raises(HoldoutLockError, match="already used"):
        write_ny_holdout_lock(
            tmp_path,
            preset="research_ny_orb",
            config_hash_value="abc",
            data_fingerprint="fp",
        )
    # Different preset still allowed.
    other = write_ny_holdout_lock(
        tmp_path,
        preset="research_ny_sweep",
        config_hash_value="abc",
        data_fingerprint="fp",
    )
    assert other.is_file()


def _synthetic_m1_days(n_days: int = 40) -> pd.DataFrame:
    """Enough calendar span for a 60/20/20 split; bars cover London + NY research hours only."""
    israel = get_zoneinfo("Asia/Jerusalem")
    start_local = datetime(2024, 1, 2, 0, 0, tzinfo=israel)
    rows: list[dict] = []
    index: list[pd.Timestamp] = []
    price = 190.0
    for day_i in range(n_days):
        day = (start_local + timedelta(days=day_i)).date()
        if day.weekday() >= 5:
            continue
        # 07:00-20:00 Israel covers London filter + NY research window.
        for minute in range(7 * 60, 20 * 60 + 1):
            ts_local = datetime.combine(day, time(0, 0), tzinfo=israel) + timedelta(minutes=minute)
            ts = pd.Timestamp(ts_local).tz_convert("UTC")
            hour = ts_local.hour
            bump = 0.02 if 13 <= hour < 15 else (0.05 if 15 <= hour < 20 else 0.01)
            o = price
            h = price + 0.03 + bump
            l = price - 0.02
            c = price + (0.01 if minute % 2 == 0 else -0.01) + bump * 0.2
            price = c
            index.append(ts)
            rows.append({"open": o, "high": h, "low": l, "close": c, "spread": 2.0, "tick_volume": 1, "volume": 0})
    return pd.DataFrame(rows, index=pd.DatetimeIndex(index, tz="UTC"))


def test_run_ny_research_writes_reports_without_touching_holdout(tmp_path: Path) -> None:
    cfg = load_config()
    m1 = _synthetic_m1_days(45)
    bounds = three_way_boundaries(
        m1,
        cfg.session.timezone,
        train_fraction=cfg.ny_research.train_fraction,
        validation_fraction=cfg.ny_research.validation_fraction,
    )
    # Smoke: runner completes and never writes a hold-out lock.
    result = run_ny_research(cfg, m1, reports_dir=tmp_path)
    assert result.presets_tested == 6
    assert result.trades_csv.is_file()
    assert result.summary_path.is_file()
    assert "presets tested: 6" in result.text.lower() or "Presets tested: 6" in result.summary_md
    assert list(tmp_path.glob("holdout_lock_*.json")) == []
    # Hold-out window has no trade rows in the CSV.
    trades = pd.read_csv(result.trades_csv)
    if not trades.empty:
        assert set(trades["split"]) <= {"train", "validation"}
        times = pd.to_datetime(trades["signal_time"], utc=True)
        assert times.max() < bounds.validation_end
    # Preset application still leaves London freeze alone.
    assert apply_range_preset(cfg, "trend_m15_ema50").range_breakout.trend_filter.enabled is True
