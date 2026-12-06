"""Shared test helpers."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pytest

from gbpjpy_bot.config import Config, apply_overrides, load_config
from gbpjpy_bot.logging_setup import PACKAGE_LOGGER
from gbpjpy_bot.models import CANDLE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate_telegram(monkeypatch):
    """Never load .env Telegram secrets or hit api.telegram.org during pytest.

    Sets ``GBPJPY_BOT_TESTING=1``, clears credential env vars, swaps
    :class:`TelegramNotifier` for a recording fake, and fails hard if any code
    opens a real HTTP request to Telegram.
    """
    import gbpjpy_bot.live.telegram as tg

    monkeypatch.setenv(tg.TESTING_ENV, "1")
    monkeypatch.delenv(tg.ENV_TOKEN, raising=False)
    monkeypatch.delenv(tg.ENV_CHAT, raising=False)

    recorded: list[str] = []

    class _FakeNotifier:
        def __init__(self, cfg=None, *args, **kwargs) -> None:
            self.cfg = cfg if cfg is not None else tg.TelegramConfig("", "")
            self.messages = recorded

        def notify(self, text: str) -> None:
            recorded.append(text)

        def close(self) -> None:
            return None

    monkeypatch.setattr(tg, "TelegramNotifier", _FakeNotifier)
    # Also patch the import site used by DemoRunner.
    monkeypatch.setattr("gbpjpy_bot.live.demo_run.TelegramNotifier", _FakeNotifier)

    real_urlopen = urllib.request.urlopen

    def _guarded_urlopen(req, *args, **kwargs):
        url = getattr(req, "full_url", None) or getattr(req, "get_full_url", lambda: str(req))()
        if "api.telegram.org" in str(url):
            # Never include the token path in the assertion message.
            raise AssertionError("real HTTP call to api.telegram.org is forbidden in tests")
        return real_urlopen(req, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", _guarded_urlopen)
    monkeypatch.setattr(tg.urllib.request, "urlopen", _guarded_urlopen)

    yield {"messages": recorded}


def make_candles(
    start: str,
    rows: Sequence[Sequence[float]],
    minutes: int = 1,
) -> pd.DataFrame:
    """Build a candle frame from ``(open, high, low, close[, tick_volume[, spread]])`` tuples.

    ``start`` is a UTC timestamp string; candles are ``minutes`` apart.
    """
    data = []
    for row in rows:
        o, h, l, c = row[:4]
        vol = row[4] if len(row) > 4 else 1.0
        spread = row[5] if len(row) > 5 else 0.0
        data.append((o, h, l, c, vol, spread))
    index = pd.date_range(start, periods=len(data), freq=f"{minutes}min", tz="UTC", name="time")
    return pd.DataFrame(data, index=index, columns=list(CANDLE_COLUMNS), dtype="float64")


def flat_minutes(
    start: str,
    count: int,
    price: float,
    volume: float = 10.0,
    spread: float = 0.0,
) -> pd.DataFrame:
    """``count`` consecutive M1 candles that all sit at ``price`` (open=high=low=close)."""
    index = pd.date_range(start, periods=count, freq="1min", tz="UTC", name="time")
    frame = pd.DataFrame(
        {
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "tick_volume": volume,
            "spread": spread,
        },
        index=index,
    )
    return frame.astype("float64")


def random_walk_candles(count: int, seed: int = 7, minutes: int = 5) -> pd.DataFrame:
    """Deterministic pseudo-random OHLC candles for property-style tests."""
    rng = np.random.default_rng(seed)
    close = 190.0 + np.cumsum(rng.normal(0.0, 0.05, count))
    open_ = np.concatenate(([190.0], close[:-1]))
    high = np.maximum(open_, close) + np.abs(rng.normal(0.0, 0.03, count))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.0, 0.03, count))
    volume = rng.integers(10, 100, count).astype("float64")
    index = pd.date_range("2024-03-04 00:00", periods=count, freq=f"{minutes}min", tz="UTC", name="time")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "tick_volume": volume, "spread": 0.0},
        index=index,
    )


@pytest.fixture
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture
def config_path() -> Path:
    return PROJECT_ROOT / "config.yaml"


# --------------------------------------------------------------------------- config helpers

def override(cfg: Config, **changes: Any) -> Config:
    """Return a copy of ``cfg`` with dotted-path changes, e.g. ``override(cfg, stop_loss__max_distance_pips=5)``."""
    return apply_overrides(cfg, **changes)


@pytest.fixture(scope="session")
def base_cfg() -> Config:
    """The project's real config.yaml (read-only; use :func:`override` for variants)."""
    return load_config(PROJECT_ROOT / "config.yaml")


@pytest.fixture(autouse=True)
def _reset_package_logging():
    """Remove file/console handlers installed by CLI tests."""
    yield
    logger = logging.getLogger(PACKAGE_LOGGER)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = True


# --------------------------------------------------------------------------- candle helpers
def zigzag_candles(
    levels: Sequence[float],
    *,
    bars_per_leg: int = 6,
    minutes: int = 60,
    start: str = "2024-03-04 00:00",
    wick: float = 0.0,
    volume: float = 10.0,
) -> pd.DataFrame:
    """Candles whose close walks linearly through ``levels`` (``bars_per_leg`` candles per leg).

    The first candle's close is ``levels[0]``; every following candle opens at the previous close.
    A peak therefore yields one pivot high (ties resolve to the first candle).
    """
    closes: list[float] = [float(levels[0])]
    for a, b in zip(levels[:-1], levels[1:]):
        for step in range(1, bars_per_leg + 1):
            closes.append(a + (b - a) * step / bars_per_leg)
    closes_arr = np.array(closes)
    opens = np.concatenate(([closes_arr[0]], closes_arr[:-1]))
    index = pd.date_range(start, periods=len(closes_arr), freq=f"{minutes}min", tz="UTC", name="time")
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes_arr) + wick,
            "low": np.minimum(opens, closes_arr) - wick,
            "close": closes_arr,
            "tick_volume": volume,
            "spread": 0.0,
        },
        index=index,
    )
