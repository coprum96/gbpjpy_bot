"""Synthetic MT5-export files for the loader and study tests (never real market data)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

MT5_HEADER = "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>"
NEW_YORK = ZoneInfo("America/New_York")


def week_open_utc(sunday: str) -> pd.Timestamp:
    """Sunday 17:00 New York as a UTC timestamp."""
    return pd.Timestamp(datetime.fromisoformat(f"{sunday} 17:00:00")).tz_localize(NEW_YORK).tz_convert("UTC")


def forex_weeks(first_sunday: str, weeks: int, *, seed: int = 1, start_price: float = 190.0, spread_points: float = 18.0) -> pd.DataFrame:
    """Random-walk M1 candles for whole FX weeks: Sunday 17:00 New York until Friday 17:00 New York."""
    rng = np.random.default_rng(seed)
    pieces = []
    price = start_price
    sunday = pd.Timestamp(first_sunday)
    for w in range(weeks):
        opening = week_open_utc((sunday + pd.Timedelta(weeks=w)).strftime("%Y-%m-%d"))
        closing = opening + pd.Timedelta(days=5)
        index = pd.date_range(opening, closing - pd.Timedelta(minutes=1), freq="1min", tz="UTC", name="time")
        n = len(index)
        steps = rng.normal(0.0, 0.012, n)
        close = price + np.cumsum(steps)
        open_ = np.concatenate(([price], close[:-1]))
        wick = np.abs(rng.normal(0.0, 0.006, (n, 2)))
        high = np.maximum(open_, close) + wick[:, 0]
        low = np.minimum(open_, close) - wick[:, 1]
        pieces.append(
            pd.DataFrame(
                {
                    "open": np.round(open_, 3),
                    "high": np.round(high, 3),
                    "low": np.round(low, 3),
                    "close": np.round(close, 3),
                    "tick_volume": rng.integers(5, 120, n).astype("float64"),
                    "spread": spread_points,
                },
                index=index,
            )
        )
        price = float(close[-1])
    frame = pd.concat(pieces)
    frame["high"] = frame[["open", "high", "low", "close"]].max(axis=1)
    frame["low"] = frame[["open", "high", "low", "close"]].min(axis=1)
    return frame


def write_mt5_export(frame: pd.DataFrame, path: Path, server_zone: str = "Europe/Athens", *, fixed_offset_hours: float | None = None) -> Path:
    """Write ``frame`` (UTC index) as an MT5 "Export Bars" file with server wall-clock times."""
    if fixed_offset_hours is None:
        wall = frame.index.tz_convert(ZoneInfo(server_zone)).tz_localize(None)
    else:
        wall = frame.index.tz_localize(None) + pd.Timedelta(hours=fixed_offset_hours)
    lines = [MT5_HEADER]
    for t, row in zip(wall, frame.itertuples()):
        lines.append(
            f"{t:%Y.%m.%d}\t{t:%H:%M:%S}\t{row.open:.3f}\t{row.high:.3f}\t{row.low:.3f}\t{row.close:.3f}\t{int(row.tick_volume)}\t0\t{int(row.spread)}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
