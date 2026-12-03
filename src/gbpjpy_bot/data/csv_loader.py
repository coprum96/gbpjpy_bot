"""Read / write candle CSV files.

Two layouts are accepted by :func:`load_candles_csv`:

**Canonical** (what the project writes; comma separated)::

    time,open,high,low,close,tick_volume,spread
    2024-03-04 09:00:00,189.512,189.534,189.498,189.520,87,18

``time`` is the candle **open** time, ``spread`` is in MT5 *points*
(3-digit GBPJPY: 10 points = 1 pip; ``0`` = unknown).  ``time`` may carry an
explicit offset (``2024-03-04T07:00:00Z``); otherwise it is interpreted in the
time zone passed to the loader.

**MetaTrader 5 "Export Bars"** (tab or comma separated, angle-bracket header)::

    <DATE>	<TIME>	<OPEN>	<HIGH>	<LOW>	<CLOSE>	<TICKVOL>	<VOL>	<SPREAD>
    2024.03.04	09:00:00	189.512	189.534	189.498	189.520	87	0	18

The timestamps of an MT5 export are in **server time**.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Union
from zoneinfo import ZoneInfo

import pandas as pd

from gbpjpy_bot.models import CANDLE_COLUMNS, empty_candles, validate_candles
from gbpjpy_bot.timeutils import localize_naive_to_utc

logger = logging.getLogger(__name__)

_MT5_DATE_FORMAT = "%Y.%m.%d"
_OFFSET_SUFFIX_RE = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")

_COLUMN_ALIASES = {
    "tickvol": "tick_volume",
    "tick_volume": "tick_volume",
    "tickvolume": "tick_volume",
    "vol": "real_volume",
    "real_volume": "real_volume",
    "volume": "volume",
}


def _normalise_columns(columns: list[str]) -> list[str]:
    """Lower-case column names, strip ``<>`` and apply aliases."""
    cleaned = []
    for name in columns:
        key = str(name).strip().strip("<>").strip().lower()
        cleaned.append(_COLUMN_ALIASES.get(key, key))
    # MT4-style exports call tick volume simply "volume"
    if "tick_volume" not in cleaned and "volume" in cleaned:
        cleaned[cleaned.index("volume")] = "tick_volume"
    return cleaned


def _sniff_separator(first_line: str) -> str:
    if "\t" in first_line:
        return "\t"
    if ";" in first_line and "," not in first_line:
        return ";"
    return ","


def _parse_times(raw: pd.DataFrame) -> tuple[pd.DatetimeIndex, bool]:
    """Parse the time columns.

    Returns:
        ``(index, is_aware)``: a tz-aware UTC index if the file carries explicit
        UTC offsets, otherwise a tz-naive wall-clock index.
    """
    if "date" in raw.columns and "time" in raw.columns:
        text = raw["date"].astype(str).str.strip() + " " + raw["time"].astype(str).str.strip()
        try:
            naive = pd.to_datetime(text, format=f"{_MT5_DATE_FORMAT} %H:%M:%S")
        except ValueError:
            naive = pd.to_datetime(text)
        return pd.DatetimeIndex(naive), False
    if "time" not in raw.columns:
        raise ValueError("CSV needs a 'time' column (canonical) or '<DATE>' + '<TIME>' (MT5 export)")
    text = raw["time"].astype(str).str.strip()
    has_offset = text.str.contains(_OFFSET_SUFFIX_RE)
    if has_offset.all():
        return pd.DatetimeIndex(pd.to_datetime(text, utc=True)), True
    if has_offset.any():
        raise ValueError("CSV mixes timestamps with and without a UTC offset")
    return pd.DatetimeIndex(pd.to_datetime(text)), False


def load_candles_csv(path: Union[str, Path], tz: ZoneInfo) -> pd.DataFrame:
    """Load a candle CSV (canonical or MT5 export) into a validated candle frame.

    Args:
        path: CSV file.
        tz: time zone of naive timestamps in the file (use the broker server
            time zone for MT5 exports, UTC for files written by this project).

    Returns:
        Candle frame (UTC index of open times, see :mod:`gbpjpy_bot.models`).
        Duplicate timestamps keep the last row; rows are sorted ascending.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        ValueError: on missing columns, unparsable times or inconsistent OHLC.
    """
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Candle CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig") as handle:
        first_line = handle.readline()
    if not first_line.strip():
        return empty_candles()

    raw = pd.read_csv(csv_path, sep=_sniff_separator(first_line), encoding="utf-8-sig")
    raw.columns = _normalise_columns(list(raw.columns))
    if raw.empty:
        return empty_candles()

    needed = ["open", "high", "low", "close"]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise ValueError(f"{csv_path.name}: missing columns {missing} (found {list(raw.columns)})")

    index, is_aware = _parse_times(raw)
    # Sort rows by time BEFORE localizing: DST-ambiguity inference needs ascending order.
    order = index.argsort(kind="stable")
    raw = raw.iloc[order].reset_index(drop=True)
    index = index[order]
    if not is_aware:
        index = localize_naive_to_utc(index, tz)

    frame = pd.DataFrame(index=index)
    for column in needed:
        frame[column] = pd.to_numeric(raw[column].to_numpy(), errors="raise")
    frame["tick_volume"] = (
        pd.to_numeric(raw["tick_volume"].to_numpy(), errors="coerce")
        if "tick_volume" in raw.columns
        else 0.0
    )
    frame["spread"] = (
        pd.to_numeric(raw["spread"].to_numpy(), errors="coerce") if "spread" in raw.columns else 0.0
    )
    frame[["tick_volume", "spread"]] = frame[["tick_volume", "spread"]].fillna(0.0)
    frame.index.name = "time"

    frame = frame.sort_index(kind="stable")
    duplicates = int(frame.index.duplicated(keep="last").sum())
    if duplicates:
        logger.warning("%s: dropped %d duplicate timestamps (kept last)", csv_path.name, duplicates)
        frame = frame[~frame.index.duplicated(keep="last")]

    frame = frame.loc[:, list(CANDLE_COLUMNS)].astype("float64")
    validate_candles(frame)
    return frame


def write_candles_csv(frame: pd.DataFrame, path: Union[str, Path]) -> None:
    """Write a candle frame in the canonical format (timestamps in UTC with ``Z``)."""
    validate_candles(frame)
    out = frame.copy()
    out.insert(0, "time", out.index.strftime("%Y-%m-%dT%H:%M:%SZ"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
