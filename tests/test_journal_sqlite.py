"""SQLite journal store and the CSV + SQLite journal."""

from __future__ import annotations

import csv
import sqlite3

import pandas as pd
import pytest

from gbpjpy_bot.journal.sqlite_store import EVENT_COLUMNS, SqliteStore
from gbpjpy_bot.journal.writer import Journal


def test_store_round_trip_and_types(tmp_path) -> None:
    import numpy as np

    store = SqliteStore(tmp_path / "sub" / "j.sqlite", {"t": ["a", "b", "c"]})
    store.insert("t", [{"a": 1, "b": True, "c": np.float64(2.5)}, {"a": 2}])
    rows = store.fetch_all("t")
    assert rows == [{"a": 1, "b": 1, "c": 2.5}, {"a": 2, "b": None, "c": None}]
    store.insert("t", [])  # no-op


def test_store_reopens_existing_file_and_rejects_a_different_layout(tmp_path) -> None:
    path = tmp_path / "j.sqlite"
    SqliteStore(path, {"t": ["a", "b"]}).insert("t", [{"a": 1, "b": 2}])
    assert len(SqliteStore(path, {"t": ["a", "b"]}).fetch_all("t")) == 1  # appended to, not recreated
    with pytest.raises(ValueError, match="different column layout"):
        SqliteStore(path, {"t": ["a", "x"]})


def test_journal_writes_csv_and_sqlite(base_cfg, tmp_path) -> None:
    journal = Journal.from_config(base_cfg, directory=tmp_path, source="unit")
    journal.log_event("start", "hello", when=pd.Timestamp("2024-01-16 09:00", tz="UTC"))
    journal.log_event("oops", "bad thing", level="ERROR")
    events = journal.sqlite.fetch_all("events")  # type: ignore[union-attr]
    assert [e["kind"] for e in events] == ["start", "oops"]
    assert list(events[0]) == EVENT_COLUMNS and events[0]["time_utc"] == "2024-01-16 09:00:00"
    assert events[1]["level"] == "ERROR"
    con = sqlite3.connect(tmp_path / base_cfg.journal.sqlite_file)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert {"signals", "trades", "events"} <= names


def test_journal_can_disable_either_backend(base_cfg, tmp_path) -> None:
    from conftest import override

    only_csv = override(base_cfg, journal__sqlite_enabled=False)
    j1 = Journal.from_config(only_csv, directory=tmp_path / "a")
    assert j1.sqlite is None
    j1.log_event("x", "no database: ignored silently")
    assert not (tmp_path / "a" / base_cfg.journal.sqlite_file).exists()

    only_sqlite = override(base_cfg, journal__csv_enabled=False)
    j2 = Journal.from_config(only_sqlite, directory=tmp_path / "b")
    assert j2.sqlite is not None and not j2.csv_enabled
