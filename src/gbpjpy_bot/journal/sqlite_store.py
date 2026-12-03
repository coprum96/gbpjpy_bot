"""SQLite sink of the journal (stdlib ``sqlite3``).

Tables ``signals`` and ``trades`` mirror the CSV columns; ``events`` records operational events
(connection loss and recovery, kill switch, restart recovery ...).  Every call opens, commits and
closes its own connection, so a crash can lose at most the statement in flight.  Column names come
from constants in this package, never from user input; values are always bound parameters.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence

EVENT_COLUMNS: list[str] = ["time_utc", "level", "kind", "message"]


class SqliteStore:
    """Small append-only table store.

    Args:
        path: database file (created with its parent directory).
        tables: ``{table name: column names}``; each table also gets an auto ``id`` primary key.

    Raises:
        ValueError: if an existing table has different columns (never silently mixes layouts).
    """

    def __init__(self, path: Path, tables: Mapping[str, Sequence[str]]) -> None:
        self.path = Path(path)
        self.tables = {name: list(columns) for name, columns in tables.items()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            for name, columns in self.tables.items():
                existing = [row[1] for row in con.execute(f'PRAGMA table_info("{name}")')]
                if existing:
                    if existing[1:] != columns:
                        raise ValueError(
                            f"{self.path.name}: table '{name}' has a different column layout; move or delete the old file"
                        )
                    continue
                cols = ", ".join(f'"{c}"' for c in columns)
                con.execute(f'CREATE TABLE "{name}" (id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})')

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def insert(self, table: str, rows: Sequence[Mapping[str, Any]]) -> None:
        """Insert rows (missing keys become NULL; booleans are stored as 0/1)."""
        if not rows:
            return
        columns = self.tables[table]
        marks = ", ".join("?" for _ in columns)
        names = ", ".join(f'"{c}"' for c in columns)
        values = [tuple(_plain(row.get(c)) for c in columns) for row in rows]
        con = self._connect()
        try:
            with con:
                con.executemany(f'INSERT INTO "{table}" ({names}) VALUES ({marks})', values)
        finally:
            con.close()

    def fetch_all(self, table: str) -> list[dict[str, Any]]:
        """All rows of ``table`` as dicts (without the ``id`` column), oldest first."""
        con = self._connect()
        try:
            con.row_factory = sqlite3.Row
            rows = con.execute(f'SELECT * FROM "{table}" ORDER BY id').fetchall()
        finally:
            con.close()
        return [{k: row[k] for k in self.tables[table]} for row in rows]


def _plain(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    return value
