"""Append-only journals: CSV files and/or one SQLite database (``journal.csv_enabled`` / ``sqlite_enabled``).

* ``signals`` - one row per evaluated signal: all 10 checklist results with their reasons, the
  liquidity-sweep bonus flag (if ``journal.include_bonus_sweep_flag``) and what happened (action).
* ``trades`` - one row per closed trade.
* ``events`` (SQLite only) - operational events such as connection loss, kill switch, recovery.

CSV files are created with a header on first use.  If an existing file or table has a different layout
the journal refuses to append (``ValueError``) instead of silently mixing layouts.  Nothing here ever
receives credentials.
"""

from __future__ import annotations

import csv
import dataclasses
import logging
from pathlib import Path
from typing import Any, Mapping, Optional

import pandas as pd

from gbpjpy_bot.config import Config
from gbpjpy_bot.journal.sqlite_store import EVENT_COLUMNS, SqliteStore
from gbpjpy_bot.strategy.checklist import ChecklistReport
from gbpjpy_bot.timeutils import get_zoneinfo

logger = logging.getLogger("gbpjpy_bot.journal")

_NUMBERS = range(1, 11)

SIGNAL_COLUMNS: list[str] = (
    ["source", "time_utc", "time_israel", "direction", "passed_count", "all_passed", "bonus_sweep"]
    + [f"check_{n:02d}" for n in _NUMBERS]
    + [f"check_{n:02d}_reason" for n in _NUMBERS]
    + ["action", "action_reason", "lot", "risk_usd"]
)

TRADE_COLUMNS: list[str] = [
    "source",
    "number",
    "direction",
    "signal_time",
    "entry_time",
    "exit_time",
    "entry",
    "sl",
    "tp",
    "exit_price",
    "outcome",
    "be_moved",
    "lot",
    "sl_pips",
    "tp_pips",
    "planned_rr",
    "pnl_pips",
    "pnl_usd",
    "risk_usd",
    "r_multiple",
    "window",
    "hour_israel",
    "sweep_bonus",
    "zone",
]


class Journal:
    """Writer for the signals and trades CSV files.

    Args:
        directory: output directory (created if missing).
        signals_file: file name of the signal journal.
        trades_file: file name of the trade journal.
        include_bonus_sweep_flag: write the sweep bonus flag (``False`` leaves the column empty).
        timezone: time zone for the ``time_israel`` column.
        source: tag written into every row (e.g. ``"backtest:windows"`` or ``"live"``).
    """

    def __init__(
        self,
        directory: Path,
        *,
        signals_file: str,
        trades_file: str,
        include_bonus_sweep_flag: bool,
        timezone: str,
        source: str = "live",
        csv_enabled: bool = True,
        sqlite_file: Optional[str] = None,
    ) -> None:
        self.directory = Path(directory)
        self.csv_enabled = csv_enabled
        self.signals_path = self.directory / signals_file
        self.trades_path = self.directory / trades_file
        self.include_bonus = include_bonus_sweep_flag
        self.source = source
        self._zone = get_zoneinfo(timezone)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sqlite: Optional[SqliteStore] = None
        if sqlite_file:
            self.sqlite = SqliteStore(
                self.directory / sqlite_file,
                {"signals": SIGNAL_COLUMNS, "trades": TRADE_COLUMNS, "events": EVENT_COLUMNS},
            )
        self._zone_name = timezone

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        *,
        directory: Optional[Path] = None,
        source: str = "live",
        sqlite: Optional[bool] = None,
    ) -> "Journal":
        """Journal configured by ``journal.*``.

        Args:
            cfg: configuration.
            directory: overrides ``journal.directory``.
            source: tag written into every row.
            sqlite: overrides ``journal.sqlite_enabled``.
        """
        use_sqlite = cfg.journal.sqlite_enabled if sqlite is None else sqlite
        return cls(
            directory if directory is not None else cfg.resolve_path(cfg.journal.directory),
            signals_file=cfg.journal.signals_file,
            trades_file=cfg.journal.trades_file,
            include_bonus_sweep_flag=cfg.journal.include_bonus_sweep_flag,
            timezone=cfg.session.timezone,
            source=source,
            csv_enabled=cfg.journal.csv_enabled,
            sqlite_file=cfg.journal.sqlite_file if use_sqlite else None,
        )

    # ------------------------------------------------------------------ signals
    def signal_row(
        self,
        report_dict: Mapping[str, Any],
        *,
        action: str,
        reason: str = "",
        lot: float = 0.0,
        risk_usd: float = 0.0,
    ) -> dict[str, Any]:
        """Build a signal row from ``ChecklistReport.as_dict()``."""
        moment = pd.Timestamp(str(report_dict["as_of_utc"]))
        row: dict[str, Any] = {
            "source": self.source,
            "time_utc": moment.strftime("%Y-%m-%d %H:%M"),
            "time_israel": moment.tz_convert(self._zone).strftime("%Y-%m-%d %H:%M"),
            "direction": report_dict.get("direction", ""),
            "passed_count": report_dict.get("passed_count", 0),
            "all_passed": report_dict.get("all_passed", False),
            "bonus_sweep": report_dict.get("bonus_sweep", False) if self.include_bonus else "",
            "action": action,
            "action_reason": reason,
            "lot": lot,
            "risk_usd": round(risk_usd, 2),
        }
        for n in _NUMBERS:
            row[f"check_{n:02d}"] = report_dict.get(f"check_{n:02d}", "")
            row[f"check_{n:02d}_reason"] = report_dict.get(f"check_{n:02d}_reason", "")
        return row

    def log_signal(
        self,
        report: ChecklistReport,
        *,
        action: str,
        reason: str = "",
        lot: float = 0.0,
        risk_usd: float = 0.0,
    ) -> None:
        """Append one signal with all 10 checks (``action`` e.g. ``entered``, ``checklist_failed``, ``risk_refused``)."""
        self.log_signal_dict(report.as_dict(), action=action, reason=reason, lot=lot, risk_usd=risk_usd)

    def log_signal_dict(self, report_dict: Mapping[str, Any], **kwargs: Any) -> None:
        """Append a signal given the flat ``as_dict()`` form (used for pre-computed backtest rows)."""
        self._append("signals", self.signals_path, SIGNAL_COLUMNS, [self.signal_row(report_dict, **kwargs)])

    def log_signal_dicts(self, rows: list[Mapping[str, Any]], **kwargs: Any) -> None:
        """Append many signals at once with the same action."""
        self._append("signals", self.signals_path, SIGNAL_COLUMNS, [self.signal_row(r, **kwargs) for r in rows])

    # ------------------------------------------------------------------- trades
    def log_trade(self, trade: Any) -> None:
        """Append one closed trade (a dataclass such as ``backtest.engine.Trade``)."""
        row = dataclasses.asdict(trade)
        for key in ("signal_time", "entry_time", "exit_time"):
            row[key] = pd.Timestamp(row[key]).strftime("%Y-%m-%d %H:%M")
        if not self.include_bonus:
            row["sweep_bonus"] = ""
        row["source"] = self.source
        self._append("trades", self.trades_path, TRADE_COLUMNS, [row])

    def log_event(self, kind: str, message: str, level: str = "INFO", when: Optional[pd.Timestamp] = None) -> None:
        """Record an operational event (SQLite ``events`` table; always also available in the log)."""
        if self.sqlite is None:
            return
        moment = (when if when is not None else pd.Timestamp.now(tz="UTC")).tz_convert("UTC")
        self.sqlite.insert(
            "events", [{"time_utc": moment.strftime("%Y-%m-%d %H:%M:%S"), "level": level, "kind": kind, "message": message}]
        )

    # ------------------------------------------------------------------ plumbing
    def _append(self, table: str, path: Path, columns: list[str], rows: list[Mapping[str, Any]]) -> None:
        if not rows:
            return
        if self.sqlite is not None:
            self.sqlite.insert(table, rows)
        if not self.csv_enabled:
            return
        exists = path.exists() and path.stat().st_size > 0
        if exists:
            with path.open("r", encoding="utf-8", newline="") as handle:
                header = next(csv.reader(handle), [])
            if header != columns:
                raise ValueError(
                    f"{path.name} has a different column layout than this version writes; "
                    f"move or delete the old file ({path})"
                )
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerows(rows)
        logger.debug("journal: %d row(s) -> %s", len(rows), path.name)
