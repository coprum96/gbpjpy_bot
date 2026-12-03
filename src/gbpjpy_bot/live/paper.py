"""Paper-mode runner: the live engine on the simulated broker, replaying the M1 CSV."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from gbpjpy_bot.broker.csv_broker import PaperBroker
from gbpjpy_bot.config import Config
from gbpjpy_bot.journal.writer import Journal
from gbpjpy_bot.live.engine import Engine
from gbpjpy_bot.models import Trade

logger = logging.getLogger("gbpjpy_bot.paper")


@dataclass(frozen=True)
class PaperSummary:
    """Outcome of a paper run."""

    candles_played: int
    trades: list[Trade]
    start_balance: float
    final_balance: float
    open_positions: int
    journal_dir: Path


def run_paper(
    cfg: Config,
    m1: pd.DataFrame,
    *,
    directory: Optional[Path] = None,
    start: Optional[pd.Timestamp] = None,
    fresh: bool = True,
    stop_path: Optional[Path] = None,
) -> PaperSummary:
    """Replay ``m1`` through the engine with a :class:`PaperBroker`.

    Args:
        cfg: configuration.
        m1: M1 history (UTC).
        directory: journal/state directory (default ``paper.directory``).
        start: first candle to play; earlier candles are history (default: after ``engine.warmup_bars_required`` candles).
        fresh: delete the previous paper journal, SQLite file and risk state first.
        stop_path: kill-switch file (default from the config).
    """
    out = directory or cfg.resolve_path(cfg.paper.directory)
    if fresh:
        for name in (cfg.journal.trades_file, cfg.journal.signals_file, cfg.journal.sqlite_file, "risk_state.json"):
            (out / name).unlink(missing_ok=True)
    first = start if start is not None else m1.index[min(cfg.engine.warmup_bars_required, len(m1) - 1)]
    broker = PaperBroker(cfg, m1, start=first)
    journal = Journal.from_config(cfg, directory=out, source="paper")
    engine = Engine(cfg, broker, journal, state_path=out / "risk_state.json", stop_path=stop_path)
    broker.connect()
    engine.start()
    start_balance = broker.balance
    played = 0
    last_minute: Optional[pd.Timestamp] = None
    for moment in broker.steps():
        engine.step()
        minute = moment.floor("min")
        if minute != last_minute:
            played += 1
            last_minute = minute
    engine.stop()
    return PaperSummary(played, list(engine.trades), start_balance, broker.balance, len(engine.managed), out)
