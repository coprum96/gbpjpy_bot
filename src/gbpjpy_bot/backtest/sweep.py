"""Parameter sweeps over the contexts collected once by the engine."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Callable, Optional

from gbpjpy_bot.backtest.engine import (
    BacktestResult,
    CandidateSet,
    run_variant,
    variant_config,
)
from gbpjpy_bot.backtest.metrics import Metrics, compute_metrics
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.config import Config
from gbpjpy_bot.risk.manager import SymbolSpec

logger = logging.getLogger("gbpjpy_bot.backtest")

MODES = ("windows", "any_time")


@dataclass(frozen=True)
class SweepPoint:
    """One parameter combination with its result."""

    mode: str
    min_rr: float
    max_sl_pips: float
    breakeven: Optional[float]  # None = off
    result: BacktestResult
    metrics: Metrics

    @property
    def breakeven_label(self) -> str:
        return "off" if self.breakeven is None else f"{self.breakeven:g}R"


def _run_point(
    cfg: Config,
    candidates: CandidateSet,
    arrays: MarketArrays,
    spec: Optional[SymbolSpec],
    mode: str,
    min_rr: float,
    max_sl: float,
    breakeven: Optional[float],
) -> SweepPoint:
    variant = variant_config(
        cfg,
        mode=mode,
        min_rr=min_rr,
        max_sl_pips=max_sl,
        breakeven_trigger_r=breakeven,
        breakeven_off=breakeven is None,
    )
    be_text = "off" if breakeven is None else f"{breakeven:g}R"
    label = f"{mode} rr>={min_rr:g} sl<={max_sl:g} be={be_text}"
    params: dict[str, object] = {"mode": mode, "min_rr": min_rr, "max_sl_pips": max_sl, "breakeven": be_text}
    result = run_variant(variant, candidates, arrays, spec=spec, label=label, params=params)
    return SweepPoint(mode, min_rr, max_sl, breakeven, result, compute_metrics(result.trades, cfg.backtest.initial_balance))


def run_sweep(
    cfg: Config,
    candidates: CandidateSet,
    arrays: MarketArrays,
    *,
    modes: tuple[str, ...] = MODES,
    spec: Optional[SymbolSpec] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> list[SweepPoint]:
    """Full grid: ``backtest.sweep`` min_rr x max_sl_pips x breakeven, for every mode."""
    grid = cfg.backtest.sweep
    combos = list(itertools.product(modes, grid.min_rr, grid.max_sl_pips, grid.breakeven_trigger_r))
    points: list[SweepPoint] = []
    for done, (mode, min_rr, max_sl, breakeven) in enumerate(combos, start=1):
        points.append(_run_point(cfg, candidates, arrays, spec, mode, min_rr, max_sl, breakeven))
        if progress is not None:
            progress(done, len(combos))
    return points


def one_factor_tables(
    cfg: Config,
    candidates: CandidateSet,
    arrays: MarketArrays,
    *,
    modes: tuple[str, ...] = MODES,
    spec: Optional[SymbolSpec] = None,
) -> dict[str, list[SweepPoint]]:
    """Vary one parameter at a time around the configured values (the clearest comparison).

    Returns:
        ``{"min_rr": [...], "max_sl_pips": [...], "breakeven": [...]}``; each list holds the
        points for every mode and swept value.
    """
    base_rr = cfg.take_profit.min_rr
    base_sl = cfg.stop_loss.max_distance_pips
    base_be: Optional[float] = cfg.take_profit.breakeven.trigger_r if cfg.take_profit.breakeven.enabled else None
    grid = cfg.backtest.sweep
    tables: dict[str, list[SweepPoint]] = {"min_rr": [], "max_sl_pips": [], "breakeven": []}
    for mode in modes:
        for value in grid.min_rr:
            tables["min_rr"].append(_run_point(cfg, candidates, arrays, spec, mode, value, base_sl, base_be))
        for value in grid.max_sl_pips:
            tables["max_sl_pips"].append(_run_point(cfg, candidates, arrays, spec, mode, base_rr, value, base_be))
        for be_value in grid.breakeven_trigger_r:
            tables["breakeven"].append(_run_point(cfg, candidates, arrays, spec, mode, base_rr, base_sl, be_value))
    return tables
