"""High-level backtest run used by the ``backtest`` command."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from gbpjpy_bot.backtest import report as rpt
from gbpjpy_bot.backtest.engine import BacktestResult, collect_candidates, run_variant, variant_config
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.backtest.sweep import MODES, SweepPoint, one_factor_tables, run_sweep
from gbpjpy_bot.config import Config
from gbpjpy_bot.journal.writer import Journal
from gbpjpy_bot.strategy.news import NewsCalendar


def run_backtest(
    cfg: Config,
    m1: pd.DataFrame,
    news: Optional[NewsCalendar] = None,
    *,
    modes: tuple[str, ...] = MODES,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    sweep: bool = False,
    out_dir: Optional[Path] = None,
    write_journal: bool = True,
    progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Run the backtest for each session mode (and optionally the parameter sweep); return the report text.

    Args:
        cfg: configuration (baseline parameters = the config values).
        m1: M1 history (UTC candles).
        news: news calendar.
        modes: session modes to compare.
        start / end: restrict decision instants (UTC).
        sweep: also run the ``backtest.sweep`` grid and one-factor comparisons.
        out_dir: where to write CSV files (``None`` = do not write).
        write_journal: with ``out_dir``, also write ``journal_<mode>/signals.csv`` and ``trades.csv``
            (every signal with all 10 checks, the bonus flag and the action) using the ``journal.*`` settings.
        progress: progress callback for the candidate scan.
    """
    journaling = out_dir is not None and write_journal
    candidates = collect_candidates(cfg, m1, news, start=start, end=end, progress=progress, keep_rejected=journaling)
    arrays = MarketArrays.from_frame(m1, cfg)
    israel = cfg.session.timezone
    lines: list[str] = []
    lines.append(
        f"BACKTEST {cfg.instrument.symbol}  data {m1.index[0]:%Y-%m-%d} .. {m1.index[-1]:%Y-%m-%d} UTC "
        f"({len(m1)} M1 candles) | initial balance {cfg.backtest.initial_balance:g} USD"
    )
    lines.append(
        f"Baseline: min R:R {cfg.take_profit.min_rr:g}, max SL {cfg.stop_loss.max_distance_pips:g} pips, "
        f"breakeven {'at ' + format(cfg.take_profit.breakeven.trigger_r, 'g') + 'R' if cfg.take_profit.breakeven.enabled else 'off'}, "
        f"directions {'/'.join(cfg.trading.allowed_directions)}, hours in {israel} time"
    )
    lines.append(
        f"Engulfing candles {candidates.engulfing_instants}, decision instants {candidates.evaluated}; "
        f"{len(candidates.candidates)} instants passed checks 1-6 and 10 with an unbroken trigger "
        f"(the remaining checks 7-9 are applied per variant)"
    )
    lines.append(
        "Pip value: "
        f"{cfg.broker.pip_value_fallback_usd_per_lot:g} USD per pip per lot (CSV-mode fallback); "
        f"spread from the CSV, else {cfg.csv_data.simulated_spread_pips:g} pips"
    )

    results: dict[str, BacktestResult] = {}
    for mode in modes:
        variant = variant_config(cfg, mode=mode)
        journal = None
        if journaling and out_dir is not None:
            journal = Journal.from_config(cfg, directory=out_dir / f"journal_{mode}", source=f"backtest:{mode}", sqlite=False)
            for name in (journal.signals_path, journal.trades_path):
                name.unlink(missing_ok=True)  # one run = one fresh journal (never append to an old run)
            journal.log_signal_dicts(list(candidates.rejected), action="rejected", reason="failed a check other than 7-9 (see check columns)")
        results[mode] = run_variant(variant, candidates, arrays, label=mode, params={"mode": mode}, journal=journal)

    lines += ["", "=== windows vs any_time (baseline parameters) ===", rpt.side_by_side(results, cfg)]
    for mode, result in results.items():
        lines += [
            "",
            f"=== mode {mode}: by entry window ===",
            rpt.by_window_table(result, cfg),
            "",
            f"=== mode {mode}: by hour of day ({israel}) ===",
            rpt.by_hour_table(result, cfg),
            "",
            f"funnel [{mode}]: {rpt.counters_text(result)}",
        ]

    points: list[SweepPoint] = []
    if sweep:
        tables = one_factor_tables(cfg, candidates, arrays, modes=modes)
        names = {"min_rr": "min R:R", "max_sl_pips": "max SL (pips)", "breakeven": "breakeven trigger"}
        for key, table in tables.items():
            lines += ["", f"=== sweep: {names[key]} (other parameters at baseline) ===", rpt.sweep_table(table, cfg)]
        points = run_sweep(cfg, candidates, arrays, modes=modes)
        lines += ["", f"=== sweep: best {cfg.backtest.top_rows} of {len(points)} combinations by average R ===", rpt.ranking_table(points, cfg)]

    lines += ["", _caveats(cfg, results, points)]
    if out_dir is not None:
        written = rpt.write_outputs(out_dir, results, points or None)
        lines.append("Wrote: " + ", ".join(p.name for p in written) + f" -> {out_dir}")
        if journaling:
            lines.append("Journals: " + ", ".join(f"journal_{m}/{{signals,trades}}.csv" for m in modes))
    return "\n".join(lines)


def _caveats(cfg: Config, results: dict[str, BacktestResult], points: list[SweepPoint]) -> str:
    minimum = cfg.backtest.min_trades_for_confidence
    notes = [
        "Notes:",
        f"- '*' / (low sample) = fewer than {minimum} trades: treat as noise, not evidence.",
        "- Picking the best of many sweep combinations on one data set overfits; confirm on data the sweep did not use.",
        "- Fills: bid candles + per-candle spread, stop-loss wins when SL and TP are both reachable in one candle,"
        " breakeven moves apply from the next candle, trades still open at the end of the data are excluded.",
        "- Decisions are taken every minute while an engulfing candle is a valid trigger; the first 10/10 instant with the"
        " trigger level still unbroken places the stop order (setups already broken before the M5 confirmation are missed).",
    ]
    low = [m for m, r in results.items() if len(r.trades) < minimum]
    if low:
        notes.append(f"- Baseline modes with a low sample: {', '.join(low)}.")
    return "\n".join(notes)
