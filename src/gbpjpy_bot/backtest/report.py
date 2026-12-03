"""Plain-text and CSV reports for backtest results."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from gbpjpy_bot.backtest.engine import BacktestResult, Trade, trades_to_frame
from gbpjpy_bot.backtest.metrics import Metrics, compute_metrics
from gbpjpy_bot.backtest.sweep import SweepPoint
from gbpjpy_bot.config import Config
from gbpjpy_bot.strategy.session import OUTSIDE_WINDOWS, window_labels

_METRIC_HEADERS = ["trades", "win%", "avg R", "total R", "exp USD/trade", "PF", "maxDD R", "maxDD %"]


def _num(value: float, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if math.isinf(value):
        return "inf"
    return f"{value:.{digits}f}"


def metric_cells(m: Metrics) -> list[str]:
    """Formatted metric values matching ``_METRIC_HEADERS``."""
    return [
        str(m.trades),
        _num(m.win_rate, 1),
        _num(m.avg_r),
        _num(m.total_r),
        _num(m.expectancy_usd),
        _num(m.profit_factor),
        _num(m.max_dd_r),
        _num(m.max_dd_pct, 1),
    ]


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Left-aligned first column, right-aligned others."""
    widths = [max(len(str(r[c])) for r in [list(headers)] + [list(x) for x in rows]) for c in range(len(headers))]
    def line(cells: Sequence[str]) -> str:
        parts = [str(cells[0]).ljust(widths[0])] + [str(c).rjust(w) for c, w in zip(cells[1:], widths[1:])]
        return "  ".join(parts)
    out = [line(headers), "  ".join("-" * w for w in widths)]
    out.extend(line(r) for r in rows)
    return "\n".join(out)


def _sample_flag(count: int, minimum: int) -> str:
    return " (low sample)" if count < minimum else ""


def side_by_side(results: dict[str, BacktestResult], cfg: Config) -> str:
    """``windows`` vs ``any_time`` (and any other labels) in one table."""
    rows = []
    for label, result in results.items():
        m = compute_metrics(result.trades, cfg.backtest.initial_balance)
        rows.append([label] + metric_cells(m))
    return format_table(["mode"] + _METRIC_HEADERS, rows)


def by_window_table(result: BacktestResult, cfg: Config) -> str:
    """Per entry window: trades, win rate, average R, expectancy, max drawdown."""
    labels = window_labels(cfg.session) + [OUTSIDE_WINDOWS]
    rows = []
    for label in labels:
        subset = [t for t in result.trades if t.window == label]
        if not subset and label == OUTSIDE_WINDOWS:
            continue
        m = compute_metrics(subset, cfg.backtest.initial_balance)
        rows.append([label] + metric_cells(m))
    return format_table(["window (Israel)"] + _METRIC_HEADERS, rows)


def by_hour_table(result: BacktestResult, cfg: Config) -> str:
    """Per Israel hour of the entry: only hours that have trades."""
    rows = []
    for hour in range(24):
        subset = [t for t in result.trades if t.hour_israel == hour]
        if not subset:
            continue
        m = compute_metrics(subset, cfg.backtest.initial_balance)
        rows.append([f"{hour:02d}:00"] + metric_cells(m))
    if not rows:
        return "(no trades)"
    return format_table(["hour (Israel)"] + _METRIC_HEADERS, rows)


def counters_text(result: BacktestResult) -> str:
    """Funnel counters and risk refusals on one or two lines."""
    c = result.counters
    text = (
        f"decisions {c.get('decisions', 0)}, checklist failed {c.get('checklist_failed', 0)}, "
        f"risk refused {c.get('risk_refused', 0)}, busy {c.get('busy', 0)}, "
        f"order not filled {c.get('unfilled', 0)}, trades {c.get('trades', 0)}"
    )
    if c.get("open_at_end"):
        text += f", open at end of data (excluded) {c['open_at_end']}"
    if result.refusals:
        text += "\n  risk refusals: " + "; ".join(f"{k} x{v}" for k, v in sorted(result.refusals.items()))
    return text


def sweep_table(points: Sequence[SweepPoint], cfg: Config, *, title: str = "") -> str:
    """Rows: mode, min R:R, max SL, breakeven + metrics."""
    rows = []
    for p in points:
        flag = "*" if p.metrics.trades < cfg.backtest.min_trades_for_confidence else ""
        rows.append([p.mode, f"{p.min_rr:g}", f"{p.max_sl_pips:g}", p.breakeven_label] + metric_cells(p.metrics)[:1] + [flag] + metric_cells(p.metrics)[1:])
    headers = ["mode", "min R:R", "max SL", "BE", "trades", "", *_METRIC_HEADERS[1:]]
    body = format_table(headers, rows)
    return (title + "\n" if title else "") + body


def ranking_table(points: Sequence[SweepPoint], cfg: Config) -> str:
    """Best combinations by average R per trade (among those with at least one trade)."""
    ranked = sorted(
        (p for p in points if p.metrics.trades > 0),
        key=lambda p: (p.metrics.avg_r, p.metrics.trades),
        reverse=True,
    )
    return sweep_table(ranked[: cfg.backtest.top_rows], cfg)


def sweep_frame(points: Sequence[SweepPoint]) -> pd.DataFrame:
    """Every sweep point as a CSV-ready DataFrame."""
    rows = []
    for p in points:
        m = p.metrics
        rows.append(
            {
                "mode": p.mode,
                "min_rr": p.min_rr,
                "max_sl_pips": p.max_sl_pips,
                "breakeven": p.breakeven_label,
                "trades": m.trades,
                "win_rate_pct": m.win_rate,
                "avg_r": m.avg_r,
                "total_r": m.total_r,
                "expectancy_usd": m.expectancy_usd,
                "net_usd": m.net_usd,
                "profit_factor": m.profit_factor,
                "max_dd_r": m.max_dd_r,
                "max_dd_pct": m.max_dd_pct,
            }
        )
    return pd.DataFrame(rows)


def write_outputs(
    out_dir: Path,
    results: dict[str, BacktestResult],
    sweep_points: Optional[Sequence[SweepPoint]] = None,
) -> list[Path]:
    """Write ``trades_<mode>.csv`` (and ``sweep.csv``) to ``out_dir``; returns the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for label, result in results.items():
        path = out_dir / f"trades_{label}.csv"
        trades_to_frame(result.trades).to_csv(path, index=False)
        written.append(path)
    if sweep_points:
        path = out_dir / "sweep.csv"
        sweep_frame(sweep_points).to_csv(path, index=False)
        written.append(path)
    return written


def trade_lines(trades: Sequence[Trade], limit: int = 20) -> str:
    """First ``limit`` trades, one per line."""
    lines = [
        f"#{t.number:<3} {t.direction:<5} {t.entry_time:%Y-%m-%d %H:%M}Z entry {t.entry:.3f} sl {t.sl:.3f} tp {t.tp:.3f} "
        f"-> {t.outcome:<4} {t.pnl_pips:+6.1f} pips {t.r_multiple:+5.2f}R lot {t.lot}"
        for t in trades[:limit]
    ]
    if len(trades) > limit:
        lines.append(f"... {len(trades) - limit} more (see the CSV)")
    return "\n".join(lines)
