"""Summarise ``logs/demo_trades.csv`` next to the frozen hold-out reference numbers."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from gbpjpy_bot.config import Config


def _safe_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def load_demo_closes(trades_csv: Path) -> pd.DataFrame:
    if not trades_csv.is_file():
        return pd.DataFrame(columns=["r_multiple", "event"])
    frame = pd.read_csv(trades_csv)
    if frame.empty or "event" not in frame.columns:
        return pd.DataFrame(columns=["r_multiple", "event"])
    # Count registered closes (incl. London force-flat, which also writes event=close).
    closes = frame.loc[frame["event"].isin(("close", "force_close"))].copy()
    if closes.empty:
        return closes
    closes["r_multiple"] = _safe_float(closes["r_multiple"])
    # Prefer the registered close row when both force_close and close exist for the same ticket.
    if "ticket" in closes.columns:
        closes = closes.sort_values("event").drop_duplicates(subset=["ticket"], keep="last")
    return closes


def format_demo_report(cfg: Config, trades_csv: Path | None = None) -> str:
    demo = cfg.demo_run
    path = trades_csv or cfg.resolve_path(demo.trades_csv)
    closes = load_demo_closes(path)
    n = int(len(closes))
    if n == 0:
        avg_r = float("nan")
        total_r = 0.0
        win_rate = float("nan")
    else:
        rs = closes["r_multiple"].dropna()
        n = int(len(rs))
        wins = int((rs > 0).sum())
        avg_r = float(rs.mean()) if n else float("nan")
        total_r = float(rs.sum()) if n else 0.0
        win_rate = 100.0 * wins / n if n else float("nan")

    def fmt_r(value: float) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "-"
        return f"{value:+.3f}"

    def fmt_pct(value: float) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "-"
        return f"{value:.1f}"

    lines = [
        "DEMO-RUN REPORT (live DEMO closes vs frozen hold-out reference)",
        f"log: {path}",
        "",
        f"{'period':<28}  {'trades':>7}  {'win%':>7}  {'avg R':>8}  {'total R':>8}",
        f"{'-'*28}  {'-'*7}  {'-'*7}  {'-'*8}  {'-'*8}",
        f"{'demo-run (since start)':<28}  {n:>7}  {fmt_pct(win_rate):>7}  {fmt_r(avg_r):>8}  {fmt_r(total_r):>8}",
        (
            f"{'hold-out reference':<28}  {demo.holdout_trades:>7}  "
            f"{demo.holdout_win_rate_pct:>7.1f}  {demo.holdout_avg_r:>+8.3f}  {'n/a':>8}"
        ),
        "",
        "Hold-out numbers are the frozen reference (200 trades, avg +0.039R, win 45%); they are not retuned here.",
        "DEMO guard unchanged; this report never places orders.",
    ]
    return "\n".join(lines)


__all__ = ["format_demo_report", "load_demo_closes"]
