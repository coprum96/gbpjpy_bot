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
    # Prefer the registered ``close`` row over ``force_close`` for the same ticket.
    # Rows with an empty/missing ticket are kept individually (never merged together).
    if "ticket" in closes.columns:
        ticket_key = closes["ticket"].fillna("").astype(str).str.strip()
        ranked = closes.assign(
            _ticket_key=ticket_key,
            _pref=closes["event"].map({"close": 1, "force_close": 0}).fillna(0),
        )
        with_ticket = ranked.loc[ranked["_ticket_key"] != ""].sort_values("_pref").drop_duplicates(
            subset=["_ticket_key"], keep="last"
        )
        no_ticket = ranked.loc[ranked["_ticket_key"] == ""]
        closes = pd.concat([with_ticket, no_ticket], ignore_index=True).drop(columns=["_ticket_key", "_pref"])
    return closes


def _close_stats(closes: pd.DataFrame) -> tuple[int, float, float, float, float]:
    """Return ``(n, win_rate_pct, avg_r, total_r, max_drawdown_r)``."""
    if closes.empty:
        return 0, float("nan"), float("nan"), 0.0, 0.0
    rs = closes["r_multiple"].dropna()
    n = int(len(rs))
    if n == 0:
        return 0, float("nan"), float("nan"), 0.0, 0.0
    wins = int((rs > 0).sum())
    avg_r = float(rs.mean())
    total_r = float(rs.sum())
    equity = rs.cumsum()
    peak = equity.cummax()
    drawdown = equity - peak
    max_dd = float(drawdown.min()) if len(drawdown) else 0.0
    win_rate = 100.0 * wins / n
    return n, win_rate, avg_r, total_r, max_dd


def filter_weekly_closes(closes: pd.DataFrame, *, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Keep closes whose Israel timestamp falls in the last 7 calendar days."""
    if closes.empty or "timestamp_israel" not in closes.columns:
        return closes.iloc[0:0].copy() if not closes.empty else closes.copy()
    end = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    start = end - pd.Timedelta(days=7)
    stamps = pd.to_datetime(closes["timestamp_israel"], utc=True, errors="coerce")
    mask = (stamps >= start) & (stamps <= end)
    return closes.loc[mask].copy()


def write_equity_curve_png(closes: pd.DataFrame, path: Path) -> Path | None:
    """Write cumulative-R equity curve PNG. Returns path or None if matplotlib is unavailable / empty."""
    if closes.empty:
        return None
    rs = closes["r_multiple"].dropna()
    if rs.empty:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    equity = rs.cumsum()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(equity) + 1), equity.to_numpy(), color="#1f4e79", linewidth=1.8)
    ax.axhline(0.0, color="#888888", linewidth=0.8)
    ax.set_title("demo-run equity (cumulative R)")
    ax.set_xlabel("trade #")
    ax.set_ylabel("cumulative R")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def format_demo_report(
    cfg: Config,
    trades_csv: Path | None = None,
    *,
    weekly: bool = False,
    equity_path: Path | None = None,
    now: pd.Timestamp | None = None,
) -> str:
    demo = cfg.demo_run
    path = trades_csv or cfg.resolve_path(demo.trades_csv)
    closes = load_demo_closes(path)
    period_label = "demo-run (since start)"
    if weekly:
        closes = filter_weekly_closes(closes, now=now)
        period_label = "demo-run (last 7 days)"

    n, win_rate, avg_r, total_r, max_dd = _close_stats(closes)
    paper_n = 0
    if not closes.empty and "dry_run" in closes.columns:
        dry_col = closes["dry_run"].fillna("").astype(str).str.strip()
        paper_n = int(dry_col.isin(("1", "True", "true")).sum())

    png = equity_path or cfg.resolve_path(demo.equity_curve_file)
    written = write_equity_curve_png(closes, png) if weekly or equity_path is not None else None
    if weekly and written is None and n > 0:
        written = write_equity_curve_png(closes, png)

    def fmt_r(value: float) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "-"
        return f"{value:+.3f}"

    def fmt_pct(value: float) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "-"
        return f"{value:.1f}"

    title = "DEMO-RUN WEEKLY REPORT" if weekly else "DEMO-RUN REPORT"
    lines = [
        f"{title} (live DEMO + dry-run paper closes vs frozen hold-out reference)",
        f"log: {path}",
        "",
        f"{'period':<28}  {'trades':>7}  {'win%':>7}  {'avg R':>8}  {'total R':>8}  {'max DD R':>9}",
        f"{'-'*28}  {'-'*7}  {'-'*7}  {'-'*8}  {'-'*8}  {'-'*9}",
        (
            f"{period_label:<28}  {n:>7}  {fmt_pct(win_rate):>7}  {fmt_r(avg_r):>8}  "
            f"{fmt_r(total_r):>8}  {fmt_r(max_dd):>9}"
        ),
        (
            f"{'hold-out reference':<28}  {demo.holdout_trades:>7}  "
            f"{demo.holdout_win_rate_pct:>7.1f}  {demo.holdout_avg_r:>+8.3f}  {'n/a':>8}  {'n/a':>9}"
        ),
        "",
        "Hold-out numbers are the frozen reference (200 trades, avg +0.039R, win 45%); they are not retuned here.",
        "DEMO guard unchanged; this report never places orders.",
    ]
    if paper_n:
        lines.append(f"dry-run / paper closes included: {paper_n} of {n}")
    if weekly or written is not None:
        lines.append(f"equity curve: {written if written is not None else png} (missing if no closes / matplotlib)")
    return "\n".join(lines)


__all__ = [
    "filter_weekly_closes",
    "format_demo_report",
    "load_demo_closes",
    "write_equity_curve_png",
]
