"""Performance metrics for lists of simulated trades."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from gbpjpy_bot.backtest.engine import Trade

_PCT = 100.0


@dataclass(frozen=True)
class Metrics:
    """Summary of a set of trades.

    Attributes:
        trades: number of trades.
        wins / losses / breakevens: outcome counts.
        win_rate: wins / trades (breakevens count as non-wins), in percent.
        avg_r: mean R multiple per trade.
        total_r: sum of R multiples.
        expectancy_usd: mean profit per trade in USD (net of commission).
        net_usd: total profit in USD.
        profit_factor: gross profit / gross loss (``inf`` without losses, ``nan`` without trades).
        max_dd_r: largest peak-to-trough fall of the cumulative R curve.
        max_dd_pct: largest peak-to-trough fall of the equity curve, in percent of the peak.
    """

    trades: int
    wins: int
    losses: int
    breakevens: int
    win_rate: float
    avg_r: float
    total_r: float
    expectancy_usd: float
    net_usd: float
    profit_factor: float
    max_dd_r: float
    max_dd_pct: float


def max_drawdown(curve: Sequence[float]) -> float:
    """Largest peak-to-trough fall of ``curve`` (peak includes the starting value)."""
    if not len(curve):
        return 0.0
    values = np.asarray(curve, dtype="float64")
    peaks = np.maximum.accumulate(values)
    return float((peaks - values).max())


def compute_metrics(trades: Iterable[Trade], initial_balance: float) -> Metrics:
    """Compute :class:`Metrics`; trades are ordered by exit time as given."""
    rows = list(trades)
    count = len(rows)
    if count == 0:
        return Metrics(0, 0, 0, 0, math.nan, math.nan, 0.0, math.nan, 0.0, math.nan, 0.0, 0.0)
    wins = sum(1 for t in rows if t.outcome == "win")
    losses = sum(1 for t in rows if t.outcome == "loss")
    breakevens = count - wins - losses
    r_values = np.array([t.r_multiple for t in rows])
    usd = np.array([t.pnl_usd for t in rows])
    gross_win = float(usd[usd > 0].sum())
    gross_loss = float(-usd[usd < 0].sum())
    profit_factor = math.inf if gross_loss == 0 and gross_win > 0 else (gross_win / gross_loss if gross_loss else math.nan)
    r_curve = np.concatenate([[0.0], np.cumsum(r_values)])
    equity = initial_balance + np.concatenate([[0.0], np.cumsum(usd)])
    peaks = np.maximum.accumulate(equity)
    dd_pct = float(((peaks - equity) / peaks).max() * _PCT)
    return Metrics(
        trades=count,
        wins=wins,
        losses=losses,
        breakevens=breakevens,
        win_rate=wins / count * _PCT,
        avg_r=float(r_values.mean()),
        total_r=float(r_values.sum()),
        expectancy_usd=float(usd.mean()),
        net_usd=float(usd.sum()),
        profit_factor=profit_factor,
        max_dd_r=max_drawdown(r_curve),
        max_dd_pct=dd_pct,
    )


def longest_losing_streak(r_values: Sequence[float]) -> int:
    """Longest run of consecutive trades with a negative R (a breakeven exit with R >= 0 ends the run)."""
    longest = current = 0
    for r in r_values:
        current = current + 1 if r < 0 else 0
        longest = max(longest, current)
    return longest


def mean_confidence_interval(r_values: Sequence[float], z: float) -> tuple[float, float]:
    """Normal-approximation interval ``mean +/- z * std / sqrt(n)`` of the average R.

    Returns ``(nan, nan)`` for fewer than 2 trades.  It tells how well the average is pinned down by the sample;
    it is not a forecast.
    """
    values = np.asarray(r_values, dtype="float64")
    if len(values) < 2:
        return math.nan, math.nan
    half = z * float(values.std(ddof=1)) / math.sqrt(len(values))
    mean = float(values.mean())
    return mean - half, mean + half


@dataclass(frozen=True)
class RStats:
    """The numbers the window study reports for a set of trades (in R, net of whatever costs the run included)."""

    trades: int
    win_rate: float
    avg_r: float
    total_r: float
    max_dd_r: float
    losing_streak: int
    ci_low: float
    ci_high: float


def r_stats(trades: Iterable[Trade], z: float) -> RStats:
    """Compute :class:`RStats` for trades ordered by exit time."""
    rows = list(trades)
    if not rows:
        return RStats(0, math.nan, math.nan, 0.0, 0.0, 0, math.nan, math.nan)
    r_values = [t.r_multiple for t in rows]
    curve = np.concatenate([[0.0], np.cumsum(r_values)])
    low, high = mean_confidence_interval(r_values, z)
    return RStats(
        trades=len(rows),
        win_rate=sum(1 for t in rows if t.outcome == "win") / len(rows) * _PCT,
        avg_r=float(np.mean(r_values)),
        total_r=float(np.sum(r_values)),
        max_dd_r=max_drawdown(curve),
        losing_streak=longest_losing_streak(r_values),
        ci_low=low,
        ci_high=high,
    )
