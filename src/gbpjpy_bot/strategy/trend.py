"""Trend reading (TrendFlow) from swing structure, and the H1/M15 agreement rule.

* **Structure**: with confirmed pivots (``trend.pivot_bars_each_side`` bars each
  side), higher high + higher low = up; lower high + lower low = down.
* **Ambiguous structure** and ``h1_close_decides_when_ambiguous``: the last
  closed candle's close decides - above the last swing high = up, below the
  last swing low = down, otherwise undefined.
* **Weakness**: after an impulse into a swing high, a *lower high* is weakness
  for longs (mirror: *higher low* for shorts).  Weakness stops counting once a
  later candle on the same timeframe closes beyond that lower high - i.e. the
  structure has been repaired.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import pandas as pd

from gbpjpy_bot.config import TrendCfg
from gbpjpy_bot.indicators.swings import find_pivots, pivots_of_kind
from gbpjpy_bot.models import CheckResult, Direction, opposite


@dataclass(frozen=True)
class TrendReading:
    """Trend of one timeframe.

    Attributes:
        direction: ``"long"`` (up-trend), ``"short"`` (down-trend) or ``None`` (undefined).
        method: ``"structure"``, ``"close"`` or ``"none"``.
        reason: explanation with the prices involved.
    """

    direction: Optional[Direction]
    method: str
    reason: str


@dataclass(frozen=True)
class Weakness:
    """Result of the lower-high / higher-low test on one timeframe."""

    active: bool
    timeframe: str
    reason: str


def read_trend(
    frame: pd.DataFrame, pivot_bars: int, *, close_decides_when_ambiguous: bool
) -> TrendReading:
    """Read the trend of ``frame`` (closed candles only).

    Args:
        frame: candle frame of one timeframe.
        pivot_bars: bars required on each side of a swing.
        close_decides_when_ambiguous: use the last close vs the last swings when
            the structure is neither HH+HL nor LH+LL.
    """
    pivots = find_pivots(frame, pivot_bars)
    highs = pivots_of_kind(pivots, "high")
    lows = pivots_of_kind(pivots, "low")

    if len(highs) >= 2 and len(lows) >= 2:
        h0, h1 = highs[-2].price, highs[-1].price
        l0, l1 = lows[-2].price, lows[-1].price
        if h1 > h0 and l1 > l0:
            return TrendReading(
                "long", "structure", f"HH+HL (highs {h0:.3f}->{h1:.3f}, lows {l0:.3f}->{l1:.3f})"
            )
        if h1 < h0 and l1 < l0:
            return TrendReading(
                "short", "structure", f"LH+LL (highs {h0:.3f}->{h1:.3f}, lows {l0:.3f}->{l1:.3f})"
            )

    if close_decides_when_ambiguous and highs and lows:
        close = float(frame["close"].iloc[-1])
        if close > highs[-1].price:
            return TrendReading(
                "long", "close", f"structure ambiguous; close {close:.3f} > last swing high {highs[-1].price:.3f}"
            )
        if close < lows[-1].price:
            return TrendReading(
                "short", "close", f"structure ambiguous; close {close:.3f} < last swing low {lows[-1].price:.3f}"
            )
        return TrendReading(
            None,
            "none",
            f"structure ambiguous; close {close:.3f} inside swing range "
            f"{lows[-1].price:.3f}-{highs[-1].price:.3f}",
        )
    return TrendReading(None, "none", f"no clear structure ({len(highs)} swing highs, {len(lows)} swing lows)")


def detect_weakness(
    frame: pd.DataFrame,
    timeframe: str,
    direction: Direction,
    *,
    pivot_bars: int,
    min_impulse_pips: float,
    pip_size: float,
) -> Weakness:
    """Detect an unrepaired lower high (long) / higher low (short) after an impulse.

    Args:
        frame: closed candles of ``timeframe``.
        timeframe: label used in the reason text.
        direction: the trade / trend direction being tested.
        pivot_bars: bars each side for swings.
        min_impulse_pips: smallest impulse into the previous swing that counts.
        pip_size: price value of one pip.
    """
    pivots = find_pivots(frame, pivot_bars)
    same_kind = "high" if direction == "long" else "low"
    other_kind = "low" if direction == "long" else "high"
    swings = pivots_of_kind(pivots, same_kind)
    if len(swings) < 2:
        return Weakness(False, timeframe, f"{timeframe}: fewer than 2 swing {same_kind}s")
    previous, latest = swings[-2], swings[-1]

    weaker = latest.price < previous.price if direction == "long" else latest.price > previous.price
    if not weaker:
        return Weakness(False, timeframe, f"{timeframe}: no {'lower high' if direction == 'long' else 'higher low'}")

    origins = [p for p in pivots_of_kind(pivots, other_kind) if p.position < previous.position]
    if not origins:
        return Weakness(False, timeframe, f"{timeframe}: no impulse origin before the earlier swing")
    impulse_pips = abs(previous.price - origins[-1].price) / pip_size
    if impulse_pips < min_impulse_pips:
        return Weakness(
            False, timeframe, f"{timeframe}: impulse {impulse_pips:.1f} pips < {min_impulse_pips:g}"
        )

    after = frame["close"].iloc[latest.position + 1 :]
    repaired = bool(
        (after > latest.price).any() if direction == "long" else (after < latest.price).any()
    )
    label = "lower high" if direction == "long" else "higher low"
    if repaired:
        return Weakness(
            False, timeframe, f"{timeframe}: {label} {latest.price:.3f} already repaired by a close beyond it"
        )
    return Weakness(
        True,
        timeframe,
        f"{timeframe}: {label} {latest.price:.3f} vs {previous.price:.3f} after a {impulse_pips:.0f}-pip impulse",
    )


def evaluate_agreement(
    direction: Optional[Direction],
    h1: TrendReading,
    m15: TrendReading,
    weaknesses: Sequence[Weakness],
    cfg: TrendCfg,
) -> CheckResult:
    """Apply the "M15 agrees with H1 / does not contradict the H1 close" rule.

    Order of tests: H1 defined and equal to the trade direction -> weakness ->
    M15 agrees -> (non-strict mode) M15 does not contradict.
    """
    if direction is None or h1.direction is None:
        return CheckResult(False, "no H1 direction to compare M15 with")
    if h1.direction != direction:
        return CheckResult(False, f"H1 trend is {h1.direction}, trade direction is {direction}")

    if cfg.weakness.enabled and cfg.weakness.weakness_blocks_entry:
        active = [w for w in weaknesses if w.active]
        if active:
            return CheckResult(False, "weakness against the trade: " + "; ".join(w.reason for w in active))

    if m15.direction == direction:
        return CheckResult(True, f"M15 {m15.direction} agrees with H1 ({m15.reason})")
    if cfg.agreement_mode == "strict_agree":
        shown = m15.direction or "undefined"
        return CheckResult(False, f"strict mode: M15 is {shown}, H1 is {direction}")

    contradicts = m15.direction == opposite(direction)
    if contradicts and cfg.m15_must_not_contradict_h1:
        return CheckResult(False, f"M15 {m15.direction} contradicts the H1 {direction} ({m15.reason})")
    shown = m15.direction or "undefined"
    return CheckResult(True, f"H1 {direction} decides; M15 {shown} does not contradict")
