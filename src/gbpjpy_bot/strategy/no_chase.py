"""No-chase rule.

An entry within ``min_distance_from_extreme_pips`` of the last M5 impulse
extreme is a *chase* unless price pulled back at least
``min_pullback_pct_of_impulse`` percent of the impulse first.
"""

from __future__ import annotations

from dataclasses import dataclass

from gbpjpy_bot.config import NoChaseCfg
from gbpjpy_bot.models import Direction
from gbpjpy_bot.strategy.structure import Structure
from gbpjpy_bot.timeutils import PIP_TOLERANCE


@dataclass(frozen=True)
class ChaseResult:
    """Outcome of the no-chase test (``is_chase`` ``True`` means the entry must be refused)."""

    is_chase: bool
    reason: str


def evaluate_chase(
    structure: Structure,
    entry_price: float,
    direction: Direction,
    cfg: NoChaseCfg,
    *,
    pip_size: float,
) -> ChaseResult:
    """Decide whether entering at ``entry_price`` would be chasing the impulse.

    Args:
        structure: impulse/pullback structure on the impulse timeframe.
        entry_price: planned entry price.
        direction: trade direction.
        cfg: ``no_chase_rule`` settings.
        pip_size: price value of one pip.
    """
    if not cfg.enabled:
        return ChaseResult(False, "no-chase rule disabled")
    if not structure.valid:
        return ChaseResult(False, f"no impulse to chase ({structure.reason})")

    if direction == "long":
        distance = (structure.extreme_price - entry_price) / pip_size
    else:
        distance = (entry_price - structure.extreme_price) / pip_size

    if distance + PIP_TOLERANCE >= cfg.min_distance_from_extreme_pips:
        return ChaseResult(
            False,
            f"entry {distance:.1f} pips from the impulse extreme {structure.extreme_price:.3f} "
            f"(>= {cfg.min_distance_from_extreme_pips:g})",
        )
    if structure.pullback_pct + PIP_TOLERANCE >= cfg.min_pullback_pct_of_impulse:
        return ChaseResult(
            False,
            f"entry {distance:.1f} pips from the extreme but pullback was {structure.pullback_pct:.0f}% "
            f"of the impulse (>= {cfg.min_pullback_pct_of_impulse:g}%)",
        )
    return ChaseResult(
        True,
        f"chase: entry {distance:.1f} pips from the impulse extreme {structure.extreme_price:.3f} "
        f"(< {cfg.min_distance_from_extreme_pips:g}) and pullback only {structure.pullback_pct:.0f}% "
        f"(< {cfg.min_pullback_pct_of_impulse:g}%)",
    )
