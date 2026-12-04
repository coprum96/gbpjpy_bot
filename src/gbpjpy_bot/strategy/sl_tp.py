"""Stop-loss, take-profit and risk:reward for a planned entry.

* **SL** = beyond the pullback extreme (the invalidation swing) by
  ``buffer_pips`` plus (optionally) the current spread.
* **TP** by ``take_profit.mode``: ``next_zone_edge`` = the nearest opposing PSY/POC zone edge ahead of the entry
  (``target_source`` / ``zone_edge``); ``next_zone_far`` = the same for the zone after the nearest one; ``fixed_r`` =
  ``fixed_r`` x the stop distance (independent of zones).
* **R:R** = TP distance / SL distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from gbpjpy_bot.config import StopLossCfg, TakeProfitCfg
from gbpjpy_bot.models import Direction
from gbpjpy_bot.strategy.structure import Structure
from gbpjpy_bot.strategy.zones import Zone


@dataclass(frozen=True)
class TradePlan:
    """Planned trade levels.

    Attributes:
        direction: trade direction.
        entry: entry price (trigger extreme, or last close if ``entry_is_estimate``).
        entry_is_estimate: ``True`` when no M1 trigger exists yet.
        sl: stop-loss price, or ``None`` if it cannot be placed.
        sl_pips: distance entry -> SL, or ``None``.
        sl_reason: explanation for the SL.
        tp: take-profit price, or ``None`` if no zone lies ahead.
        tp_pips: distance entry -> TP, or ``None``.
        tp_zone: zone the TP is taken from.
        tp_reason: explanation for the TP.
        rr: reward / risk, or ``None``.
        spread_pips: spread used.
    """

    direction: Direction
    entry: float
    entry_is_estimate: bool
    sl: Optional[float]
    sl_pips: Optional[float]
    sl_reason: str
    tp: Optional[float]
    tp_pips: Optional[float]
    tp_zone: Optional[Zone]
    tp_reason: str
    rr: Optional[float]
    spread_pips: float


def build_plan(
    direction: Direction,
    entry: float,
    *,
    entry_is_estimate: bool,
    structure: Optional[Structure],
    spread_pips: float,
    zones: Sequence[Zone],
    sl_cfg: StopLossCfg,
    tp_cfg: TakeProfitCfg,
    pip_size: float,
) -> TradePlan:
    """Compute SL, TP and R:R for ``entry``.

    Args:
        direction: trade direction.
        entry: entry price.
        entry_is_estimate: whether ``entry`` is only an estimate.
        structure: impulse/pullback structure giving the invalidation swing.
        spread_pips: current spread in pips.
        zones: all known PSY/POC zones (filtered by ``tp_cfg.target_source``).
        sl_cfg: ``stop_loss`` settings.
        tp_cfg: ``take_profit`` settings.
        pip_size: price value of one pip.
    """
    sl: Optional[float] = None
    sl_pips: Optional[float] = None
    if structure is None or not structure.valid or structure.pullback_time is None:
        sl_reason = "no pullback swing to place the stop beyond"
    else:
        padding_pips = sl_cfg.buffer_pips + (spread_pips if sl_cfg.add_current_spread else 0.0)
        padding = padding_pips * pip_size
        if direction == "long":
            sl = structure.pullback_price - padding
            sl_pips = (entry - sl) / pip_size
        else:
            sl = structure.pullback_price + padding
            sl_pips = (sl - entry) / pip_size
        if sl_pips <= 0:
            sl_reason = f"entry {entry:.3f} is beyond the invalidation level {sl:.3f}"
            sl, sl_pips = None, None
        else:
            sl_reason = (
                f"SL {sl:.3f} = swing {structure.pullback_price:.3f} "
                f"{'-' if direction == 'long' else '+'} {padding_pips:.1f} pips "
                f"(buffer {sl_cfg.buffer_pips:g} + spread {spread_pips if sl_cfg.add_current_spread else 0.0:.1f}); "
                f"distance {sl_pips:.1f} pips"
            )

    tp: Optional[float]
    tp_zone: Optional[Zone] = None
    tp_pips: Optional[float] = None
    rr: Optional[float] = None
    if tp_cfg.mode == "fixed_r":
        if sl_pips is None:
            tp, tp_reason = None, f"fixed {tp_cfg.fixed_r:g}R target needs a stop distance: {sl_reason}"
        else:
            tp_pips = tp_cfg.fixed_r * sl_pips
            tp = entry + tp_pips * pip_size if direction == "long" else entry - tp_pips * pip_size
            tp_reason = f"TP {tp:.3f} = fixed {tp_cfg.fixed_r:g}R ({tp_cfg.fixed_r:g} x {sl_pips:.1f} pips); distance {tp_pips:.1f} pips"
    else:
        skip = 1 if tp_cfg.mode == "next_zone_far" else 0
        tp, tp_zone = _next_target(direction, entry, zones, tp_cfg, skip=skip)
        sources = "/".join(tp_cfg.target_source)
        if tp is None:
            tp_reason = f"no {sources} zone ahead of the entry" if not skip else f"no second {sources} zone ahead of the entry"
        else:
            tp_pips = abs(tp - entry) / pip_size
            second = "second zone ahead, " if skip else ""
            tp_reason = f"TP {tp:.3f} = {tp_cfg.zone_edge} edge of {second}{tp_zone.label if tp_zone else '?'}; distance {tp_pips:.1f} pips"
    if tp is not None and sl_pips:
        rr = (tp_pips or 0.0) / sl_pips

    return TradePlan(
        direction=direction,
        entry=entry,
        entry_is_estimate=entry_is_estimate,
        sl=sl,
        sl_pips=sl_pips,
        sl_reason=sl_reason,
        tp=tp,
        tp_pips=tp_pips,
        tp_zone=tp_zone,
        tp_reason=tp_reason,
        rr=rr,
        spread_pips=spread_pips,
    )


def _next_target(
    direction: Direction, entry: float, zones: Sequence[Zone], cfg: TakeProfitCfg, *, skip: int = 0
) -> tuple[Optional[float], Optional[Zone]]:
    """Zone edge strictly ahead of ``entry`` among the allowed sources: the nearest (``skip=0``) or the one after it."""
    ahead: list[tuple[float, Zone]] = []
    for zone in zones:
        if zone.source not in cfg.target_source:
            continue
        price = zone.tp_edge(direction, cfg.zone_edge)
        if (price > entry) if direction == "long" else (price < entry):
            ahead.append((price, zone))
    ahead.sort(key=lambda item: item[0] if direction == "long" else -item[0])
    if len(ahead) <= skip:
        return None, None
    return ahead[skip]
