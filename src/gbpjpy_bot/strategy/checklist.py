"""The 10-point entry checklist.

Every item is a separate function ``check_NN_*(ctx) -> CheckResult(passed, reason)``.
:func:`evaluate_checklist` runs all ten (never short-circuits), logs each result
and returns a :class:`ChecklistReport`.  An entry requires every item to pass;
the liquidity sweep is only a bonus flag in the report.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

from gbpjpy_bot.models import CheckResult
from gbpjpy_bot.strategy.context import SetupContext
from gbpjpy_bot.strategy.news import check_news_blackout
from gbpjpy_bot.strategy.session import check_session
from gbpjpy_bot.strategy.sl_tp import TradePlan
from gbpjpy_bot.strategy.trend import evaluate_agreement
from gbpjpy_bot.timeutils import PIP_TOLERANCE

logger = logging.getLogger("gbpjpy_bot.checklist")

CheckFunction = Callable[[SetupContext], CheckResult]

_NO_DIRECTION = "no trade direction (H1 trend undefined)"


# --------------------------------------------------------------------------- the ten checks
def check_01_h1_trend(ctx: SetupContext) -> CheckResult:
    """1. H1 trend direction is defined."""
    if ctx.h1.direction is None:
        return CheckResult(False, f"H1 trend undefined: {ctx.h1.reason}")
    allowed = ctx.cfg.trading.allowed_directions
    if ctx.h1.direction not in allowed:
        return CheckResult(False, f"H1 trend {ctx.h1.direction} is not in trading.allowed_directions {allowed}")
    return CheckResult(True, f"H1 trend {ctx.h1.direction} via {ctx.h1.method}: {ctx.h1.reason}")


def check_02_m15_agrees(ctx: SetupContext) -> CheckResult:
    """2. M15 agrees with H1 (or does not contradict the H1 close); no unrepaired weakness."""
    return evaluate_agreement(ctx.direction, ctx.h1, ctx.m15, ctx.weaknesses, ctx.cfg.trend)


def check_03_at_zone(ctx: SetupContext) -> CheckResult:
    """3. Price is at a PSY zone or POC (touched during the current pullback)."""
    if ctx.direction is None:
        return CheckResult(False, _NO_DIRECTION)
    if ctx.structure is None or not ctx.structure.valid:
        return CheckResult(False, f"no impulse/pullback structure: {_structure_reason(ctx)}")
    if ctx.structure.pullback_time is None:
        return CheckResult(False, "no pullback after the last impulse yet")
    if ctx.entry_zone is None:
        return CheckResult(
            False,
            f"pullback to {ctx.structure.pullback_price:.3f} did not touch any PSY/POC zone",
        )
    zone = ctx.entry_zone.zone
    return CheckResult(
        True,
        f"{zone.label} [{zone.low:.3f}-{zone.high:.3f}] first touched {ctx.entry_zone.first_touch_time:%H:%M} UTC",
    )


def check_04_zone_not_worked_off(ctx: SetupContext) -> CheckResult:
    """4. The zone has not been worked off yet (this is its first reaction)."""
    if ctx.entry_zone is None:
        return CheckResult(False, "no zone touched, nothing to evaluate")
    zone = ctx.entry_zone.zone
    if ctx.worked_off_at is not None:
        return CheckResult(
            False, f"{zone.label} already worked off at {ctx.worked_off_at:%Y-%m-%d %H:%M} UTC (earlier touch + M5 close back)"
        )
    return CheckResult(True, f"{zone.label} untouched before this pullback")


def check_05_m5_confirmation(ctx: SetupContext) -> CheckResult:
    """5. M5 confirmation: an M5 close beyond the last M5 swing after the pullback."""
    if ctx.direction is None or ctx.m5_confirmation is None:
        return CheckResult(False, _NO_DIRECTION)
    return CheckResult(ctx.m5_confirmation.found, ctx.m5_confirmation.reason)


def check_06_m1_trigger(ctx: SetupContext) -> CheckResult:
    """6. M1 engulfing trigger present (valid for ``valid_candles`` candles)."""
    if ctx.direction is None or ctx.trigger is None:
        return CheckResult(False, _NO_DIRECTION)
    return CheckResult(ctx.trigger.found, ctx.trigger.reason)


def check_07_sl_distance(ctx: SetupContext) -> CheckResult:
    """7. SL distance <= ``stop_loss.max_distance_pips``."""
    plan = ctx.plan
    if ctx.direction is None or plan is None:
        return CheckResult(False, _NO_DIRECTION)
    if plan.sl_pips is None:
        return CheckResult(False, plan.sl_reason)
    limit = ctx.cfg.stop_loss.max_distance_pips
    note = _estimate_note(plan)
    if plan.sl_pips <= limit + PIP_TOLERANCE:
        return CheckResult(True, f"SL {plan.sl_pips:.1f} <= {limit:g} pips{note}. {plan.sl_reason}")
    return CheckResult(False, f"SL {plan.sl_pips:.1f} > {limit:g} pips{note}. {plan.sl_reason}")


def check_08_risk_reward(ctx: SetupContext) -> CheckResult:
    """8. R:R >= ``take_profit.min_rr`` (target = next opposing PSY/POC zone edge)."""
    plan = ctx.plan
    if ctx.direction is None or plan is None:
        return CheckResult(False, _NO_DIRECTION)
    if plan.tp is None:
        return CheckResult(False, plan.tp_reason)
    if plan.rr is None:
        return CheckResult(False, f"R:R unavailable: {plan.sl_reason}")
    minimum = ctx.cfg.take_profit.min_rr
    note = _estimate_note(plan)
    verdict = plan.rr + PIP_TOLERANCE >= minimum
    return CheckResult(
        verdict,
        f"R:R {plan.rr:.2f} {'>=' if verdict else '<'} {minimum:g}{note}. {plan.tp_reason}",
    )


def check_09_spread_and_session(ctx: SetupContext) -> CheckResult:
    """9. Spread <= ``spread.max_pips`` and inside the entry session window."""
    limit = ctx.cfg.spread.max_pips
    spread_ok = ctx.spread_pips <= limit + PIP_TOLERANCE
    session = check_session(ctx.as_of, ctx.cfg.session)
    spread_text = f"spread {ctx.spread_pips:.1f} {'<=' if spread_ok else '>'} {limit:g} pips"
    return CheckResult(spread_ok and session.passed, f"{spread_text}; {session.reason}")


def check_10_news_and_chase(ctx: SetupContext) -> CheckResult:
    """10. Not in a news blackout and not a chase entry."""
    news = check_news_blackout(ctx.as_of, ctx.news, ctx.cfg.news_blackout)
    if ctx.chase is None:
        return CheckResult(False, f"{news.reason}; chase test unavailable ({_NO_DIRECTION})")
    chase_ok = not ctx.chase.is_chase
    return CheckResult(news.passed and chase_ok, f"{news.reason}; {ctx.chase.reason}")


def _estimate_note(plan: TradePlan) -> str:
    return " (entry estimated from the last close: no M1 trigger yet)" if plan.entry_is_estimate else ""


def _structure_reason(ctx: SetupContext) -> str:
    return ctx.structure.reason if ctx.structure is not None else "not computed"


CHECKS: tuple[tuple[int, str, CheckFunction], ...] = (
    (1, "H1 trend direction defined", check_01_h1_trend),
    (2, "M15 agrees with H1", check_02_m15_agrees),
    (3, "Price at PSY zone / POC", check_03_at_zone),
    (4, "Zone not worked off yet", check_04_zone_not_worked_off),
    (5, "M5 confirmation", check_05_m5_confirmation),
    (6, "M1 engulfing trigger", check_06_m1_trigger),
    (7, "SL distance within limit", check_07_sl_distance),
    (8, "R:R at least minimum", check_08_risk_reward),
    (9, "Spread ok and in session", check_09_spread_and_session),
    (10, "No news blackout, no chase", check_10_news_and_chase),
)
"""``(number, title, function)`` for each checklist item, in order."""


# --------------------------------------------------------------------------- evaluation / report
@dataclass(frozen=True)
class ChecklistItem:
    """One evaluated checklist line."""

    number: int
    title: str
    result: CheckResult


@dataclass(frozen=True)
class ChecklistReport:
    """All ten results for one decision instant.

    Attributes:
        items: the ten evaluated items.
        passed_count: how many passed.
        all_passed: ``True`` if ``passed_count >= checklist.required_passes``.
        bonus_sweep: whether a liquidity sweep was found (bonus flag only).
        ctx: the analysis context (direction, plan, zones ...).
    """

    items: tuple[ChecklistItem, ...]
    passed_count: int
    all_passed: bool
    bonus_sweep: bool
    ctx: SetupContext

    @property
    def direction(self) -> Optional[str]:
        return self.ctx.direction

    @property
    def failed_items(self) -> tuple[ChecklistItem, ...]:
        """The items that did not pass."""
        return tuple(item for item in self.items if not item.result.passed)

    @property
    def failed_numbers(self) -> tuple[int, ...]:
        """Numbers (1-10) of the failed items."""
        return tuple(item.number for item in self.failed_items)

    def decision_line(self) -> str:
        """One line: ``WOULD ENTER ...`` or ``WOULD NOT ENTER - failed: 3 (title) ...``."""
        if self.all_passed:
            plan = self.ctx.plan
            where = f" {plan.direction} at {plan.entry:.3f}" if plan is not None else ""
            trigger = self.ctx.trigger
            late = ""
            if trigger is not None and trigger.triggered and trigger.triggered_time is not None:
                late = (
                    f" NOTE: the entry level was already broken at {trigger.triggered_time:%H:%M} UTC, before the "
                    "checklist was complete - a live bot would have missed it or entered late"
                )
            return f"WOULD ENTER{where} (all checks passed; the risk manager still has the last word).{late}"
        failed = "; ".join(f"#{item.number} {item.title}: {item.result.reason}" for item in self.failed_items)
        return f"WOULD NOT ENTER - failed {len(self.failed_items)} check(s): {failed}"

    def as_dict(self) -> dict[str, object]:
        """Flat representation for CSV journals."""
        record: dict[str, object] = {
            "as_of_utc": self.ctx.as_of.isoformat(),
            "direction": self.ctx.direction or "",
            "passed_count": self.passed_count,
            "all_passed": self.all_passed,
            "bonus_sweep": self.bonus_sweep,
        }
        for item in self.items:
            record[f"check_{item.number:02d}"] = item.result.passed
            record[f"check_{item.number:02d}_reason"] = item.result.reason
        return record


def evaluate_checklist(ctx: SetupContext, *, log: bool = True) -> ChecklistReport:
    """Run all ten checks (no short-circuit) and log every result.

    Args:
        ctx: analysis context from :func:`gbpjpy_bot.strategy.context.build_context`.
        log: write one log line per check.
    """
    items = tuple(ChecklistItem(number, title, function(ctx)) for number, title, function in CHECKS)
    passed = sum(1 for item in items if item.result.passed)
    report = ChecklistReport(
        items=items,
        passed_count=passed,
        all_passed=passed >= ctx.cfg.checklist.required_passes,
        bonus_sweep=bool(ctx.sweep and ctx.sweep.found),
        ctx=ctx,
    )
    if log and ctx.cfg.checklist.log_all_checks:
        stamp = f"{ctx.as_of:%Y-%m-%d %H:%M}Z {ctx.direction or '-'}"
        for item in items:
            logger.info(
                "[%s] check %02d %-28s %s | %s",
                stamp,
                item.number,
                item.title,
                "PASS" if item.result.passed else "FAIL",
                item.result.reason,
            )
        logger.info(
            "[%s] checklist %d/10 -> %s; sweep bonus=%s",
            stamp,
            passed,
            "ENTRY ALLOWED" if report.all_passed else "NO ENTRY",
            report.bonus_sweep,
        )
    return report


def format_report(report: ChecklistReport) -> str:
    """Render the report as text (used by ``replay-at``)."""
    ctx = report.ctx
    lines = []
    for item in report.items:
        mark = "PASS" if item.result.passed else "FAIL"
        lines.append(f"[{mark}] {item.number:>2}. {item.title}")
        lines.append(f"        {item.result.reason}")
    lines.append("")
    lines.append(
        f"RESULT: {report.passed_count}/10 passed -> "
        f"{'ENTRY ALLOWED (subject to the risk manager)' if report.all_passed else 'NO ENTRY'}"
    )
    lines.append(f"BOT DECISION: {report.decision_line()}")
    if ctx.sweep is not None:
        lines.append(f"Bonus (liquidity sweep, journal only): {'YES - ' + ctx.sweep.reason if ctx.sweep.found else 'no'}")
    plan = ctx.plan
    if plan is not None:
        entry_kind = "estimate" if plan.entry_is_estimate else "stop entry"
        sl = f"{plan.sl:.3f} ({plan.sl_pips:.1f} pips)" if plan.sl is not None and plan.sl_pips is not None else "n/a"
        tp = f"{plan.tp:.3f} ({plan.tp_pips:.1f} pips)" if plan.tp is not None and plan.tp_pips is not None else "n/a"
        rr = f"{plan.rr:.2f}" if plan.rr is not None else "n/a"
        lines.append(
            f"Plan [{plan.direction}]: entry {plan.entry:.3f} ({entry_kind}), SL {sl}, TP {tp}, R:R {rr}"
        )
    return "\n".join(lines)
