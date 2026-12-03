"""Entry-time rules (all clock times are in ``session.timezone``, Israel by default).

Always active (both modes):

* ``trading_days`` (Mon-Fri),
* the **rollover block** (``rollover_block``, may cross midnight, e.g. 23:30-01:00),
* the **Friday cut-off** (``friday_block``: no entries after 22:00 on Fridays).

Mode-specific:

* ``mode: windows``  - entries only inside one of ``windows`` (start inclusive, end exclusive).
* ``mode: any_time`` - no time-of-day filter.

Open positions are never closed because a window ends.
"""

from __future__ import annotations

from datetime import time
from typing import Optional

import pandas as pd

from gbpjpy_bot.config import SessionCfg
from gbpjpy_bot.models import CheckResult
from gbpjpy_bot.timeutils import get_zoneinfo

_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
OUTSIDE_WINDOWS = "outside windows"


def _local(as_of: pd.Timestamp, cfg: SessionCfg) -> pd.Timestamp:
    return pd.Timestamp(as_of).tz_convert(get_zoneinfo(cfg.timezone))


def _minute_of_day(moment: pd.Timestamp) -> time:
    return moment.time().replace(second=0, microsecond=0)


def in_rollover_block(local_time: time, start: time, end: time) -> bool:
    """Whether ``local_time`` is inside ``[start, end)``; the interval may wrap past midnight."""
    if start <= end:
        return start <= local_time < end
    return local_time >= start or local_time < end


def window_label(as_of: pd.Timestamp, cfg: SessionCfg) -> str:
    """Label of the entry window containing ``as_of`` (``"10:00-13:00"``) or ``"outside windows"``."""
    now = _minute_of_day(_local(as_of, cfg))
    for window in cfg.windows:
        if window.start <= now < window.end:
            return f"{window.start:%H:%M}-{window.end:%H:%M}"
    return OUTSIDE_WINDOWS


def window_labels(cfg: SessionCfg) -> list[str]:
    """Labels of all configured windows, in time order."""
    return [f"{w.start:%H:%M}-{w.end:%H:%M}" for w in cfg.windows]


def check_session(as_of: pd.Timestamp, cfg: SessionCfg) -> CheckResult:
    """May a new entry be opened at ``as_of``?

    Args:
        as_of: tz-aware instant of the decision.
        cfg: ``session`` settings.
    """
    local = _local(as_of, cfg)
    now = _minute_of_day(local)
    stamp = f"{_WEEKDAYS[local.weekday()]} {local:%H:%M}"

    if local.weekday() not in cfg.trading_days:
        return CheckResult(False, f"{stamp} is not a trading day")

    block = cfg.friday_block
    if block.enabled and local.weekday() == block.weekday and now >= block.after:
        return CheckResult(False, f"{stamp} is after the {_WEEKDAYS[block.weekday]} cut-off {block.after:%H:%M}")

    rollover = cfg.rollover_block
    if rollover.enabled and in_rollover_block(now, rollover.start, rollover.end):
        return CheckResult(
            False, f"{stamp} is inside the rollover block {rollover.start:%H:%M}-{rollover.end:%H:%M}"
        )

    if cfg.mode == "any_time":
        return CheckResult(True, f"{stamp} any_time mode: no time-of-day filter")

    label: Optional[str] = window_label(as_of, cfg)
    if label != OUTSIDE_WINDOWS:
        return CheckResult(True, f"{stamp} inside window {label} {cfg.timezone}")
    listed = ", ".join(window_labels(cfg))
    return CheckResult(False, f"{stamp} outside windows {listed} {cfg.timezone}")
