"""``check-config``: verify the configuration and, on the Windows machine, the MT5 server time zone.

MT5 delivers timestamps as the *server's wall clock*.  ``broker.server_timezone`` tells the bot how
to convert them to UTC.  A wrong value shifts every session, window and news time by hours, so this
command prints the MT5 server time next to UTC and Asia/Jerusalem and says whether the setting fits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from gbpjpy_bot.config import Config
from gbpjpy_bot.timeutils import get_zoneinfo, to_utc_timestamp

_HALF_HOUR = 1800.0


@dataclass(frozen=True)
class ServerTimeAssessment:
    """Result of comparing the MT5 server clock with UTC.

    Attributes:
        status: ``"ok"``, ``"mismatch"`` or ``"unverifiable"``.
        message: explanation for the user.
        converted_utc: reported server time converted with the configured time zone.
        difference_seconds: converted minus system UTC.
        implied_offset_hours: reported server clock minus system UTC, rounded to half hours.
    """

    status: str
    message: str
    converted_utc: pd.Timestamp
    difference_seconds: float
    implied_offset_hours: float


def assess_server_time(
    reported_naive: pd.Timestamp,
    system_utc: pd.Timestamp,
    server_timezone: str,
    *,
    tolerance_seconds: float,
) -> ServerTimeAssessment:
    """Compare a reported MT5 server clock with the system's UTC time.

    Args:
        reported_naive: tick time as delivered by MT5 (naive wall clock of the server).
        system_utc: current UTC time of this computer.
        server_timezone: ``broker.server_timezone``.
        tolerance_seconds: accepted clock difference.

    A difference that is an exact multiple of 30 minutes (within the tolerance) means the time zone
    setting is wrong; any other difference means the tick is old (market closed) and nothing can be concluded.
    """
    converted = to_utc_timestamp(reported_naive, get_zoneinfo(server_timezone))
    diff = (converted - system_utc).total_seconds()
    implied = round(((reported_naive.tz_localize("UTC") - system_utc).total_seconds()) / _HALF_HOUR) * 0.5
    if abs(diff) <= tolerance_seconds:
        return ServerTimeAssessment(
            "ok",
            f"broker.server_timezone '{server_timezone}' is consistent: the converted server time matches UTC within {abs(diff):.0f}s",
            converted,
            diff,
            implied,
        )
    nearest = round(diff / _HALF_HOUR) * _HALF_HOUR
    if abs(diff - nearest) <= tolerance_seconds:
        hours = nearest / 3600.0
        return ServerTimeAssessment(
            "mismatch",
            f"MISMATCH: converted server time is {hours:+g} h away from UTC. The server clock currently runs UTC{implied:+g}; "
            f"'{server_timezone}' does not give that offset right now (wrong zone or daylight-saving rule). "
            "Fix broker.server_timezone before trusting any session, window or news time.",
            converted,
            diff,
            implied,
        )
    return ServerTimeAssessment(
        "unverifiable",
        f"cannot verify: the last tick is {abs(diff) / 3600:.1f} h away from now (market closed?). Re-run while the market is open.",
        converted,
        diff,
        implied,
    )


def _fmt(moment: pd.Timestamp, zone_name: str) -> str:
    return f"{moment.tz_convert(get_zoneinfo(zone_name)):%Y-%m-%d %H:%M:%S}"


def render_check_config(
    cfg: Config,
    config_path: str,
    *,
    system_utc: pd.Timestamp,
    reported: Optional[pd.Timestamp] = None,
    mt5_note: str = "",
    account_type: Optional[str] = None,
) -> tuple[str, int]:
    """Build the report text and the exit code (2 on a time-zone mismatch)."""
    lines = [f"Config OK: {config_path}", ""]
    lines.append(f"  symbol {cfg.instrument.symbol} | broker.type {cfg.broker.type} | magic {cfg.broker.order.magic_number}")
    lines.append(f"  session.mode {cfg.session.mode}; windows " + ", ".join(f"{w.start:%H:%M}-{w.end:%H:%M}" for w in cfg.session.windows) + f" ({cfg.session.timezone})")
    lines.append(f"  min_rr {cfg.take_profit.min_rr:g} | max SL {cfg.stop_loss.max_distance_pips:g} pips | directions {'/'.join(cfg.trading.allowed_directions)}")
    lines.append(f"  kill switch file: {cfg.engine.stop_file} | risk state: {cfg.risk.state_file}")
    lines.append("")
    lines.append("Time check (broker.server_timezone = " + cfg.broker.server_timezone + ")")
    code = 0
    width = 34
    lines.append(f"  {'UTC (this computer)':<{width}}{system_utc:%Y-%m-%d %H:%M:%S}")
    lines.append(f"  {cfg.session.timezone + ' (this computer)':<{width}}{_fmt(system_utc, cfg.session.timezone)}")
    expected = _fmt(system_utc, cfg.broker.server_timezone)
    if reported is None:
        lines.append(f"  {'server clock expected from config':<{width}}{expected}")
        lines.append("")
        lines.append(mt5_note or "MT5 not queried.")
    else:
        assessment = assess_server_time(
            reported, system_utc, cfg.broker.server_timezone, tolerance_seconds=cfg.engine.server_time_tolerance_seconds
        )
        lines.append(f"  {'MT5 server time (as reported)':<{width}}{reported:%Y-%m-%d %H:%M:%S}")
        lines.append(f"  {'  -> converted to UTC':<{width}}{assessment.converted_utc:%Y-%m-%d %H:%M:%S}")
        lines.append(f"  {'  -> in ' + cfg.session.timezone:<{width}}{_fmt(assessment.converted_utc, cfg.session.timezone)}")
        lines.append(f"  {'server clock minus UTC':<{width}}{assessment.implied_offset_hours:+g} h")
        lines.append("")
        lines.append(assessment.message)
        if assessment.status == "mismatch":
            code = 2
    if account_type is not None:
        lines.append("")
        lines.append(f"MT5 account type: {account_type}" + ("" if account_type == "DEMO" else "  <-- NOT DEMO: the bot will refuse to trade"))
        if account_type != "DEMO":
            code = 2
    return "\n".join(lines), code
