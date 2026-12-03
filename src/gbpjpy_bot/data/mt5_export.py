"""Strict loader for the MetaTrader 5 "Export Bars" M1 file used by the ``study`` command.

Expected file: **tab separated**, one header line, columns ``DATE TIME OPEN HIGH LOW CLOSE TICKVOL VOL SPREAD``
(angle brackets around the names are accepted), ``DATE`` as ``YYYY.MM.DD``, ``TIME`` as ``HH:MM:SS``,
``SPREAD`` in points.

Unlike :func:`gbpjpy_bot.data.csv_loader.load_candles_csv` this loader never repairs anything silently:

* **hard problems** stop the load (:class:`DataProblem`): wrong separator or columns, unparsable values,
  duplicate timestamps, rows out of time order, inconsistent OHLC, negative spread, timestamps that collide
  after the time conversion;
* **soft problems** are listed in :attr:`DataReport.soft_problems` and the caller decides (the ``study``
  command stops unless told to accept them): holes longer than ``study.data_checks.max_gap_minutes_in_windows``
  inside an entry window, and a failed weekly-open check of the server-time conversion.

Time handling (``study.server_time.mode``):

* ``israel_offset``: ``Israel wall clock = server wall clock + server_to_israel_offset_hours``, then converted to
  UTC with the ``session.timezone`` rules (DST aware).  Candles that land in the skipped hour of Israel's spring
  clock change are dropped and counted (a fixed offset cannot represent them);
* ``server_timezone``: ``broker.server_timezone`` (IANA zone with its own DST rule) gives UTC directly.

The report prints the offset, example candles in server / Israel / UTC time, a cross-check against
``broker.server_timezone`` and a weekly-open check, so the conversion can be verified.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from gbpjpy_bot.config import Config
from gbpjpy_bot.models import CANDLE_COLUMNS
from gbpjpy_bot.timeutils import get_zoneinfo, localize_naive_to_utc

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = ("DATE", "TIME", "OPEN", "HIGH", "LOW", "CLOSE", "TICKVOL", "VOL", "SPREAD")
_DATE_FORMAT = "%Y.%m.%d %H:%M:%S"
_MINUTE = pd.Timedelta(minutes=1)
_NEW_YORK = "America/New_York"
_NY_OPEN_HOUR = 17  # FX week opens Sunday 17:00 New York time
_SUNDAY = 6
_EXAMPLES = 5
_DST_SAMPLE = 4000  # candles inspected when looking for a winter and a summer example
_PRICE_TOLERANCE = 1e-9


class DataProblem(Exception):
    """The file cannot be used.  ``report`` holds everything found up to the failure."""

    def __init__(self, message: str, report: Optional["DataReport"] = None) -> None:
        super().__init__(message)
        self.report = report


@dataclass
class WeeklyOpenCheck:
    """Does the first candle of each trading week start right after Sunday 17:00 New York?"""

    weeks: int = 0
    matched: int = 0
    share: float = 0.0
    median_delay_minutes: float = float("nan")
    mismatches: list[str] = field(default_factory=list)
    passed: bool = True


@dataclass
class DataReport:
    """Everything the loader found out about the file (see :meth:`render`)."""

    path: str = ""
    rows: int = 0
    mode: str = ""
    offset_hours: float = 0.0
    dropped_dst_gap: int = 0
    server_timezone: str = ""
    israel_timezone: str = ""
    first_server: Optional[pd.Timestamp] = None
    last_server: Optional[pd.Timestamp] = None
    first_utc: Optional[pd.Timestamp] = None
    last_utc: Optional[pd.Timestamp] = None
    time_examples: list[str] = field(default_factory=list)
    timezone_crosscheck: str = ""
    duplicates: int = 0
    out_of_order: int = 0
    data_gaps: int = 0
    longest_gap_minutes: float = 0.0
    weekend_gaps: int = 0
    window_coverage_pct: float = float("nan")
    window_gaps: list[str] = field(default_factory=list)
    zero_spread_share: float = 0.0
    spread_pips_median: float = float("nan")
    spread_pips_p95: float = float("nan")
    spread_pips_max: float = float("nan")
    weekly_open: WeeklyOpenCheck = field(default_factory=WeeklyOpenCheck)
    hard_problems: list[str] = field(default_factory=list)
    soft_problems: list[str] = field(default_factory=list)

    def render(self) -> str:
        """Plain-text report."""
        lines = [f"DATA: {self.path}", f"  rows {self.rows}"]
        if self.first_server is not None and self.last_server is not None and self.first_utc is not None and self.last_utc is not None:
            lines.append(f"  span (server time) {self.first_server:%Y-%m-%d %H:%M} .. {self.last_server:%Y-%m-%d %H:%M}")
            lines.append(f"  span (UTC)         {self.first_utc:%Y-%m-%d %H:%M} .. {self.last_utc:%Y-%m-%d %H:%M}")
        lines.append("")
        if self.mode == "israel_offset":
            lines.append(
                f"SERVER TIME -> ISRAEL: Israel time = server time {self.offset_hours:+g} h  "
                f"(study.server_time.server_to_israel_offset_hours = {self.offset_hours:g}; then {self.israel_timezone} rules, DST aware)"
            )
            if self.dropped_dst_gap:
                lines.append(f"  {self.dropped_dst_gap} candle(s) fell into the skipped hour of Israel's spring clock change and were dropped")
        else:
            lines.append(f"SERVER TIME -> UTC: broker.server_timezone '{self.server_timezone}' (DST aware); the implied offset to Israel time is listed below")
        lines += [f"  {text}" for text in self.time_examples]
        if self.timezone_crosscheck:
            lines.append(f"  cross-check: {self.timezone_crosscheck}")
        w = self.weekly_open
        if w.weeks:
            lines.append(
                f"  weekly-open check: {w.matched} of {w.weeks} weeks start within the tolerance after Sunday 17:00 New York "
                f"({w.share * 100:.0f}%, median delay {w.median_delay_minutes:.0f} min) -> {'OK' if w.passed else 'FAILED'}"
            )
            lines += [f"    {text}" for text in w.mismatches]
        else:
            lines.append("  weekly-open check: not possible (no complete trading week in the file)")
        lines.append("")
        lines.append("INTEGRITY:")
        lines.append(f"  duplicate timestamps {self.duplicates}, rows out of order {self.out_of_order}")
        lines.append(
            f"  holes inside the data (market open, shorter than the weekend gap): {self.data_gaps}, longest {self.longest_gap_minutes:.0f} min; "
            f"weekend gaps {self.weekend_gaps}"
        )
        lines.append(f"  M1 coverage inside the entry windows (Mon-Fri): {_pct(self.window_coverage_pct)}")
        lines += [f"  window hole: {text}" for text in self.window_gaps]
        lines.append(
            f"  spread (pips): median {_num(self.spread_pips_median)}, 95th pct {_num(self.spread_pips_p95)}, "
            f"max {_num(self.spread_pips_max)}; candles with SPREAD = 0: {self.zero_spread_share * 100:.2f}%"
        )
        for text in self.hard_problems:
            lines.append(f"PROBLEM (stops): {text}")
        for text in self.soft_problems:
            lines.append(f"WARNING (stops the study unless accepted): {text}")
        if not self.hard_problems and not self.soft_problems:
            lines.append("DATA CHECKS: all passed")
        return "\n".join(lines)


def _pct(value: float) -> str:
    return "n/a" if value != value else f"{value:.1f}%"


def _num(value: float) -> str:
    return "n/a" if value != value else f"{value:.1f}"


def _examples(positions: np.ndarray, index: pd.DatetimeIndex) -> str:
    shown = [f"line {int(p) + 2} ({index[int(p)]:%Y-%m-%d %H:%M:%S})" for p in positions[:_EXAMPLES] if not pd.isna(index[int(p)])]
    more = f", +{len(positions) - _EXAMPLES} more" if len(positions) > _EXAMPLES else ""
    return ", ".join(shown) + more


def _clean_header(name: str) -> str:
    return str(name).strip().strip("<>").strip().upper()


def load_mt5_export(path: Union[str, Path], cfg: Config) -> tuple[pd.DataFrame, DataReport]:
    """Read and validate the export.

    Args:
        path: the CSV export.
        cfg: configuration (``study.*``, ``session``, ``instrument``).

    Returns:
        ``(candle frame in UTC, report)``.  ``report.soft_problems`` may be non-empty.

    Raises:
        FileNotFoundError: if the file does not exist.
        DataProblem: on any hard problem (the exception carries the partial report).
    """
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"MT5 export not found: {csv_path}")
    study = cfg.study
    report = DataReport(
        path=str(path),
        mode=study.server_time.mode,
        offset_hours=study.server_time.server_to_israel_offset_hours,
        server_timezone=cfg.broker.server_timezone,
        israel_timezone=cfg.session.timezone,
    )

    def fail(message: str) -> DataProblem:
        report.hard_problems.append(message)
        return DataProblem(message, report)

    with csv_path.open("r", encoding="utf-8-sig") as handle:
        header_line = handle.readline()
    if "\t" not in header_line:
        raise fail("the file is not tab-separated (no tab in the header line); export it from MT5 as is")
    raw = pd.read_csv(csv_path, sep="\t", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    raw.columns = [_clean_header(c) for c in raw.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise fail(f"missing columns {missing}; found {list(raw.columns)}, expected {list(REQUIRED_COLUMNS)}")
    report.rows = len(raw)
    if raw.empty:
        raise fail("the file has a header but no rows")

    server = pd.DatetimeIndex(
        pd.to_datetime(raw["DATE"].str.strip() + " " + raw["TIME"].str.strip(), format=_DATE_FORMAT, errors="coerce")
    )
    bad_time = np.flatnonzero(server.isna())
    if len(bad_time):
        raise fail(f"{len(bad_time)} row(s) with an unparsable DATE/TIME (expected YYYY.MM.DD HH:MM:SS): {_examples(bad_time, server)}")
    numbers = {c: pd.to_numeric(raw[c].str.strip(), errors="coerce") for c in ("OPEN", "HIGH", "LOW", "CLOSE", "TICKVOL", "SPREAD")}
    for name, series in numbers.items():
        bad = np.flatnonzero(series.isna().to_numpy())
        if len(bad):
            raise fail(f"{len(bad)} row(s) with a non-numeric {name}: lines {', '.join(str(int(b) + 2) for b in bad[:_EXAMPLES])}")
    report.first_server, report.last_server = server[0], server[-1]

    # ---- order and duplicates (checked on the raw file order; nothing is sorted or dropped silently)
    steps = np.diff(server.asi8)
    backwards = np.flatnonzero(steps < 0) + 1
    same = np.flatnonzero(steps == 0) + 1
    report.out_of_order, report.duplicates = len(backwards), len(same)
    if len(backwards):
        report.hard_problems.append(f"{len(backwards)} row(s) are earlier than the row before them (file not in time order): {_examples(backwards, server)}")
    if len(same):
        report.hard_problems.append(f"{len(same)} duplicate timestamp(s): {_examples(same, server)}")

    # ---- price sanity
    o, h, l, c = (numbers[k].to_numpy(dtype="float64") for k in ("OPEN", "HIGH", "LOW", "CLOSE"))
    non_positive = np.flatnonzero((np.minimum.reduce([o, h, l, c]) <= 0))
    if len(non_positive):
        report.hard_problems.append(f"{len(non_positive)} row(s) with a price <= 0: {_examples(non_positive, server)}")
    inconsistent = np.flatnonzero(
        (h < np.maximum(o, c) - _PRICE_TOLERANCE) | (l > np.minimum(o, c) + _PRICE_TOLERANCE) | (h < l - _PRICE_TOLERANCE)
    )
    if len(inconsistent):
        report.hard_problems.append(f"{len(inconsistent)} row(s) with inconsistent OHLC (high below open/close or low above them): {_examples(inconsistent, server)}")
    spread_points = numbers["SPREAD"].to_numpy(dtype="float64")
    negative = np.flatnonzero(spread_points < 0)
    if len(negative):
        report.hard_problems.append(f"{len(negative)} row(s) with a negative SPREAD: {_examples(negative, server)}")
    if report.hard_problems:
        raise DataProblem("; ".join(report.hard_problems), report)

    # ---- time conversion to UTC (see the module docstring)
    israel = get_zoneinfo(cfg.session.timezone)
    keep = np.ones(len(server), dtype=bool)
    try:
        if report.mode == "israel_offset":
            israel_wall = server + pd.Timedelta(hours=report.offset_hours)
            localized = israel_wall.tz_localize(israel, ambiguous="infer", nonexistent="NaT")
            keep = ~np.asarray(localized.isna())
            report.dropped_dst_gap = int((~keep).sum())
            utc = localized[keep].tz_convert("UTC")
        else:
            utc = localize_naive_to_utc(server, get_zoneinfo(report.server_timezone))
    except Exception as exc:  # noqa: BLE001 - pandas raises several types for ambiguous wall-clock times
        raise fail(f"cannot convert the server times to UTC ({report.mode}): {exc}") from exc
    server = server[keep]
    o, h, l, c, spread_points = o[keep], h[keep], l[keep], c[keep], spread_points[keep]
    tick_volume = numbers["TICKVOL"].to_numpy(dtype="float64")[keep]
    utc_steps = np.diff(utc.asi8)
    if (utc_steps <= 0).any():
        bad = np.flatnonzero(utc_steps <= 0) + 1
        raise fail(f"timestamps collide or go backwards after the time conversion (wrong time setting?): {_examples(bad, server)}")
    report.first_utc, report.last_utc = utc[0], utc[-1]

    frame = pd.DataFrame(
        {
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "tick_volume": tick_volume,
            "spread": spread_points,
        },
        index=pd.DatetimeIndex(utc, name="time"),
    ).loc[:, list(CANDLE_COLUMNS)]

    _describe_time(report, server, utc, israel)
    _check_integrity(report, frame, cfg)
    _check_weekly_open(report, frame, cfg)
    _spread_statistics(report, frame, cfg)
    logger.info("loaded %d M1 candles from %s", len(frame), csv_path.name)
    return frame, report


# --------------------------------------------------------------------------- time description
def _describe_time(report: DataReport, server: pd.DatetimeIndex, utc: pd.DatetimeIndex, israel) -> None:  # type: ignore[no-untyped-def]
    def line(label: str, i: int) -> str:
        return (
            f"{label}: server {server[i]:%Y-%m-%d %H:%M} -> Israel {utc[i].tz_convert(israel):%Y-%m-%d %H:%M %Z} "
            f"-> UTC {utc[i]:%Y-%m-%d %H:%M}"
        )

    report.time_examples.append(line("first candle", 0))
    report.time_examples.append(line("last candle ", len(server) - 1))
    positions = np.arange(0, len(utc), max(1, len(utc) // _DST_SAMPLE))
    summer = np.array([bool(utc[int(p)].tz_convert(israel).dst()) for p in positions])
    for label, flag in (("a winter candle", False), ("a summer candle", True)):  # DST handling can be eyeballed
        hits = np.flatnonzero(summer == flag)
        if len(hits) and not summer.all() and summer.any():
            report.time_examples.append(line(label, int(positions[hits[len(hits) // 2]])))
    report.timezone_crosscheck = _crosscheck_server_timezone(report, server, israel)


def _crosscheck_server_timezone(report: DataReport, server: pd.DatetimeIndex, israel) -> str:  # type: ignore[no-untyped-def]
    """Offset to Israel time implied by ``broker.server_timezone`` (a DST rule), compared with the reference offset."""
    zone = get_zoneinfo(report.server_timezone)
    try:
        utc_by_zone = localize_naive_to_utc(server, zone)
    except ValueError as exc:
        return f"could not evaluate broker.server_timezone '{report.server_timezone}': {exc}"
    implied = (utc_by_zone.tz_convert(israel).tz_localize(None) - server) / pd.Timedelta(hours=1)
    implied_arr = np.round(np.asarray(implied, dtype="float64") * 2) / 2
    values, counts = np.unique(implied_arr, return_counts=True)
    reference = report.offset_hours if report.mode == "israel_offset" else float(values[np.argmax(counts)])
    differs = implied_arr != reference
    name = f"broker.server_timezone '{report.server_timezone}'"
    if not differs.any():
        return f"{name} implies an offset to Israel time of {reference:+g} h for every candle"
    days = sorted(set(pd.Series(server[differs].date)))
    runs: list[str] = []
    start = prev = days[0]
    for d in days[1:]:
        if (d - prev).days > 1:
            runs.append(f"{start}..{prev}" if start != prev else f"{start}")
            start = d
        prev = d
    runs.append(f"{start}..{prev}" if start != prev else f"{start}")
    shown = ", ".join(runs[:6]) + (f", +{len(runs) - 6} more periods" if len(runs) > 6 else "")
    values_text = ", ".join(f"{v:+g} h on {n / len(implied_arr) * 100:.1f}%" for v, n in zip(values, counts))
    return (
        f"{name} implies an offset to Israel time of {values_text} of the candles; "
        f"it differs from {reference:+g} h on {len(days)} day(s): {shown}"
    )


# --------------------------------------------------------------------------- integrity
def _window_intervals(cfg: Config, day: date) -> list[tuple[datetime, datetime]]:
    return [
        (datetime.combine(day, w.start), datetime.combine(day, w.end))
        for w in cfg.session.windows
        if day.weekday() in cfg.session.trading_days
    ]


def _check_integrity(report: DataReport, frame: pd.DataFrame, cfg: Config) -> None:
    israel = get_zoneinfo(cfg.session.timezone)
    checks = cfg.study.data_checks
    index = frame.index
    local = index.tz_convert(israel)
    steps = np.diff(index.asi8) / (60 * 10**9)  # minutes between consecutive candles
    hole_positions = np.flatnonzero(steps > 1.0)
    weekend_min = checks.weekend_gap_min_hours * 60.0
    local_weekday = np.asarray(local.weekday)
    window_problems: list[str] = []
    for pos in hole_positions:
        minutes = float(steps[pos])
        is_weekend = minutes >= weekend_min and local_weekday[pos] in (4, 5) and local_weekday[pos + 1] in (6, 0)
        if is_weekend:
            report.weekend_gaps += 1
            continue
        report.data_gaps += 1
        report.longest_gap_minutes = max(report.longest_gap_minutes, minutes)
        missing_from = local[pos].tz_localize(None).to_pydatetime() + timedelta(minutes=1)
        missing_to = local[pos + 1].tz_localize(None).to_pydatetime()
        overlap = 0.0
        day = missing_from.date()
        while day <= missing_to.date():
            for start, end in _window_intervals(cfg, day):
                overlap += max(0.0, (min(end, missing_to) - max(start, missing_from)).total_seconds() / 60.0)
            day += timedelta(days=1)
        if overlap > checks.max_gap_minutes_in_windows:
            window_problems.append(
                f"{missing_from:%a %Y-%m-%d %H:%M} .. {missing_to - timedelta(minutes=1):%H:%M} Israel: {overlap:.0f} candles missing inside an entry window"
            )
    report.window_gaps = window_problems[:_EXAMPLES]
    if window_problems:
        extra = f" (first {_EXAMPLES} listed)" if len(window_problems) > _EXAMPLES else ""
        report.soft_problems.append(
            f"{len(window_problems)} hole(s) longer than {checks.max_gap_minutes_in_windows} min inside the entry windows{extra}"
        )

    # coverage: candles present vs the minutes the windows contain on every Mon-Fri date of the file's span
    minute_of_day = np.asarray(local.hour) * 60 + np.asarray(local.minute)
    trading = np.isin(local_weekday, cfg.session.trading_days)
    inside = np.zeros(len(frame), dtype=bool)
    expected_per_day = 0
    for w in cfg.session.windows:
        start_min, end_min = w.start.hour * 60 + w.start.minute, w.end.hour * 60 + w.end.minute
        inside |= (minute_of_day >= start_min) & (minute_of_day < end_min)
        expected_per_day += end_min - start_min
    days = pd.date_range(local[0].date(), local[-1].date(), freq="D")
    trading_days = int(sum(1 for d in days if d.weekday() in cfg.session.trading_days))
    expected = expected_per_day * trading_days
    report.window_coverage_pct = float((inside & trading).sum() / expected * 100.0) if expected else float("nan")


def _check_weekly_open(report: DataReport, frame: pd.DataFrame, cfg: Config) -> None:
    server_cfg = cfg.study.server_time
    israel = get_zoneinfo(cfg.session.timezone)
    index = frame.index
    steps = np.diff(index.asi8) / (60 * 10**9)
    local = index.tz_convert(israel)
    weekday = np.asarray(local.weekday)
    check = report.weekly_open
    delays: list[float] = []
    ny = get_zoneinfo(_NEW_YORK)
    for pos in np.flatnonzero(steps >= cfg.study.data_checks.weekend_gap_min_hours * 60.0):
        if not (weekday[pos] in (4, 5) and weekday[pos + 1] in (6, 0)):
            continue
        first = index[pos + 1]
        local_ny = first.tz_convert(ny)
        days_back = (local_ny.weekday() - _SUNDAY) % 7  # Sunday -> 0, Monday -> 1, ...
        sunday = local_ny.date() - timedelta(days=days_back)
        opening = pd.Timestamp(datetime.combine(sunday, dtime(_NY_OPEN_HOUR))).tz_localize(ny).tz_convert("UTC")
        delay = (first - opening) / _MINUTE
        delays.append(float(delay))
        check.weeks += 1
        if 0 <= delay <= server_cfg.weekly_open_tolerance_minutes:
            check.matched += 1
        else:
            check.mismatches.append(
                f"week of {first.tz_convert(israel):%Y-%m-%d}: first candle {first:%a %H:%M} UTC, Sunday 17:00 New York = {opening:%H:%M} UTC "
                f"({delay:+.0f} min)"
            )
    if check.weeks:
        check.share = check.matched / check.weeks
        check.median_delay_minutes = float(np.median(delays))
        check.passed = check.share >= server_cfg.weekly_open_min_match_share
        if len(check.mismatches) > _EXAMPLES:
            check.mismatches = check.mismatches[:_EXAMPLES] + [f"... {check.weeks - check.matched - _EXAMPLES} more"]
        if not check.passed:
            report.soft_problems.append(
                f"weekly-open check failed: only {check.matched} of {check.weeks} weeks open where Sunday 17:00 New York says they should "
                f"- the server-time setting (study.server_time.mode = {server_cfg.mode}, server_to_israel_offset_hours = {server_cfg.server_to_israel_offset_hours:+g}) is probably wrong"
            )



def _spread_statistics(report: DataReport, frame: pd.DataFrame, cfg: Config) -> None:
    points = frame["spread"].to_numpy(dtype="float64")
    pips = points * cfg.instrument.point_size / cfg.instrument.pip_size
    report.zero_spread_share = float((points == 0).mean())
    known = pips[points > 0]
    if len(known):
        report.spread_pips_median = float(np.median(known))
        report.spread_pips_p95 = float(np.percentile(known, 95))
        report.spread_pips_max = float(known.max())
