"""``compare-presets``: run the study for several presets with the same data and the same time split, side by side.

Nothing is tuned here.  Every preset is run exactly as configured; the first ``study.split.first_fraction`` of the span
(split at an Israel midnight, identical for all presets) and the remaining hold-out are reported separately.

To save time, presets whose checks 1-6 and 10 are identical share one candidate scan (see :func:`scan_signature`).
Those checks do not depend on the SL limit, the minimum R:R, breakeven, the spread limit (the scan uses the loosest limit
of the group; check 9 is re-evaluated per preset), the session windows or any risk number.  Every preset still goes
through :func:`~gbpjpy_bot.backtest.study.run_study` with its own risk counters, so the numbers are the study's numbers.

Trade attribution, costs and the R definition are those of the study (net = SPREAD column + safety margin + commission).
"""

from __future__ import annotations

import dataclasses
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import pandas as pd

from gbpjpy_bot.backtest.engine import CandidateSet, Trade, collect_candidates, run_variant, trades_to_frame
from gbpjpy_bot.backtest.metrics import RStats, r_stats
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.backtest.study import StudyResult, _scope_config, run_study, scopes_for, split_boundary
from gbpjpy_bot.config import Config, apply_overrides
from gbpjpy_bot.presets import STRICT, apply_preset, preset_names, render_preset_diff
from gbpjpy_bot.strategy.news import NewsCalendar
from gbpjpy_bot.timeutils import get_zoneinfo

_SWAPPABLE = ("stop_loss.max_distance_pips", "take_profit.min_rr", "take_profit.breakeven", "spread.max_pips")
_UNRELATED_SECTIONS = ("risk", "backtest", "study", "presets", "session")


def scan_signature(cfg: Config) -> str:
    """Key of everything that changes the candidate scan (checks 1-6 and 10); equal keys can share one scan."""
    data = cfg.model_dump(mode="python")
    for section in _UNRELATED_SECTIONS:
        data.pop(section, None)
    for dotted in _SWAPPABLE:
        section, key = dotted.split(".")
        data[section].pop(key, None)
    return json.dumps(data, sort_keys=True, default=str)


def group_presets(configs: dict[str, Config]) -> list[list[str]]:
    """Preset names grouped by :func:`scan_signature` (order of first appearance)."""
    groups: dict[str, list[str]] = {}
    for name, cfg in configs.items():
        groups.setdefault(scan_signature(cfg), []).append(name)
    return list(groups.values())


def _scan_config(configs: Sequence[Config]) -> Config:
    """Config for a shared scan: the first one with the loosest spread limit of the group."""
    loosest = max(c.spread.max_pips for c in configs)
    return apply_overrides(configs[0], spread__max_pips=loosest)


@dataclass
class PresetRun:
    """One preset's study result and its table metrics."""

    name: str
    cfg: Config
    study: StudyResult
    candidates: int
    scan_group: int
    metrics: dict[str, str] = field(default_factory=dict)

    @property
    def scope_key(self) -> str:
        """Key of the 'both windows' scope (or the only window)."""
        return scopes_for(self.cfg)[-1].key

    def trades(self, period: str) -> list[Trade]:
        """Net trades of the 'both windows' run for ``period`` (full / first / last)."""
        return self.study.trades[f"{self.scope_key}_{period}_net"]


@dataclass
class CompareResult:
    """Everything ``compare-presets`` prints and writes."""

    text: str
    runs: dict[str, PresetRun]
    table: pd.DataFrame
    risk_table: pd.DataFrame


def _scan_job(args: tuple[Config, pd.DataFrame, Optional[NewsCalendar]]) -> CandidateSet:
    cfg, m1, news = args
    return collect_candidates(cfg, m1, news)


def _pct(value: float, digits: int = 0) -> str:
    return "-" if value is None or math.isnan(value) else f"{value:.{digits}f}"


def _signed(value: float, digits: int = 2) -> str:
    return "-" if value is None or math.isnan(value) else f"{value:+.{digits}f}"


def worst_periods(trades: Sequence[Trade], cfg: Config) -> dict[str, tuple[str, float, float]]:
    """Worst calendar day and worst ISO week (Israel time of the exit) as ``(label, R, % of the starting balance)``.

    Percent = summed USD result / ``backtest.initial_balance`` x 100 (lots are sized on the running balance, so this is
    not exactly R x risk %).  A day or week without a trade does not count.
    """
    if not trades:
        return {"day": ("-", math.nan, math.nan), "week": ("-", math.nan, math.nan)}
    israel = get_zoneinfo(cfg.session.timezone)
    exits = [t.exit_time.tz_convert(israel) for t in trades]
    frame = pd.DataFrame(
        {
            "day": [x.date().isoformat() for x in exits],
            "week": [f"{x.isocalendar()[0]}-W{x.isocalendar()[1]:02d}" for x in exits],
            "r": [t.r_multiple for t in trades],
            "usd": [t.pnl_usd for t in trades],
        }
    )
    start = cfg.backtest.initial_balance
    out: dict[str, tuple[str, float, float]] = {}
    for key in ("day", "week"):
        grouped = frame.groupby(key)[["r", "usd"]].sum()
        worst = grouped["r"].idxmin()
        out[key] = (str(worst), float(grouped.loc[worst, "r"]), float(grouped.loc[worst, "usd"]) / start * 100.0)
    return out


def _build_metrics(run: PresetRun, m1: pd.DataFrame, z: float, minimum: int) -> None:
    result = run.study
    scopes = scopes_for(run.cfg)
    boundary = result.boundary
    assert boundary is not None
    span_weeks = (m1.index[-1] - m1.index[0]) / pd.Timedelta(days=7)
    last_weeks = (m1.index[-1] - boundary) / pd.Timedelta(days=7)
    first_weeks = (boundary - m1.index[0]) / pd.Timedelta(days=7)
    metrics: dict[str, str] = {}

    def flag(n: int) -> str:
        return "*" if n < minimum else ""

    for scope in scopes:
        if scope.key == run.scope_key and len(scopes) > 1:
            continue
        n = len(result.trades[f"{scope.key}_full_net"])
        metrics[f"Trades {scope.label} (window alone)"] = f"{n}{flag(n)}"
    full, first, last = (r_stats(run.trades(p), z) for p in ("full", "first", "last"))
    metrics["Trades, both windows (as the bot trades)"] = f"{full.trades}{flag(full.trades)}"
    metrics["Trades per week (full span)"] = f"{full.trades / span_weeks:.2f}"
    metrics["Win rate % (take-profit exits)"] = _pct(full.win_rate)
    metrics["Average R, net of spread"] = _signed(full.avg_r)
    metrics["Total R, net"] = _signed(full.total_r if full.trades else math.nan)
    metrics["Max drawdown R"] = _pct(full.max_dd_r, 2) if full.trades else "-"
    metrics["Longest losing streak"] = str(full.losing_streak) if full.trades else "-"
    metrics["FIRST 70%: trades (per week)"] = f"{first.trades}{flag(first.trades)} ({first.trades / first_weeks:.2f})"
    metrics["FIRST 70%: average R / total R"] = f"{_signed(first.avg_r)} / {_signed(first.total_r if first.trades else math.nan)}"
    metrics["LAST 30%: trades (per week)"] = f"{last.trades}{flag(last.trades)} ({last.trades / last_weeks:.2f})"
    metrics["LAST 30%: average R / total R"] = f"{_signed(last.avg_r)} / {_signed(last.total_r if last.trades else math.nan)}"
    metrics["LAST 30%: win rate % / max drawdown R"] = f"{_pct(last.win_rate)} / {_pct(last.max_dd_r, 2) if last.trades else '-'}"
    run.metrics = metrics


def _better(a: RStats, b: RStats) -> str:
    """``a`` versus ``b`` by net average R: better / worse / same / n/a."""
    if a.trades == 0 or b.trades == 0 or math.isnan(a.avg_r) or math.isnan(b.avg_r):
        return "n/a (no trades)"
    if abs(a.avg_r - b.avg_r) < 0.005:
        return "same"
    return "better" if a.avg_r > b.avg_r else "worse"


def _render_grid(columns: list[str], rows: list[tuple[str, list[str]]]) -> list[str]:
    header = [""] + columns
    cells = [[label] + values for label, values in rows]
    widths = [max(len(r[c]) for r in [header] + cells) for c in range(len(header))]

    def line(values: list[str]) -> str:
        return "  ".join(v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(values, widths))).rstrip()

    return [line(header), "  ".join("-" * w for w in widths)] + [line(c) for c in cells]


def hold_out_verdicts(runs: dict[str, PresetRun], chosen: Sequence[str], z: float, minimum: int) -> list[str]:
    """Plain sentences: each preset's two periods, and each preset against ``strict`` in both periods."""
    stats = {n: {p: r_stats(runs[n].trades(p), z) for p in ("first", "last")} for n in chosen}
    lines: list[str] = []
    for n in chosen:
        f, l = stats[n]["first"], stats[n]["last"]
        sign = "positive" if l.trades and l.avg_r > 0 else ("negative" if l.trades and l.avg_r < 0 else "zero / no trades")
        lines.append(
            f"- {n}: first 70% avg R {_signed(f.avg_r)} on {f.trades} trades, last 30% avg R {_signed(l.avg_r)} on {l.trades} trades "
            f"(last 30% is {sign})."
        )
    reference = STRICT if STRICT in chosen else chosen[0]
    for n in chosen:
        if n == reference:
            continue
        first_v = _better(stats[n]["first"], stats[reference]["first"])
        last_v = _better(stats[n]["last"], stats[reference]["last"])
        text = f"- {n} vs {reference}: {first_v.upper()} on the first 70%, {last_v.upper()} on the last 30%"
        if first_v == "better" and last_v == "worse":
            text += " -> better in the first 70% but WORSE in the last 30%: the improvement did not hold out."
        elif first_v == "worse" and last_v == "better":
            text += " -> worse in the first 70% but better in the last 30%."
        elif first_v == last_v == "better":
            text += " -> better in both parts."
        elif first_v == last_v == "worse":
            text += " -> worse in both parts."
        small = [
            f"{x} {part}: {stats[x][part].trades} trades"
            for x in (n, reference)
            for part in ("first", "last")
            if stats[x][part].trades < minimum
        ]
        if small:
            text += f" (caveat, fewer than {minimum} trades: {'; '.join(small)} - differences this small are within noise)"
        lines.append(text)
    return lines


def run_compare(
    cfg: Config,
    m1: pd.DataFrame,
    news: Optional[NewsCalendar] = None,
    names: Sequence[str] = (),
    *,
    notes: Sequence[str] = (),
    jobs: int = 1,
    progress: Optional[Callable[[str], None]] = None,
) -> CompareResult:
    """Run the study for each preset and build the side-by-side report.

    Args:
        cfg: base configuration (``strict`` = this, untouched).
        m1: validated M1 candle frame.
        news: news calendar.
        names: presets to run (default: all, ``strict`` first).
        notes: lines for the top of the report (accepted data warnings).
        jobs: scans to run in parallel processes (1 = in this process).
        progress: callback with a status line.
    """
    say = progress or (lambda _msg: None)
    chosen = list(names) or preset_names(cfg)
    configs = {name: apply_preset(cfg, name) for name in chosen}
    groups = group_presets(configs)
    z = cfg.study.statistics.confidence_z
    minimum = cfg.backtest.min_trades_for_confidence

    scan_cfgs = [_scan_config([configs[n] for n in group]) for group in groups]
    say(f"{len(groups)} candidate scan(s) needed: " + " | ".join(", ".join(g) for g in groups))
    if jobs > 1 and len(groups) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            scans = list(pool.map(_scan_job, [(c, m1, news) for c in scan_cfgs]))
    else:
        scans = []
        for number, scan_cfg in enumerate(scan_cfgs, start=1):
            say(f"scanning {number}/{len(groups)} ...")
            scans.append(collect_candidates(scan_cfg, m1, news))

    runs: dict[str, PresetRun] = {}
    for number, group in enumerate(groups):
        for name in group:
            say(f"study for preset '{name}'")
            study = run_study(configs[name], m1, news, notes=notes, candidates=scans[number])
            run = PresetRun(name, configs[name], study, len(scans[number].candidates), number + 1)
            _build_metrics(run, m1, z, minimum)
            runs[name] = run

    israel = get_zoneinfo(cfg.session.timezone)
    boundary = runs[chosen[0]].study.boundary
    assert boundary is not None
    lines: list[str] = list(notes)
    lines.append(
        f"PRESET COMPARISON {cfg.instrument.symbol}: {len(m1)} M1 candles {m1.index[0].tz_convert(israel):%Y-%m-%d} .. "
        f"{m1.index[-1].tz_convert(israel):%Y-%m-%d} (Israel); the same split for every preset at the Israel midnight of "
        f"{boundary.tz_convert(israel):%Y-%m-%d}: first {cfg.study.split.first_fraction * 100:.0f}% | hold-out "
        f"{(1 - cfg.study.split.first_fraction) * 100:.0f}%"
    )
    lines += ["", render_preset_diff(cfg, chosen), ""]
    lines += ["=" * 100, "SIDE BY SIDE (net of spread + safety margin + commission; 'window alone' = separate runs, 'both windows' = shared risk counters)", "=" * 100]
    row_labels = list(runs[chosen[0]].metrics)
    lines += _render_grid(chosen, [(label, [runs[n].metrics[label] for n in chosen]) for label in row_labels])
    lines.append(f"* = fewer than {minimum} trades: too few to conclude anything.")
    lines.append(
        "candidates reaching checks 7-9 (decision instants): " + ", ".join(f"{n} {runs[n].candidates}" for n in chosen)
        + " (a scan is shared inside a group; each preset re-applies its own spread limit)"
    )

    # ---- worst day / week ---------------------------------------------------------------------------------------
    worst = {n: worst_periods(runs[n].trades("full"), runs[n].cfg) for n in chosen}
    risk_rows: list[dict[str, object]] = []
    cells: list[tuple[str, list[str]]] = []
    for key, title in (("day", "Worst day"), ("week", "Worst week")):
        cells.append((f"{title} (exit date)", [worst[n][key][0] for n in chosen]))
        cells.append((f"{title}: R", [_signed(worst[n][key][1]) for n in chosen]))
        cells.append((f"{title}: % of starting balance", [_signed(worst[n][key][2]) for n in chosen]))
        for n in chosen:
            risk_rows.append(
                {"preset": n, "period": key, "label": worst[n][key][0], "r": worst[n][key][1], "pct_of_start_balance": worst[n][key][2]}
            )
    lines += ["", f"WORST DAY / WEEK (both windows, full span; Israel exit date; % = USD result / starting balance {cfg.backtest.initial_balance:g} USD)"]
    lines += _render_grid(chosen, cells)

    lines += ["", "FIRST 70% vs LAST 30% (net average R; no value was tuned on either part)"]
    lines += hold_out_verdicts(runs, chosen, z, minimum)

    lines += ["", "ASSUMPTIONS"]
    lines += [
        f"- Data: one M1 export; rules and presets exactly as in config.yaml. Costs: SPREAD column + {cfg.study.costs.spread_safety_margin_pips:g} pip margin + "
        f"{cfg.backtest.commission_usd_per_lot:g} USD/lot commission; start balance {cfg.backtest.initial_balance:g} USD; pip value {cfg.broker.pip_value_fallback_usd_per_lot:g} USD/lot/pip.",
        "- Headline numbers come from the 'both windows' run (shared risk counters, as the bot trades); 'window alone' counts come from separate runs.",
        "- The two periods are separate runs with fresh risk counters; the indicator history of the hold-out may reach back into the first part (only the past).",
        "- 'Better' / 'worse' compares net average R of two presets in the same period (differences below 0.005 R = 'same'); it says nothing about significance.",
        "- The news blackout is not applied unless data/news.csv has events. Trades still open at the end of the data are excluded.",
        "- Presets that share checks 1-6 and 10 share one scan (loosest spread limit of the group; each preset re-applies its own).",
        "- Preset values were fixed before any result was seen; nothing was adjusted after looking at the last 30%.",
    ]
    table = pd.DataFrame({n: [runs[n].metrics[label] for label in row_labels] for n in chosen}, index=row_labels)
    return CompareResult("\n".join(lines), runs, table, pd.DataFrame(risk_rows))


def write_compare_outputs(out_dir: Path, result: CompareResult) -> list[Path]:
    """Write the report, the side-by-side table, the worst-period table and each preset's trade list."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    path = out_dir / "presets_report.txt"
    path.write_text(result.text + "\n", encoding="utf-8")
    written.append(path)
    path = out_dir / "presets_table.csv"
    result.table.to_csv(path)
    written.append(path)
    path = out_dir / "presets_worst_periods.csv"
    result.risk_table.to_csv(path, index=False)
    written.append(path)
    for name, run in result.runs.items():
        frame = trades_to_frame(run.trades("full"))
        path = out_dir / f"trades_{name}.csv"
        (frame if len(frame) else pd.DataFrame(columns=["number"])).to_csv(path, index=False)
        written.append(path)
    return written


# ====================================================================================================== quick-count
@dataclass(frozen=True)
class QuickCount:
    """First-part numbers of one preset (no outcome statistics)."""

    name: str
    candidate_instants: int
    candidate_setups: int
    trades: int
    trades_per_week: float
    scan_group: int


@dataclass
class QuickCountResult:
    """What ``quick-count`` prints."""

    text: str
    counts: dict[str, QuickCount]
    weeks: float


def _scan_first_job(args: tuple[Config, pd.DataFrame, Optional[NewsCalendar], pd.Timestamp]) -> CandidateSet:
    cfg, m1, news, end = args
    return collect_candidates(cfg, m1, news, end=end)


def quick_count(
    cfg: Config,
    m1: pd.DataFrame,
    news: Optional[NewsCalendar] = None,
    names: Sequence[str] = (STRICT,),
    *,
    notes: Sequence[str] = (),
    jobs: int = 1,
    progress: Optional[Callable[[str], None]] = None,
) -> QuickCountResult:
    """Candidates, trades and trades per week of each preset on the FIRST part of the split only.

    Only the first ``study.split.first_fraction`` of the span (up to the study's Israel-midnight boundary) is scanned, so
    it is faster than the study and the hold-out is never touched.  Trades come from the same simulator as the study
    ('both windows' run, shared risk counters, net costs); no win rate, R or drawdown is computed.  Presets whose
    checks 1-6 and 10 are identical share one scan.

    Args:
        cfg: base configuration (``strict`` = this, untouched).
        m1: validated M1 candle frame.
        news: news calendar.
        names: presets to count.
        notes: lines for the top of the report.
        jobs: scans to run in parallel processes.
        progress: callback with a status line.
    """
    say = progress or (lambda _msg: None)
    chosen = list(names)
    configs = {name: apply_preset(cfg, name) for name in chosen}
    groups = group_presets(configs)
    boundary = split_boundary(m1, cfg)
    end = boundary - pd.Timedelta(nanoseconds=1)
    weeks = (boundary - m1.index[0]) / pd.Timedelta(days=7)
    israel = get_zoneinfo(cfg.session.timezone)
    minimum = cfg.backtest.min_trades_for_confidence
    margin = cfg.study.costs.spread_safety_margin_pips * cfg.instrument.pip_size

    scan_cfgs = [_scan_config([configs[n] for n in group]) for group in groups]
    say(f"{len(groups)} candidate scan(s) of the first part: " + " | ".join(", ".join(g) for g in groups))
    if jobs > 1 and len(groups) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            scans = list(pool.map(_scan_first_job, [(c, m1, news, end) for c in scan_cfgs]))
    else:
        scans = []
        for number, scan_cfg in enumerate(scan_cfgs, start=1):
            say(f"scanning {number}/{len(groups)} ...")
            scans.append(collect_candidates(scan_cfg, m1, news, end=end))

    base = MarketArrays.from_frame(m1, cfg)
    arrays = dataclasses.replace(base, spread=base.spread + margin)
    counts: dict[str, QuickCount] = {}
    for number, group in enumerate(groups):
        for name in group:
            say(f"counting trades for preset '{name}'")
            variant = _scope_config(
                configs[name], scopes_for(configs[name])[-1], commission=configs[name].backtest.commission_usd_per_lot, stop_rule=True
            )
            result = run_variant(variant, scans[number], arrays, label=f"quick/{name}")
            candidates = scans[number].candidates
            engulfs = {c.engulf_index for c in candidates}
            counts[name] = QuickCount(
                name, len(candidates), len(engulfs), len(result.trades), len(result.trades) / weeks, number + 1
            )

    lines: list[str] = list(notes)
    lines.append(
        f"QUICK COUNT {cfg.instrument.symbol}: FIRST {cfg.study.split.first_fraction * 100:.0f}% only - "
        f"{m1.index[0].tz_convert(israel):%Y-%m-%d} .. {(boundary - pd.Timedelta(days=1)).tz_convert(israel):%Y-%m-%d} (Israel), "
        f"{weeks:.1f} weeks; the hold-out is not scanned and not printed"
    )
    rows = [
        ("Candidates (decision instants, checks 1-6 and 10 pass)", [f"{counts[n].candidate_instants}" for n in chosen]),
        ("Candidates: distinct engulfing candles", [f"{counts[n].candidate_setups}" for n in chosen]),
        ("Trades (both windows, shared risk counters, net costs)", [f"{counts[n].trades}{'*' if counts[n].trades < minimum else ''}" for n in chosen]),
        ("Trades per week", [f"{counts[n].trades_per_week:.2f}" for n in chosen]),
        ("Candidate scan group", [str(counts[n].scan_group) for n in chosen]),
    ]
    lines += [""] + _render_grid(chosen, rows)
    lines += [
        f"* = fewer than {minimum} trades: too few to conclude anything about win rate or R; the trade count itself is only a rough frequency.",
        "Candidates are counted BEFORE checks 7-9 (SL limit, R:R, spread / window), the one-position rule and the risk manager.",
        "Trades per week = trades / weeks of the first part (calendar weeks, including weekends).",
        "R:R below 1.0 (or a target at 1.0R) needs a win rate above 50% to break even, and more once the spread and commission are paid.",
        "No outcome statistic (win rate, R, drawdown) is computed here; use `study` / `compare-presets` for that.",
    ]
    return QuickCountResult("\n".join(lines), counts, weeks)
