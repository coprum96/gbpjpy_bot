"""``range-breakout``: first-70% lab for the range-breakout strategy (separate from the engulfing study).

Progress lines, on-disk scan cache and batch CSV mirror ``quick-count``. The hold-out (last 30%) is never scanned
or printed. There is no live execution path here; the DEMO guard stays hard-coded in the broker.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from gbpjpy_bot.backtest.engine import Trade, default_symbol_spec, trade_money
from gbpjpy_bot.backtest.metrics import r_stats
from gbpjpy_bot.backtest.simulator import MarketArrays
from gbpjpy_bot.backtest.study import split_boundary
from gbpjpy_bot.config import Config, RangeBreakoutCfg
from gbpjpy_bot.models import Direction
from gbpjpy_bot.strategy.range_breakout import RangeBreakoutSignal, collect_signals
from gbpjpy_bot.timeutils import get_zoneinfo

_EPS = 1e-9
_BE_TOL = 1e-6


# ------------------------------------------------------------------------------------------------- presets
def apply_range_preset(cfg: Config, name: str) -> Config:
    """Return ``cfg`` with ``range_breakout.presets[name]`` overrides applied (``base`` = unchanged)."""
    presets = cfg.range_breakout.presets
    if name not in presets:
        raise ValueError(f"unknown range-breakout preset {name!r}; available: {', '.join(presets)}")
    overrides = presets[name].overrides
    if not overrides:
        return cfg
    data = cfg.model_dump(mode="python")
    target = data["range_breakout"]
    for dotted, value in overrides.items():
        keys = dotted.split(".")
        cursor: Any = target
        for key in keys[:-1]:
            cursor = cursor[key]
        if keys[-1] not in cursor:
            raise KeyError(f"range_breakout preset {name!r}: unknown path {dotted!r}")
        cursor[keys[-1]] = value
    new = Config.model_validate(data)
    new._root = cfg.root
    return new


def range_preset_names(cfg: Config) -> list[str]:
    """Preset names in config order, ``base`` first."""
    names = list(cfg.range_breakout.presets)
    return ["base"] + [n for n in names if n != "base"]


NY_LAB_PREFIX = "ny_"
LONDON_TREND_PRESET = "trend_m15_ema50"


def ny_lab_preset_names(cfg: Config) -> list[str]:
    """New York cash-open experiment presets (names starting with ``ny_``), config order."""
    return [n for n in range_preset_names(cfg) if n.startswith(NY_LAB_PREFIX)]


def _is_ny_lab_preset(name: str) -> bool:
    return name.startswith(NY_LAB_PREFIX)


def _best_ny_preset(runs: dict[str, RangeBreakoutRun], ny_names: Sequence[str]) -> Optional[str]:
    """Pick the best NY preset by trades/week, then lower max drawdown in R."""
    candidates = [n for n in ny_names if n in runs]
    if not candidates:
        return None
    return max(candidates, key=lambda n: (runs[n].trades_per_week, -runs[n].max_dd_r))


def _merge_trade_lists(*lists: Sequence[Trade]) -> list[Trade]:
    """Merge trade lists by signal time and renumber."""
    merged = sorted((t for group in lists for t in group), key=lambda t: t.signal_time)
    return [replace(trade, number=i) for i, trade in enumerate(merged, start=1)]


def _combined_run(
    name: str,
    london: RangeBreakoutRun,
    ny: RangeBreakoutRun,
    weeks: float,
    z: float,
) -> RangeBreakoutRun:
    trades = _merge_trade_lists(london.trade_list, ny.trade_list)
    stats = r_stats(trades, z)
    by_session: dict[str, dict[str, float]] = {}
    for session in sorted({t.window for t in trades}):
        by_session[session] = _session_stats([t for t in trades if t.window == session], z)
    return RangeBreakoutRun(
        name=name,
        signals=london.signals + ny.signals,
        trades=stats.trades,
        trades_per_week=stats.trades / weeks if weeks > 0 else 0.0,
        win_rate=stats.win_rate,
        avg_r=stats.avg_r,
        total_r=stats.total_r if stats.trades else 0.0,
        max_dd_r=stats.max_dd_r if stats.trades else 0.0,
        by_session=by_session,
        elapsed_s=london.elapsed_s + ny.elapsed_s,
        cached=london.cached and ny.cached,
        trade_list=tuple(trades),
    )

def render_range_preset_diff(cfg: Config, names: Sequence[str] = ()) -> str:
    """Text of what each preset changes against ``base``."""
    chosen = list(names) or range_preset_names(cfg)
    base = cfg.range_breakout
    lines = ["RANGE-BREAKOUT PRESETS (differences from 'base')", ""]
    for name in chosen:
        preset = cfg.range_breakout.presets[name]
        lines.append(f"{name}: {preset.description}")
        applied = apply_range_preset(cfg, name).range_breakout
        if name == "base":
            lines.append("  (identical to base)")
            lines.append("")
            continue
        diffs: list[tuple[str, str, str]] = []

        def walk(a: Any, b: Any, path: str) -> None:
            if isinstance(a, dict) and isinstance(b, dict):
                for key in sorted(set(a) | set(b)):
                    walk(a.get(key), b.get(key), f"{path}.{key}" if path else key)
                return
            if isinstance(a, list) and isinstance(b, list):
                if a != b:
                    diffs.append((path, repr(a), repr(b)))
                return
            if a != b:
                diffs.append((path, repr(a), repr(b)))

        walk(base.model_dump(mode="python"), applied.model_dump(mode="python"), "")
        # drop the nested presets map from the diff
        diffs = [(p, s, t) for p, s, t in diffs if not p.startswith("presets")]
        if not diffs:
            lines.append("  (identical to base)")
        else:
            width = max(len(p) for p, _, _ in diffs)
            lines.append(f"  {'setting'.ljust(width)}  {'base':>12}  {name:>12}")
            for path, left, right in diffs:
                lines.append(f"  {path.ljust(width)}  {left:>12}  {right:>12}")
        lines.append("")
    lines.append("The DEMO guard is not a setting: no range-breakout path places live orders.")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------- simulation
def simulate_market_position(
    arr: MarketArrays,
    fill_index: int,
    direction: Direction,
    fill_price: float,
    sl: float,
    tp: float,
    *,
    force_exit_index: Optional[int],
) -> tuple[bool, int, float, str]:
    """Walk M1 from the fill bar; SL wins ties. Optional ``force_exit_index`` flats at that bar's open.

    Returns ``(finished, exit_index, exit_price, outcome)``.
    """
    long = direction == "long"
    total = len(arr)
    last = total - 1 if force_exit_index is None else min(force_exit_index, total - 1)
    for k in range(fill_index, last + 1):
        if force_exit_index is not None and k == force_exit_index and k > fill_index:
            # time exit at the open of the force bar (bid for long, ask for short)
            if long:
                return True, k, float(arr.open[k]), "time"
            return True, k, float(arr.open[k] + arr.spread[k]), "time"
        spr = arr.spread[k]
        if long:
            sl_hit = arr.low[k] <= sl + _EPS
            tp_hit = arr.high[k] >= tp - _EPS
        else:
            sl_hit = arr.high[k] + spr >= sl - _EPS
            tp_hit = arr.low[k] + spr <= tp + _EPS
        if sl_hit:
            if long:
                exit_price = min(sl, arr.open[k]) if k > fill_index else sl
            else:
                exit_price = max(sl, arr.open[k] + spr) if k > fill_index else sl
            return True, k, float(exit_price), "loss"
        if tp_hit:
            return True, k, float(tp), "win"
    if force_exit_index is not None and fill_index == force_exit_index:
        # filled on the force bar itself: flat immediately at fill (degenerate)
        return True, fill_index, float(fill_price), "time"
    return False, -1, 0.0, ""


def _signal_to_trade(
    number: int,
    signal: RangeBreakoutSignal,
    arr: MarketArrays,
    cfg: Config,
    *,
    lot: float,
) -> Optional[Trade]:
    force = int(arr.index.searchsorted(signal.close_at, side="left"))
    if force >= len(arr):
        force = len(arr) - 1
    finished, exit_index, exit_price, outcome = simulate_market_position(
        arr,
        signal.m1_index,
        signal.direction,
        signal.entry,
        signal.sl,
        signal.tp,
        force_exit_index=force,
    )
    if not finished:
        return None
    pip = cfg.instrument.pip_size
    long = signal.direction == "long"
    pnl_pips = ((exit_price - signal.entry) if long else (signal.entry - exit_price)) / pip
    actual_sl_pips = abs(signal.entry - signal.sl) / pip
    spec = default_symbol_spec(cfg)
    pnl_usd, risk_usd, r_multiple = trade_money(
        lot, pnl_pips, actual_sl_pips, spec.pip_value_per_lot, cfg.backtest.commission_usd_per_lot
    )
    # Map time exits: count as win/loss by sign of R for stats that use outcome=="win"
    if outcome == "time":
        outcome = "win" if r_multiple > _BE_TOL else ("loss" if r_multiple < -_BE_TOL else "be")
    return Trade(
        number=number,
        direction=signal.direction,
        signal_time=signal.signal_time,
        entry_time=arr.index[signal.m1_index],
        exit_time=arr.index[exit_index] + pd.Timedelta(minutes=1),
        entry=signal.entry,
        sl=signal.sl,
        tp=signal.tp,
        exit_price=exit_price,
        outcome=outcome,
        be_moved=False,
        lot=lot,
        sl_pips=actual_sl_pips,
        tp_pips=signal.tp_pips,
        planned_rr=signal.rr,
        pnl_pips=pnl_pips,
        pnl_usd=pnl_usd,
        risk_usd=risk_usd,
        r_multiple=r_multiple,
        window=signal.session,
        hour_israel=int(arr.index[signal.m1_index].tz_convert(get_zoneinfo("Asia/Jerusalem")).hour),
        sweep_bonus=False,
        zone=f"range {signal.range_low:.3f}-{signal.range_high:.3f}",
    )


# ------------------------------------------------------------------------------------------------- cache / progress
def _rb_signature(rb: RangeBreakoutCfg) -> str:
    data = rb.model_dump(mode="python")
    data.pop("presets", None)
    data.pop("cache_dir", None)
    data.pop("results_dir", None)
    return json.dumps(data, sort_keys=True, default=str)


def _data_fingerprint(m1: pd.DataFrame, end: pd.Timestamp) -> str:
    values = m1[["open", "high", "low", "close"]].to_numpy(dtype="float64", copy=False)
    digest = hashlib.sha256()
    digest.update(str(len(m1)).encode())
    digest.update(str(m1.index[0].value).encode())
    digest.update(str(m1.index[-1].value).encode())
    digest.update(str(end.value).encode())
    digest.update(values[0].tobytes())
    digest.update(values[-1].tobytes())
    digest.update(values[len(values) // 2].tobytes())
    digest.update(float(values[:, 3].sum()).hex().encode())
    return digest.hexdigest()[:24]


def scan_cache_key(rb: RangeBreakoutCfg, m1: pd.DataFrame, end: pd.Timestamp) -> str:
    # v2: invalidate caches written when breakout+trend incorrectly rejected the day on the first miss.
    raw = "|".join((_rb_signature(rb), _data_fingerprint(m1, end), "rb-first-v2"))
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _fmt_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


@dataclass(frozen=True)
class RangeBreakoutRun:
    """First-part result of one range-breakout preset."""

    name: str
    signals: int
    trades: int
    trades_per_week: float
    win_rate: float
    avg_r: float
    total_r: float
    max_dd_r: float
    by_session: dict[str, dict[str, float]]
    elapsed_s: float
    cached: bool
    trade_list: tuple[Trade, ...] = ()


@dataclass
class RangeBreakoutResult:
    text: str
    runs: dict[str, RangeBreakoutRun]
    weeks: float
    results_path: Optional[Path] = None


def _session_stats(trades: Sequence[Trade], z: float = 1.96) -> dict[str, float]:
    stats = r_stats(trades, z)
    return {
        "trades": float(stats.trades),
        "win_rate": stats.win_rate,
        "avg_r": stats.avg_r,
        "total_r": stats.total_r if stats.trades else 0.0,
        "max_dd_r": stats.max_dd_r if stats.trades else 0.0,
    }


def _run_preset(
    cfg: Config,
    m1: pd.DataFrame,
    end: Optional[pd.Timestamp],
    weeks: float,
    *,
    cache_dir: Path,
    use_cache: bool,
    start: Optional[pd.Timestamp] = None,
) -> tuple[list[RangeBreakoutSignal], list[Trade], bool, float]:
    rb = cfg.range_breakout
    # Cache is only for the first-part lab (end set, start None).
    key = scan_cache_key(rb, m1, end) if (use_cache and end is not None and start is None) else ""
    cache_path = cache_dir / f"{key}.pkl" if key else cache_dir / "_unused.pkl"
    started = time.monotonic()
    cached = False
    signals: list[RangeBreakoutSignal]
    if use_cache and key and cache_path.is_file():
        with cache_path.open("rb") as handle:
            signals = pickle.load(handle)
        cached = True
    else:
        signals = collect_signals(
            m1,
            rb,
            pip_size=cfg.instrument.pip_size,
            point_size=cfg.instrument.point_size,
            simulated_spread_pips=cfg.csv_data.simulated_spread_pips,
            trading_weekdays=set(cfg.session.trading_days),
            start=start,
            end=end,
        )
        if use_cache and key:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp")
            with tmp.open("wb") as handle:
                pickle.dump(signals, handle, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(cache_path)

    margin = cfg.study.costs.spread_safety_margin_pips * cfg.instrument.pip_size
    base = MarketArrays.from_frame(m1, cfg)
    arrays = MarketArrays(
        index=base.index,
        open=base.open,
        high=base.high,
        low=base.low,
        close=base.close,
        spread=base.spread + margin,
    )
    # Fixed 0.01 lot lab sizing (R is scale-free); risk caps of the engulfing strategy are not applied here.
    lot = cfg.csv_data.volume_min
    trades: list[Trade] = []
    for signal in signals:
        trade = _signal_to_trade(len(trades) + 1, signal, arrays, cfg, lot=lot)
        if trade is not None:
            trades.append(trade)
    return signals, trades, cached, time.monotonic() - started


def _rows(runs: dict[str, RangeBreakoutRun], order: Sequence[str], minimum: int, weeks: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name in order:
        if name not in runs:
            continue
        run = runs[name]
        flag = "*" if run.trades < minimum else ""
        rows.append(
            {
                "preset": name,
                "session": "ALL",
                "trades": run.trades,
                "trades_per_week": round(run.trades_per_week, 4),
                "win_rate_pct": None if math.isnan(run.win_rate) else round(run.win_rate, 2),
                "avg_r": None if math.isnan(run.avg_r) else round(run.avg_r, 4),
                "total_r": round(run.total_r, 4),
                "max_dd_r": round(run.max_dd_r, 4),
                "low_sample": run.trades < minimum,
                "elapsed_s": round(run.elapsed_s, 3),
                "cached": run.cached,
                "flag": flag,
            }
        )
        for session, stats in run.by_session.items():
            rows.append(
                {
                    "preset": name,
                    "session": session,
                    "trades": int(stats["trades"]),
                    "trades_per_week": round(stats["trades"] / weeks, 4),
                    "win_rate_pct": None if math.isnan(stats["win_rate"]) else round(stats["win_rate"], 2),
                    "avg_r": None if math.isnan(stats["avg_r"]) else round(stats["avg_r"], 4),
                    "total_r": round(stats["total_r"], 4),
                    "max_dd_r": round(stats["max_dd_r"], 4),
                    "low_sample": stats["trades"] < minimum,
                    "elapsed_s": round(run.elapsed_s, 3),
                    "cached": run.cached,
                    "flag": "*" if stats["trades"] < minimum else "",
                }
            )
    return rows



def write_range_breakout_csv(path: Path, runs: dict[str, RangeBreakoutRun], order: Sequence[str], minimum: int, weeks: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_rows(runs, order, minimum, weeks)).to_csv(path, index=False)
    return path


def run_range_breakout(
    cfg: Config,
    m1: pd.DataFrame,
    names: Sequence[str] = (),
    *,
    notes: Sequence[str] = (),
    jobs: int = 1,
    batch_size: int = 3,
    cache_dir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    use_cache: bool = True,
    progress: Optional[Callable[[str], None]] = None,
) -> RangeBreakoutResult:
    """Run the range-breakout lab on the FIRST part of the study split only."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if jobs < 1:
        raise ValueError("jobs must be >= 1")
    say = progress or (lambda _msg: None)
    chosen = list(names) or range_preset_names(cfg)
    for name in chosen:
        if name not in cfg.range_breakout.presets:
            raise ValueError(f"unknown range-breakout preset {name!r}")
    # When NY lab presets are present, also run frozen London trend for the combined row.
    ny_in_run = [n for n in chosen if _is_ny_lab_preset(n)]
    want_combined = bool(ny_in_run) and LONDON_TREND_PRESET in cfg.range_breakout.presets
    run_order = list(chosen)
    if want_combined and LONDON_TREND_PRESET not in run_order:
        run_order.append(LONDON_TREND_PRESET)

    boundary = split_boundary(m1, cfg)
    end = boundary - pd.Timedelta(nanoseconds=1)
    weeks = (boundary - m1.index[0]) / pd.Timedelta(days=7)
    israel = get_zoneinfo(cfg.session.timezone)
    minimum = cfg.backtest.min_trades_for_confidence
    z = cfg.study.statistics.confidence_z
    if cache_dir is None:
        cache_dir = cfg.root / cfg.range_breakout.cache_dir
    results_path = (results_dir / f"range_breakout_{date.today():%Y%m%d}.csv") if results_dir is not None else None

    total = len(run_order)
    done = 0
    started_all = time.monotonic()
    runs: dict[str, RangeBreakoutRun] = {}

    def tick(message: str) -> None:
        nonlocal done
        done += 1
        elapsed = time.monotonic() - started_all
        pct = 100.0 * done / total
        remaining = 0.0 if done == 0 else elapsed / done * (total - done)
        say(f"[{done}/{total} {pct:5.1f}%] {message} | elapsed {_fmt_duration(elapsed)} | ETA {_fmt_duration(remaining)}")

    def one(name: str) -> RangeBreakoutRun:
        variant = apply_range_preset(cfg, name)
        signals, trades, cached, elapsed = _run_preset(
            variant, m1, end, weeks, cache_dir=cache_dir, use_cache=use_cache
        )
        stats = r_stats(trades, z)
        by_session: dict[str, dict[str, float]] = {}
        sessions = sorted({t.window for t in trades})
        for session in sessions:
            by_session[session] = _session_stats([t for t in trades if t.window == session], z)
        return RangeBreakoutRun(
            name=name,
            signals=len(signals),
            trades=stats.trades,
            trades_per_week=stats.trades / weeks,
            win_rate=stats.win_rate,
            avg_r=stats.avg_r,
            total_r=stats.total_r if stats.trades else 0.0,
            max_dd_r=stats.max_dd_r if stats.trades else 0.0,
            by_session=by_session,
            elapsed_s=elapsed,
            cached=cached,
            trade_list=tuple(trades),
        )

    batches = [run_order[i : i + batch_size] for i in range(0, len(run_order), batch_size)]
    say(
        f"range-breakout FIRST {cfg.study.split.first_fraction * 100:.0f}% only "
        f"({m1.index[0].tz_convert(israel):%Y-%m-%d} .. {(boundary - pd.Timedelta(days=1)).tz_convert(israel):%Y-%m-%d} Israel, "
        f"{weeks:.1f} weeks); hold-out not scanned"
    )
    for batch_number, batch in enumerate(batches, start=1):
        say(f"batch {batch_number}/{len(batches)}: {', '.join(batch)}")
        if jobs > 1 and len(batch) > 1:
            # Parallel presets: each worker loads its own copy of m1 via pickle of the task args.
            # Keep jobs modest; the frame is shared by the OS page cache after the first load in practice.
            with ProcessPoolExecutor(max_workers=min(jobs, len(batch))) as pool:
                parts = list(pool.map(_parallel_preset_job, [(cfg, m1, end, weeks, cache_dir, use_cache, n) for n in batch]))
            for run in parts:
                runs[run.name] = run
                tick(
                    f"preset {run.name}: {run.signals} signals, {run.trades} trades, {_fmt_duration(run.elapsed_s)}"
                    + (" (cache)" if run.cached else "")
                )
        else:
            for name in batch:
                run = one(name)
                runs[name] = run
                tick(
                    f"preset {name}: {run.signals} signals, {run.trades} trades, {_fmt_duration(run.elapsed_s)}"
                    + (" (cache)" if run.cached else "")
                )
        finished = [n for n in run_order if n in runs]
        if results_path is not None:
            write_range_breakout_csv(results_path, runs, finished, minimum, weeks)
            say(f"wrote {results_path.name} ({len(finished)} preset(s) so far)")
        table = pd.DataFrame([r for r in _rows(runs, batch, minimum, weeks) if r["session"] == "ALL"]).to_string(index=False)
        header = f"batch {batch_number}/{len(batches)} results:"
        say(header)
        print(header)
        print(table)
        print()

    report_order = list(chosen)
    combined_name: Optional[str] = None
    best_ny: Optional[str] = None
    if want_combined and LONDON_TREND_PRESET in runs:
        best_ny = _best_ny_preset(runs, ny_in_run)
        if best_ny is not None:
            combined_name = f"london_trend+{best_ny}"
            runs[combined_name] = _combined_run(
                combined_name, runs[LONDON_TREND_PRESET], runs[best_ny], weeks, z
            )
            if LONDON_TREND_PRESET not in report_order:
                report_order.append(LONDON_TREND_PRESET)
            report_order.append(combined_name)

    if results_path is not None:
        write_range_breakout_csv(results_path, runs, report_order, minimum, weeks)

    lines = list(notes)
    lines.append(
        f"RANGE BREAKOUT {cfg.instrument.symbol}: FIRST {cfg.study.split.first_fraction * 100:.0f}% only - "
        f"{m1.index[0].tz_convert(israel):%Y-%m-%d} .. {(boundary - pd.Timedelta(days=1)).tz_convert(israel):%Y-%m-%d} (Israel), "
        f"{weeks:.1f} weeks; the hold-out is not scanned and not printed"
    )
    lines += ["", render_range_preset_diff(cfg, [n for n in report_order if n in cfg.range_breakout.presets]), ""]
    header = ["preset", "trades", "trades/week", "win%", "avg R", "total R", "max DD R", "sessions"]
    grid: list[list[str]] = []
    for name in report_order:
        run = runs[name]
        flag = "*" if run.trades < minimum else ""
        sess = ", ".join(
            f"{s}={int(v['trades'])}t/{(v['avg_r'] if not math.isnan(v['avg_r']) else float('nan')):+.2f}R"
            for s, v in run.by_session.items()
        ) or "-"
        grid.append(
            [
                name,
                f"{run.trades}{flag}",
                f"{run.trades_per_week:.2f}",
                "-" if math.isnan(run.win_rate) else f"{run.win_rate:.1f}",
                "-" if math.isnan(run.avg_r) else f"{run.avg_r:+.3f}",
                f"{run.total_r:+.2f}",
                f"{run.max_dd_r:.2f}",
                sess,
            ]
        )
    widths = [max(len(r[c]) for r in [header] + grid) for c in range(len(header))]

    def fmt(values: list[str]) -> str:
        return "  ".join(v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(values, widths)))

    lines += [fmt(header), "  ".join("-" * w for w in widths)]
    lines += [fmt(row) for row in grid]
    if best_ny is not None and combined_name is not None:
        lines.append(
            f"combined: {LONDON_TREND_PRESET} + best NY '{best_ny}' "
            f"(ranked by trades/week, then lower max DD R) -> {combined_name}"
        )
    for name in report_order:
        if runs[name].trades < minimum:
            lines.append(f"fewer than 30 trades: {name} has {runs[name].trades} trades - too few to conclude anything.")
    lines += [
        f"* = fewer than {minimum} trades.",
        "Costs: SPREAD column + study safety margin + commission (same net model as the engulfing study).",
        "R:R below 1.0 needs a win rate above 50% to break even after spread.",
        "No live execution path: the DEMO guard in the broker is unchanged and this command never places orders.",
        f"Scan cache: {cache_dir if use_cache else '(disabled)'}.",
    ]
    return RangeBreakoutResult("\n".join(lines), runs, weeks, results_path)


def _parallel_preset_job(
    args: tuple[Config, pd.DataFrame, pd.Timestamp, float, Path, bool, str],
) -> RangeBreakoutRun:
    cfg, m1, end, weeks, cache_dir, use_cache, name = args
    variant = apply_range_preset(cfg, name)
    signals, trades, cached, elapsed = _run_preset(
        variant, m1, end, weeks, cache_dir=cache_dir, use_cache=use_cache
    )
    stats = r_stats(trades, cfg.study.statistics.confidence_z)
    by_session = {
        session: _session_stats([t for t in trades if t.window == session], cfg.study.statistics.confidence_z)
        for session in sorted({t.window for t in trades})
    }
    return RangeBreakoutRun(
        name=name,
        signals=len(signals),
        trades=stats.trades,
        trades_per_week=stats.trades / weeks,
        win_rate=stats.win_rate,
        avg_r=stats.avg_r,
        total_r=stats.total_r if stats.trades else 0.0,
        max_dd_r=stats.max_dd_r if stats.trades else 0.0,
        by_session=by_session,
        elapsed_s=elapsed,
        cached=cached,
        trade_list=tuple(trades),
    )




# ------------------------------------------------------------------------------------------------- one-shot hold-out
HOLDOUT_LOCK_NAME = "holdout_lock.json"
HOLDOUT_PRESET = "trend_m15_ema50"


class HoldoutLockError(RuntimeError):
    """Raised when the one-shot hold-out lock already exists (no bypass)."""


def holdout_lock_path(results_dir: Path) -> Path:
    return results_dir / HOLDOUT_LOCK_NAME


def config_hash(cfg: Config) -> str:
    """Hash of the applied range-breakout settings (presets map excluded)."""
    return hashlib.sha256(_rb_signature(cfg.range_breakout).encode()).hexdigest()[:32]


def data_fingerprint_full(m1: pd.DataFrame, boundary: pd.Timestamp) -> str:
    """Fingerprint of the whole export plus the study split boundary."""
    return _data_fingerprint(m1, boundary)


def write_holdout_lock(
    results_dir: Path,
    *,
    preset: str,
    config_hash_value: str,
    data_fingerprint: str,
    timestamp: Optional[str] = None,
) -> Path:
    """Create the one-shot lock. Raises :class:`HoldoutLockError` if it already exists."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = holdout_lock_path(results_dir)
    if path.is_file():
        raise HoldoutLockError(
            f"hold-out already used: {path} exists. "
            "The one-shot lock refuses a second run (no bypass flag)."
        )
    payload = {
        "preset": preset,
        "config_hash": config_hash_value,
        "data_fingerprint": data_fingerprint,
        "timestamp": timestamp or pd.Timestamp.now(tz="UTC").isoformat(),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _period_stats(trades: Sequence[Trade], weeks: float, z: float) -> dict[str, float]:
    stats = r_stats(trades, z)
    return {
        "trades": float(stats.trades),
        "trades_per_week": stats.trades / weeks if weeks > 0 else 0.0,
        "win_rate": stats.win_rate,
        "avg_r": stats.avg_r,
        "total_r": stats.total_r if stats.trades else 0.0,
        "max_dd_r": stats.max_dd_r if stats.trades else 0.0,
    }


def _monthly_total_r(trades: Sequence[Trade], timezone: str) -> list[tuple[str, float]]:
    """Israel calendar months of the exit → sum of R (hold-out months only)."""
    if not trades:
        return []
    zone = get_zoneinfo(timezone)
    frame = pd.DataFrame(
        {
            "month": [t.exit_time.tz_convert(zone).strftime("%Y-%m") for t in trades],
            "r": [t.r_multiple for t in trades],
        }
    )
    grouped = frame.groupby("month", sort=True)["r"].sum()
    return [(str(month), float(total)) for month, total in grouped.items()]


def _fmt_stat(value: float, digits: int = 3, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


@dataclass
class HoldoutResult:
    """One-shot hold-out evaluation of a frozen range-breakout preset."""

    text: str
    preset: str
    boundary: pd.Timestamp
    first: dict[str, float]
    last: dict[str, float]
    monthly_r: list[tuple[str, float]]
    lock_path: Path
    results_path: Path
    first_trades: tuple[Trade, ...]
    last_trades: tuple[Trade, ...]


def run_range_breakout_holdout(
    cfg: Config,
    m1: pd.DataFrame,
    preset: str = HOLDOUT_PRESET,
    *,
    notes: Sequence[str] = (),
    results_dir: Optional[Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> HoldoutResult:
    """Evaluate one frozen preset on the LAST 30%, compare with the first 70%, one-shot lock.

    Writes ``results/holdout_lock.json`` before running; refuses if the lock already exists.
    There is no flag that bypasses the lock. No live path; DEMO guard unchanged.
    """
    say = progress or (lambda _msg: None)
    if preset not in cfg.range_breakout.presets:
        raise ValueError(f"unknown range-breakout preset {preset!r}")
    if results_dir is None:
        results_dir = cfg.root / cfg.range_breakout.results_dir

    variant = apply_range_preset(cfg, preset)
    boundary = split_boundary(m1, cfg)
    first_end = boundary - pd.Timedelta(nanoseconds=1)
    last_start = boundary
    first_weeks = (boundary - m1.index[0]) / pd.Timedelta(days=7)
    last_weeks = (m1.index[-1] - boundary) / pd.Timedelta(days=7)
    israel = get_zoneinfo(cfg.session.timezone)
    z = cfg.study.statistics.confidence_z
    minimum = cfg.backtest.min_trades_for_confidence

    cfg_hash = config_hash(variant)
    data_fp = data_fingerprint_full(m1, boundary)
    lock_path = write_holdout_lock(
        results_dir,
        preset=preset,
        config_hash_value=cfg_hash,
        data_fingerprint=data_fp,
    )
    say(f"wrote one-shot lock {lock_path}")

    cache_dir = cfg.root / cfg.range_breakout.cache_dir
    say(f"running frozen preset '{preset}' on the FIRST {cfg.study.split.first_fraction * 100:.0f}% (comparison only) ...")
    _sig_f, first_trades, _, _ = _run_preset(
        variant, m1, first_end, first_weeks, cache_dir=cache_dir, use_cache=False, start=None
    )
    say(f"running frozen preset '{preset}' on the LAST {(1 - cfg.study.split.first_fraction) * 100:.0f}% (hold-out) ...")
    _sig_l, last_trades, _, _ = _run_preset(
        variant, m1, None, last_weeks, cache_dir=cache_dir, use_cache=False, start=last_start
    )

    first = _period_stats(first_trades, first_weeks, z)
    last = _period_stats(last_trades, last_weeks, z)
    monthly = _monthly_total_r(last_trades, cfg.session.timezone)

    # CSV: summary rows + monthly hold-out rows
    rows: list[dict[str, object]] = []
    for label, stats, weeks in (("first_70", first, first_weeks), ("last_30", last, last_weeks)):
        rows.append(
            {
                "row": label,
                "preset": preset,
                "trades": int(stats["trades"]),
                "trades_per_week": round(stats["trades_per_week"], 4),
                "win_rate_pct": None if math.isnan(stats["win_rate"]) else round(stats["win_rate"], 2),
                "avg_r": None if math.isnan(stats["avg_r"]) else round(stats["avg_r"], 4),
                "total_r": round(stats["total_r"], 4),
                "max_dd_r": round(stats["max_dd_r"], 4),
                "weeks": round(weeks, 4),
                "month": "",
            }
        )
    for month, total in monthly:
        rows.append(
            {
                "row": "holdout_month",
                "preset": preset,
                "trades": "",
                "trades_per_week": "",
                "win_rate_pct": "",
                "avg_r": "",
                "total_r": round(total, 4),
                "max_dd_r": "",
                "weeks": "",
                "month": month,
            }
        )
    results_path = results_dir / f"holdout_{preset}.csv"
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(results_path, index=False)

    avg_pos = (not math.isnan(last["avg_r"])) and last["avg_r"] > 0
    enough = last["trades"] >= minimum
    lines = list(notes)
    lines.append(
        f"RANGE-BREAKOUT HOLD-OUT (one-shot) preset={preset}: split at Israel midnight "
        f"{boundary.tz_convert(israel):%Y-%m-%d}; costs = SPREAD + safety margin + commission; no live path"
    )
    lines.append(f"lock: {lock_path} (config_hash={cfg_hash}, data_fingerprint={data_fp})")
    lines.append("")
    header = ["period", "trades", "trades/week", "win%", "avg R", "total R", "max DD R"]
    grid = [
        [
            f"FIRST {cfg.study.split.first_fraction * 100:.0f}%",
            str(int(first["trades"])),
            f"{first['trades_per_week']:.2f}",
            _fmt_stat(first["win_rate"], 1),
            _fmt_stat(first["avg_r"], 3, signed=True),
            _fmt_stat(first["total_r"], 2, signed=True),
            _fmt_stat(first["max_dd_r"], 2),
        ],
        [
            f"LAST {(1 - cfg.study.split.first_fraction) * 100:.0f}% (hold-out)",
            str(int(last["trades"])),
            f"{last['trades_per_week']:.2f}",
            _fmt_stat(last["win_rate"], 1),
            _fmt_stat(last["avg_r"], 3, signed=True),
            _fmt_stat(last["total_r"], 2, signed=True),
            _fmt_stat(last["max_dd_r"], 2),
        ],
    ]
    widths = [max(len(r[c]) for r in [header] + grid) for c in range(len(header))]

    def fmt(values: list[str]) -> str:
        return "  ".join(v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(values, widths)))

    lines += [fmt(header), "  ".join("-" * w for w in widths)]
    lines += [fmt(row) for row in grid]
    lines += ["", "HOLD-OUT total R by Israel exit month:"]
    if not monthly:
        lines.append("  (no trades)")
    else:
        for month, total in monthly:
            lines.append(f"  {month}  {_fmt_stat(total, 2, signed=True)} R")
    lines.append("")
    lines.append(
        f"Hold-out average R is {'POSITIVE' if avg_pos else 'NOT positive'} "
        f"({_fmt_stat(last['avg_r'], 3, signed=True)})."
    )
    lines.append(
        f"Hold-out trade count is {'at least' if enough else 'BELOW'} {minimum} "
        f"({int(last['trades'])} trades)."
    )
    lines.append(f"Wrote {results_path}")
    lines.append("The DEMO guard is unchanged; this command never places orders.")
    return HoldoutResult(
        "\n".join(lines),
        preset,
        boundary,
        first,
        last,
        monthly,
        lock_path,
        results_path,
        tuple(first_trades),
        tuple(last_trades),
    )


__all__ = [
    "HOLDOUT_LOCK_NAME",
    "HOLDOUT_PRESET",
    "LONDON_TREND_PRESET",
    "NY_LAB_PREFIX",
    "HoldoutLockError",
    "HoldoutResult",
    "RangeBreakoutResult",
    "RangeBreakoutRun",
    "apply_range_preset",
    "config_hash",
    "data_fingerprint_full",
    "holdout_lock_path",
    "ny_lab_preset_names",
    "range_preset_names",
    "render_range_preset_diff",
    "run_range_breakout",
    "run_range_breakout_holdout",
    "simulate_market_position",
    "write_holdout_lock",
]
