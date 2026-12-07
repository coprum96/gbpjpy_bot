"""New York Israel-session research: chronological 60/20/20 with a small candidate set.

Train + validation are used for selection. The final 20% hold-out is never scanned by
``ny-research``; ``ny-holdout`` evaluates one frozen preset once (per-preset lock).
Does not touch the London freeze (``trend_m15_ema50``) or ``demo-run``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Optional, Sequence

import pandas as pd

from gbpjpy_bot.backtest.engine import Trade
from gbpjpy_bot.backtest.range_breakout_study import (
    HoldoutLockError,
    apply_range_preset,
    config_hash,
    _period_stats,
    _run_preset,
)
from gbpjpy_bot.config import Config
from gbpjpy_bot.timeutils import get_zoneinfo


@dataclass(frozen=True)
class SplitBounds:
    """UTC Israel-midnight boundaries for train / validation / hold-out."""

    train_end: pd.Timestamp
    validation_end: pd.Timestamp
    first: pd.Timestamp
    last: pd.Timestamp

    @property
    def holdout_start(self) -> pd.Timestamp:
        return self.validation_end


def three_way_boundaries(
    m1: pd.DataFrame,
    timezone: str,
    *,
    train_fraction: float,
    validation_fraction: float,
) -> SplitBounds:
    """Chronological 60/20/20-style split; boundaries snapped down to Israel midnight UTC."""
    if m1.empty:
        raise ValueError("M1 data is empty")
    zone = get_zoneinfo(timezone)
    first, last = m1.index[0], m1.index[-1]
    span = last - first
    train_raw = first + span * train_fraction
    val_raw = first + span * (train_fraction + validation_fraction)
    train_end = train_raw.tz_convert(zone).normalize().tz_convert("UTC")
    validation_end = val_raw.tz_convert(zone).normalize().tz_convert("UTC")
    if not (first < train_end < validation_end < last):
        raise ValueError(
            "data span is too short for a chronological train/validation/hold-out split "
            f"(first={first}, train_end={train_end}, validation_end={validation_end}, last={last})"
        )
    return SplitBounds(train_end=train_end, validation_end=validation_end, first=first, last=last)


@dataclass(frozen=True)
class PeriodStats:
    trades: int
    win_rate: float
    avg_r: float
    total_r: float
    max_dd_r: float


@dataclass(frozen=True)
class PresetSplitResult:
    name: str
    family: str
    train: PeriodStats
    validation: PeriodStats
    accepted: bool
    reject_reason: str
    train_trades: tuple[Trade, ...]
    validation_trades: tuple[Trade, ...]


@dataclass
class NyResearchResult:
    text: str
    summary_md: str
    presets_tested: int
    accepted: tuple[str, ...]
    rows: tuple[dict[str, object], ...]
    reports_dir: Path
    trades_csv: Path
    summary_path: Path
    bounds: SplitBounds


def _family_of(name: str) -> str:
    if "sweep" in name or "fade" in name:
        return "liquidity_sweep_return"
    if "pullback" in name or "retest" in name:
        return "london_trend_pullback"
    if "london" in name:
        return "london_trend_breakout"
    return "pre_ny_range_breakout"


def _to_period_stats(raw: dict[str, float]) -> PeriodStats:
    return PeriodStats(
        trades=int(raw["trades"]),
        win_rate=float(raw["win_rate"]),
        avg_r=float(raw["avg_r"]),
        total_r=float(raw["total_r"]),
        max_dd_r=float(raw["max_dd_r"]),
    )


def _stats_from_trades(trades: Sequence[Trade], z: float) -> PeriodStats:
    weeks = 1.0  # unused for selection; r_stats does not need weeks
    return _to_period_stats(_period_stats(trades, weeks, z))


def select_preset(train: PeriodStats, validation: PeriodStats, min_trades: int) -> tuple[bool, str]:
    """Accept only if train and validation are both positive in total R and sample is large enough."""
    total = train.trades + validation.trades
    if total < min_trades:
        return False, f"trades train+val={total} < {min_trades}"
    if train.total_r <= 0:
        return False, f"train total_r={train.total_r:.3f} not positive"
    if validation.total_r <= 0:
        return False, f"validation total_r={validation.total_r:.3f} not positive"
    return True, ""


def _fmt(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}f}"


def _row(name: str, family: str, split: str, stats: PeriodStats, accepted: bool, reason: str) -> dict[str, object]:
    return {
        "preset": name,
        "family": family,
        "split": split,
        "trades": stats.trades,
        "win_rate_pct": None if math.isnan(stats.win_rate) else round(stats.win_rate, 2),
        "avg_r": None if math.isnan(stats.avg_r) else round(stats.avg_r, 4),
        "total_r": round(stats.total_r, 4),
        "max_dd_r": round(stats.max_dd_r, 4),
        "accepted": accepted if split == "selection" else "",
        "reject_reason": reason if split == "selection" else "",
    }


def _trade_rows(preset: str, split: str, trades: Sequence[Trade]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for trade in trades:
        rows.append(
            {
                "preset": preset,
                "split": split,
                "number": trade.number,
                "direction": trade.direction,
                "signal_time": trade.signal_time.isoformat(),
                "entry_time": trade.entry_time.isoformat(),
                "exit_time": trade.exit_time.isoformat(),
                "entry": trade.entry,
                "sl": trade.sl,
                "tp": trade.tp,
                "exit_price": trade.exit_price,
                "outcome": trade.outcome,
                "r_multiple": round(trade.r_multiple, 6),
                "pnl_pips": round(trade.pnl_pips, 4),
                "window": trade.window,
                "zone": trade.zone,
            }
        )
    return rows


def _render_table(results: Sequence[PresetSplitResult], presets_tested: int) -> str:
    lines = [
        f"NY research — presets tested: {presets_tested} (discount for multiple testing)",
        "",
        f"{'preset':<32} {'split':<12} {'n':>5} {'win%':>7} {'avgR':>8} {'totR':>8} {'maxDD':>8}  decision",
        "-" * 100,
    ]
    for item in results:
        for label, stats in (("train", item.train), ("validation", item.validation)):
            decision = ""
            if label == "validation":
                decision = "ACCEPT" if item.accepted else f"REJECT ({item.reject_reason})"
            lines.append(
                f"{item.name:<32} {label:<12} {stats.trades:5d} "
                f"{_fmt(stats.win_rate, 1):>7} {_fmt(stats.avg_r):>8} {_fmt(stats.total_r):>8} "
                f"{_fmt(stats.max_dd_r):>8}  {decision}"
            )
        lines.append("")
    accepted = [r.name for r in results if r.accepted]
    lines.append(f"Accepted on train+validation: {', '.join(accepted) if accepted else '(none)'}")
    lines.append("Hold-out was NOT run. Use `ny-holdout --preset <name>` once per frozen preset.")
    return "\n".join(lines)


def _render_markdown(
    results: Sequence[PresetSplitResult],
    *,
    presets_tested: int,
    bounds: SplitBounds,
    session_name: str,
    min_trades: int,
) -> str:
    lines = [
        "# NY research — train / validation",
        "",
        f"- Session: `{session_name}` (Israel clocks; DST via Asia/Jerusalem; UTC internally).",
        f"- Split: train `< {bounds.train_end.isoformat()}`, "
        f"validation `[{bounds.train_end.isoformat()}, {bounds.validation_end.isoformat()})`, "
        f"hold-out `>= {bounds.validation_end.isoformat()}` (locked, not run here).",
        f"- Presets tested: **{presets_tested}** (use this N when discounting for multiple testing).",
        f"- Selection: total R > 0 on **both** train and validation, and train+val trades ≥ {min_trades}.",
        "- Costs: same as London range-breakout lab (spread + safety margin on every trade).",
        "- `ny_fade` is not treated as a prior winner; fade appears only as `research_ny_sweep*` under these rules.",
        "",
        "| preset | family | split | trades | win% | avg R | total R | max DD R |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        for label, stats in (("train", item.train), ("validation", item.validation)):
            wr = "-" if math.isnan(stats.win_rate) else f"{stats.win_rate:.1f}"
            lines.append(
                f"| `{item.name}` | {item.family} | {label} | {stats.trades} | {wr} | "
                f"{_fmt(stats.avg_r)} | {_fmt(stats.total_r)} | {_fmt(stats.max_dd_r)} |"
            )
    lines.append("")
    lines.append("## Selection")
    lines.append("")
    for item in results:
        mark = "ACCEPT" if item.accepted else f"REJECT — {item.reject_reason}"
        lines.append(f"- `{item.name}`: **{mark}**")
    lines.append("")
    lines.append("Hold-out was not evaluated in this run.")
    lines.append("")
    return "\n".join(lines)


def run_ny_research(
    cfg: Config,
    m1: pd.DataFrame,
    *,
    notes: Sequence[str] = (),
    progress: Optional[Callable[[str], None]] = None,
    reports_dir: Optional[Path] = None,
) -> NyResearchResult:
    """Scan candidates on train and validation only; write reports under ``reports/ny/``."""
    say = progress or (lambda _msg: None)
    ny = cfg.ny_research
    session_name = ny.session_name
    if session_name not in cfg.range_breakout.sessions:
        raise ValueError(f"ny_research.session_name {session_name!r} missing from range_breakout.sessions")
    candidates = list(ny.candidates)
    for name in candidates:
        if name not in cfg.range_breakout.presets:
            raise ValueError(f"unknown ny research candidate {name!r}")
        if name == "trend_m15_ema50":
            raise ValueError("refusing to use frozen London preset trend_m15_ema50 in NY research")

    bounds = three_way_boundaries(
        m1,
        cfg.session.timezone,
        train_fraction=ny.train_fraction,
        validation_fraction=ny.validation_fraction,
    )
    z = cfg.study.statistics.confidence_z
    cache_dir = cfg.root / cfg.range_breakout.cache_dir
    out_dir = reports_dir if reports_dir is not None else cfg.resolve_path(ny.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_end = bounds.train_end - pd.Timedelta(nanoseconds=1)
    val_start = bounds.train_end
    val_end = bounds.validation_end - pd.Timedelta(nanoseconds=1)
    train_weeks = (bounds.train_end - bounds.first) / pd.Timedelta(days=7)
    val_weeks = (bounds.validation_end - bounds.train_end) / pd.Timedelta(days=7)

    say(
        f"NY split train_end={bounds.train_end.isoformat()} "
        f"validation_end={bounds.validation_end.isoformat()} "
        f"(hold-out untouched); candidates={len(candidates)}"
    )

    results: list[PresetSplitResult] = []
    trade_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for name in candidates:
        say(f"running {name} on train ...")
        variant = apply_range_preset(cfg, name)
        # Ensure the research session is the one enabled even if a preset typo drifts.
        if session_name not in variant.range_breakout.sessions_enabled:
            raise ValueError(f"candidate {name!r} must enable session {session_name!r}")
        _sig_t, train_trades, _, _ = _run_preset(
            variant, m1, train_end, train_weeks, cache_dir=cache_dir, use_cache=False, start=None
        )
        say(f"running {name} on validation ...")
        _sig_v, val_trades, _, _ = _run_preset(
            variant, m1, val_end, val_weeks, cache_dir=cache_dir, use_cache=False, start=val_start
        )
        train_stats = _stats_from_trades(train_trades, z)
        val_stats = _stats_from_trades(val_trades, z)
        accepted, reason = select_preset(train_stats, val_stats, ny.min_trades_train_val)
        family = _family_of(name)
        item = PresetSplitResult(
            name=name,
            family=family,
            train=train_stats,
            validation=val_stats,
            accepted=accepted,
            reject_reason=reason,
            train_trades=tuple(train_trades),
            validation_trades=tuple(val_trades),
        )
        results.append(item)
        summary_rows.append(_row(name, family, "train", train_stats, accepted, reason))
        summary_rows.append(_row(name, family, "validation", val_stats, accepted, reason))
        summary_rows.append(_row(name, family, "selection", PeriodStats(0, float("nan"), float("nan"), 0.0, 0.0), accepted, reason))
        trade_rows.extend(_trade_rows(name, "train", train_trades))
        trade_rows.extend(_trade_rows(name, "validation", val_trades))

    presets_tested = len(results)
    text = _render_table(results, presets_tested)
    if notes:
        text = text + "\n\nNotes:\n" + "\n".join(f"- {n}" for n in notes)
    md = _render_markdown(
        results,
        presets_tested=presets_tested,
        bounds=bounds,
        session_name=session_name,
        min_trades=ny.min_trades_train_val,
    )

    trades_csv = out_dir / f"trades_{date.today():%Y%m%d}.csv"
    summary_csv = out_dir / f"summary_{date.today():%Y%m%d}.csv"
    summary_md = out_dir / f"summary_{date.today():%Y%m%d}.md"
    pd.DataFrame(trade_rows).to_csv(trades_csv, index=False)
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    summary_md.write_text(md, encoding="utf-8")
    say(f"wrote {trades_csv}")
    say(f"wrote {summary_md}")

    accepted = tuple(r.name for r in results if r.accepted)
    return NyResearchResult(
        text=text,
        summary_md=md,
        presets_tested=presets_tested,
        accepted=accepted,
        rows=tuple(summary_rows),
        reports_dir=out_dir,
        trades_csv=trades_csv,
        summary_path=summary_md,
        bounds=bounds,
    )


# ------------------------------------------------------------------------------------------------- one-shot hold-out
def ny_holdout_lock_path(reports_dir: Path, preset: str) -> Path:
    safe = preset.replace("/", "_")
    return reports_dir / f"holdout_lock_{safe}.json"


def write_ny_holdout_lock(
    reports_dir: Path,
    *,
    preset: str,
    config_hash_value: str,
    data_fingerprint: str,
    timestamp: Optional[str] = None,
) -> Path:
    """Create a per-preset one-shot lock. Raises :class:`HoldoutLockError` if it already exists."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = ny_holdout_lock_path(reports_dir, preset)
    if path.is_file():
        raise HoldoutLockError(
            f"NY hold-out already used for preset {preset!r}: {path} exists. "
            "Refuse second run (no bypass)."
        )
    payload = {
        "preset": preset,
        "config_hash": config_hash_value,
        "data_fingerprint": data_fingerprint,
        "timestamp": timestamp or pd.Timestamp.now(tz="UTC").isoformat(),
        "log": f"ny-holdout first run for {preset}",
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


@dataclass
class NyHoldoutResult:
    text: str
    preset: str
    train: PeriodStats
    validation: PeriodStats
    holdout: PeriodStats
    lock_path: Path
    results_path: Path


def run_ny_holdout(
    cfg: Config,
    m1: pd.DataFrame,
    preset: str,
    *,
    notes: Sequence[str] = (),
    progress: Optional[Callable[[str], None]] = None,
    reports_dir: Optional[Path] = None,
) -> NyHoldoutResult:
    """Evaluate one frozen NY preset on the locked hold-out once; refuse a second run for that preset."""
    say = progress or (lambda _msg: None)
    if preset not in cfg.range_breakout.presets:
        raise ValueError(f"unknown preset {preset!r}")
    if preset == "trend_m15_ema50":
        raise ValueError("refusing to run London freeze trend_m15_ema50 via ny-holdout")
    ny = cfg.ny_research
    out_dir = reports_dir if reports_dir is not None else cfg.resolve_path(ny.reports_dir)
    bounds = three_way_boundaries(
        m1,
        cfg.session.timezone,
        train_fraction=ny.train_fraction,
        validation_fraction=ny.validation_fraction,
    )
    variant = apply_range_preset(cfg, preset)
    cfg_hash = config_hash(variant)
    data_fp = f"{m1.index[0].value}:{m1.index[-1].value}:{len(m1)}:{bounds.validation_end.value}"
    lock_path = write_ny_holdout_lock(
        out_dir,
        preset=preset,
        config_hash_value=cfg_hash,
        data_fingerprint=data_fp,
    )
    say(f"wrote one-shot NY hold-out lock {lock_path}")

    z = cfg.study.statistics.confidence_z
    cache_dir = cfg.root / cfg.range_breakout.cache_dir
    train_end = bounds.train_end - pd.Timedelta(nanoseconds=1)
    val_start = bounds.train_end
    val_end = bounds.validation_end - pd.Timedelta(nanoseconds=1)
    hold_start = bounds.validation_end
    train_weeks = (bounds.train_end - bounds.first) / pd.Timedelta(days=7)
    val_weeks = (bounds.validation_end - bounds.train_end) / pd.Timedelta(days=7)
    hold_weeks = (bounds.last - bounds.validation_end) / pd.Timedelta(days=7)

    say("train (comparison) ...")
    _, train_trades, _, _ = _run_preset(variant, m1, train_end, train_weeks, cache_dir=cache_dir, use_cache=False, start=None)
    say("validation (comparison) ...")
    _, val_trades, _, _ = _run_preset(variant, m1, val_end, val_weeks, cache_dir=cache_dir, use_cache=False, start=val_start)
    say("hold-out (locked 20%) ...")
    _, hold_trades, _, _ = _run_preset(variant, m1, None, hold_weeks, cache_dir=cache_dir, use_cache=False, start=hold_start)

    train = _stats_from_trades(train_trades, z)
    validation = _stats_from_trades(val_trades, z)
    holdout = _stats_from_trades(hold_trades, z)

    rows = [
        {"row": "train", "preset": preset, **{k: getattr(train, k) for k in ("trades", "win_rate", "avg_r", "total_r", "max_dd_r")}},
        {"row": "validation", "preset": preset, **{k: getattr(validation, k) for k in ("trades", "win_rate", "avg_r", "total_r", "max_dd_r")}},
        {"row": "holdout", "preset": preset, **{k: getattr(holdout, k) for k in ("trades", "win_rate", "avg_r", "total_r", "max_dd_r")}},
    ]
    results_path = out_dir / f"holdout_{preset}_{date.today():%Y%m%d}.csv"
    pd.DataFrame(rows).to_csv(results_path, index=False)

    lines = [
        f"NY hold-out for frozen preset '{preset}' (one-shot lock written).",
        f"train:      n={train.trades} win%={_fmt(train.win_rate,1)} avgR={_fmt(train.avg_r)} totR={_fmt(train.total_r)} maxDD={_fmt(train.max_dd_r)}",
        f"validation: n={validation.trades} win%={_fmt(validation.win_rate,1)} avgR={_fmt(validation.avg_r)} totR={_fmt(validation.total_r)} maxDD={_fmt(validation.max_dd_r)}",
        f"hold-out:   n={holdout.trades} win%={_fmt(holdout.win_rate,1)} avgR={_fmt(holdout.avg_r)} totR={_fmt(holdout.total_r)} maxDD={_fmt(holdout.max_dd_r)}",
        f"lock: {lock_path}",
        f"csv:  {results_path}",
    ]
    if notes:
        lines.append("Notes: " + " | ".join(notes))
    return NyHoldoutResult(
        text="\n".join(lines),
        preset=preset,
        train=train,
        validation=validation,
        holdout=holdout,
        lock_path=lock_path,
        results_path=results_path,
    )
