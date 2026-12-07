"""Command line interface.

Commands (this step)::

    python -m gbpjpy_bot replay-at "2024-01-16 11:19"      # all 10 checklist results at an M1 candle
    python -m gbpjpy_bot make-sample                       # write the synthetic demo CSV
    python -m gbpjpy_bot compare-examples                  # bot vs the mentor's examples (examples.csv)
    python -m gbpjpy_bot backtest [--sweep]                # windows vs any_time, per window/hour, parameter sweep
    python -m gbpjpy_bot study                             # step 6: unchanged rules on a real MT5 M1 export, per window
    python -m gbpjpy_bot presets                           # exactly what medium / loose / demo_lab change vs strict
    python -m gbpjpy_bot compare-presets                   # study for all presets side by side (same 70/30 split)
    python -m gbpjpy_bot --preset demo_lab paper           # any command can run under a preset
    python -m gbpjpy_bot quick-count --presets main [--jobs N] [--batch-size 3]   # FIRST 70% only; progress + scan cache + batch CSV
    python -m gbpjpy_bot funnel --presets main             # instants / setups reaching each step, per preset (first 70%)
    python -m gbpjpy_bot range-breakout [--presets ...]    # London/Asian/NY range-breakout lab on the FIRST 70% only
    python -m gbpjpy_bot range-breakout --holdout --preset trend_m15_ema50  # one-shot LAST 30% (lock file; no second run)
    python -m gbpjpy_bot ny-research                       # NY Israel session: train+validation only (60/20; hold-out locked)
    python -m gbpjpy_bot ny-holdout --preset NAME          # one-shot NY hold-out (20%); refuse second run per preset
    python -m gbpjpy_bot funnel                            # where the decision instants die (no rule changed)
    python -m gbpjpy_bot paper                             # live engine on a simulated broker (CSV replay, any OS)
    python -m gbpjpy_bot demo-live                         # live engine on an MT5 DEMO account (Windows)
    python -m gbpjpy_bot demo-run --preset trend_m15_ema50  # DEMO live for frozen London range-breakout
    python -m gbpjpy_bot demo-run --preset trend_m15_ema50 --dry-run
    python -m gbpjpy_bot demo-report                       # demo-run CSV stats vs hold-out reference
    python -m gbpjpy_bot demo-report --weekly              # last 7 days + equity PNG vs hold-out
    python -m gbpjpy_bot notify-test                       # send a Telegram test message (env credentials)
    python -m gbpjpy_bot notify-preview                    # send one PREVIEW sample of every Telegram event type
    python -m gbpjpy_bot check-config                      # config + MT5 server time vs UTC vs Asia/Jerusalem
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from gbpjpy_bot.config import Config, load_config
from gbpjpy_bot.examples import compare_examples, format_comparison, load_examples
from gbpjpy_bot.logging_setup import configure_logging
from gbpjpy_bot.replay import (
    describe_instant,
    load_replay_candles,
    parse_user_timestamp,
    replay_at,
)
from gbpjpy_bot.strategy.checklist import format_report
from gbpjpy_bot.strategy.news import load_news

EXIT_OK = 0
EXIT_ERROR = 2


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(prog="gbpjpy-bot", description="DEMO-only GBPJPY rule-based assistant")
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml (default: search upwards)")
    parser.add_argument(
        "--preset",
        default="strict",
        help="named settings from config.yaml `presets:` (strict | medium | loose | demo_lab); default strict. "
        "The DEMO guard is hard-coded in the broker and applies under every preset.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    replay = sub.add_parser("replay-at", help="print the 10 checklist results right after an M1 candle closed")
    replay.add_argument("timestamp", help='M1 candle OPEN time, e.g. "2024-01-16 11:19" or "2024-01-16T09:19:00Z"')
    replay.add_argument(
        "--tz",
        default=None,
        help="time zone of a timestamp without offset: IANA name, 'server' or 'UTC' (default: session time zone)",
    )
    replay.add_argument("--csv", type=Path, default=None, help="M1 CSV to use instead of csv_data.m1")
    replay.add_argument("--direction", choices=("long", "short"), default=None, help="force a direction (default: H1 trend)")
    replay.add_argument("-v", "--verbose", action="store_true", help="also show INFO log lines on the console")

    compare = sub.add_parser("compare-examples", help="run every row of examples.csv and compare the bot with the mentor")
    compare.add_argument("--file", type=Path, default=None, help="examples CSV (default: examples.file)")
    compare.add_argument("--csv", type=Path, default=None, help="M1 CSV to use instead of csv_data.m1")
    compare.add_argument("--details", action="store_true", help="print the full 10-point report for every example")
    compare.add_argument("-v", "--verbose", action="store_true", help="also show INFO log lines on the console")

    bt = sub.add_parser("backtest", help="backtest on the M1 CSV: windows vs any_time, per window and hour, optional sweep")
    bt.add_argument("--csv", type=Path, default=None, help="M1 CSV to use instead of csv_data.m1")
    bt.add_argument("--mode", choices=("windows", "any_time", "both"), default="both", help="session mode(s) to run")
    bt.add_argument("--sweep", action="store_true", help="also run the min_rr / max SL / breakeven sweep")
    bt.add_argument("--start", default=None, help="first decision time (session time zone unless --tz)")
    bt.add_argument("--end", default=None, help="last decision time")
    bt.add_argument("--tz", default=None, help="time zone of --start/--end (default: session time zone)")
    bt.add_argument("--no-csv", action="store_true", help="do not write result CSV files")
    bt.add_argument("-v", "--verbose", action="store_true", help="also show INFO log lines on the console")

    study = sub.add_parser("study", help="measure the unchanged rules per trading window on a real MT5 M1 export")
    study.add_argument("--csv", type=Path, default=None, help="MT5 export (default: study.csv)")
    study.add_argument("--check-data-only", action="store_true", help="only load the file and print the data report")
    study.add_argument("--accept-data-warnings", action="store_true", help="continue despite warnings (holes inside windows, failed weekly-open check); duplicates / wrong order / bad OHLC always stop")
    study.add_argument("--no-write", action="store_true", help="do not write study_table.csv, trades and the report to study.output_dir")

    funnel = sub.add_parser("funnel", help="where do the decision instants die? per-check funnel, bug review, example rejections (no rule changed)")
    funnel.add_argument("--csv", type=Path, default=None, help="MT5 export (default: study.csv)")
    funnel.add_argument("--period", choices=("full", "first", "last"), default=None, help="default: full ('first' with --presets); first = the first 70%% only (use it to decide what to relax; keeps the hold-out untouched)")
    funnel.add_argument("--presets", "--preset", nargs="+", default=None, metavar="PRESET", dest="presets",
                        help="funnel for several presets side by side (instants / setups per step); names, or 'main' (the four main presets) / 'all'. "
                             "Writes funnel_report_<preset>.txt per preset; default period becomes 'first'")
    funnel.add_argument("--accept-data-warnings", action="store_true", help="continue despite data warnings (see study)")
    funnel.add_argument("--no-write", action="store_true", help="do not write funnel_report.txt / funnel_steps.csv / funnel_candidates.csv")

    presets_cmd = sub.add_parser("presets", help="print exactly what each preset changes against strict")
    presets_cmd.add_argument("--all", action="store_true", help="also print the single-relaxation experiment presets")

    quick = sub.add_parser("quick-count", help="candidates, trades and trades per week on the FIRST 70%% only (fast; no study, hold-out untouched)")
    quick.add_argument("--csv", type=Path, default=None, help="MT5 export (default: study.csv)")
    quick.add_argument("--presets", "--preset", nargs="+", default=None, metavar="PRESET", dest="presets",
                       help="presets to count: names, or 'main' (the four main presets) / 'all' (default: the global --preset, strict)")
    quick.add_argument("--period", choices=("first",), default="first", help="only 'first' exists: the last 30%% is never scanned here")
    quick.add_argument("--jobs", type=int, default=1, help="worker processes for scan misses and for presets inside a batch (default 1; M1 shared via memmap)")
    quick.add_argument("--batch-size", type=int, default=3, help="presets per batch; each batch is printed and written to results/ before the next (default 3)")
    quick.add_argument("--no-cache", action="store_true", help="do not read or write the scan cache under cache/quick_count/")
    quick.add_argument("--accept-data-warnings", action="store_true", help="continue despite data warnings (see study)")

    rb = sub.add_parser("range-breakout", help="range-breakout lab on the FIRST 70%% only (or --holdout for one-shot LAST 30%%); demo-only, no live path")
    rb.add_argument("--csv", type=Path, default=None, help="MT5 export (default: study.csv)")
    rb.add_argument("--presets", "--preset", nargs="+", default=None, metavar="PRESET", dest="presets",
                    help="range-breakout presets (default: all). Groups: 'all', 'ny_lab'. Use 'list' to print diffs vs base. With --holdout: exactly one frozen preset.")
    rb.add_argument("--holdout", action="store_true",
                    help="one-shot evaluation on the LAST 30%% only for one frozen preset (writes results/holdout_lock.json; refuses a second run; no bypass)")
    rb.add_argument("--period", choices=("first",), default="first", help="only 'first' exists without --holdout: the last 30%% is never scanned here")
    rb.add_argument("--jobs", type=int, default=1, help="presets to run in parallel processes (default 1; ignored with --holdout)")
    rb.add_argument("--batch-size", type=int, default=3, help="presets per batch; each batch is printed and written to results/ (default 3; ignored with --holdout)")
    rb.add_argument("--no-cache", action="store_true", help="do not read or write cache/range_breakout/ (hold-out never uses the cache)")
    rb.add_argument("--accept-data-warnings", action="store_true", help="continue despite data warnings (see study)")

    ny_res = sub.add_parser(
        "ny-research",
        help="NY Israel-session research on train+validation only (60/20); hold-out untouched; writes reports/ny/",
    )
    ny_res.add_argument("--csv", type=Path, default=None, help="MT5 export (default: study.csv)")
    ny_res.add_argument("--accept-data-warnings", action="store_true", help="continue despite data warnings (see study)")

    ny_hold = sub.add_parser(
        "ny-holdout",
        help="one-shot NY hold-out (last 20%) for one frozen research preset; per-preset lock; refuse second run",
    )
    ny_hold.add_argument(
        "--preset",
        dest="ny_holdout_preset",
        required=True,
        help="frozen NY research preset to evaluate once on the hold-out",
    )
    ny_hold.add_argument("--csv", type=Path, default=None, help="MT5 export (default: study.csv)")
    ny_hold.add_argument("--accept-data-warnings", action="store_true", help="continue despite data warnings (see study)")

    cmp_presets = sub.add_parser("compare-presets", help="study for several presets side by side (same data, same 70/30 split)")
    cmp_presets.add_argument("--csv", type=Path, default=None, help="MT5 export (default: study.csv)")
    cmp_presets.add_argument("--accept-data-warnings", action="store_true", help="continue despite data warnings (see study)")
    cmp_presets.add_argument("--only", nargs="+", default=None, metavar="PRESET", help="presets to run (default: all)")
    cmp_presets.add_argument("--jobs", type=int, default=1, help="candidate scans to run in parallel processes (default 1)")
    cmp_presets.add_argument("--no-write", action="store_true", help="do not write the report and tables")

    paper = sub.add_parser("paper", help="run the live engine on the paper broker (replays the M1 CSV)")
    paper.add_argument("--csv", type=Path, default=None, help="M1 CSV to use instead of csv_data.m1")
    paper.add_argument("--start", default=None, help="first candle to play (session time zone unless --tz); earlier = history")
    paper.add_argument("--tz", default=None, help="time zone of --start (default: session time zone)")
    paper.add_argument("--keep", action="store_true", help="keep the previous paper journal / risk state (default: start fresh)")
    paper.add_argument("-q", "--quiet", action="store_true", help="only warnings on the console")

    sub.add_parser("demo-live", help="run the live engine on the MT5 DEMO account (Windows; refuses non-demo accounts)")

    demo_run = sub.add_parser(
        "demo-run",
        help="DEMO-only live runner for frozen range-breakout preset trend_m15_ema50 (Windows + MT5; refuses non-demo)",
    )
    demo_run.add_argument(
        "--preset",
        dest="demo_rb_preset",
        default="trend_m15_ema50",
        help="range-breakout preset (default / frozen: trend_m15_ema50)",
    )
    demo_run.add_argument(
        "--dry-run",
        action="store_true",
        help="log signals and sizing but never send orders",
    )

    demo_report = sub.add_parser(
        "demo-report",
        help="print demo-run trade stats from logs/demo_trades.csv next to hold-out reference",
    )
    demo_report.add_argument(
        "--weekly",
        action="store_true",
        help="last 7 days: trades, win rate, avg/total R, max DD R, equity curve PNG, vs hold-out",
    )

    sub.add_parser(
        "notify-test",
        help="send a Telegram test message using TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from the environment",
    )
    sub.add_parser(
        "notify-preview",
        help="send one PREVIEW sample of every demo-run Telegram event type (Russian, Israel time; env credentials)",
    )

    check = sub.add_parser("check-config", help="validate the config; on Windows also compare MT5 server time with UTC")
    check.add_argument("--offline", action="store_true", help="do not contact MT5 (print the computer's clocks only)")

    sample = sub.add_parser("make-sample", help="write the synthetic demo scenario to csv_data.m1")
    sample.add_argument("--short", action="store_true", help="write the mirrored short scenario")
    sample.add_argument(
        "--outcome",
        choices=("win", "loss", "be"),
        default=None,
        help="write the 'pending' setup (checklist 10/10 at 09:20 UTC, entry level unbroken) followed by this outcome; "
        "gives `backtest` one trade to simulate",
    )
    return parser


def _cmd_replay_at(cfg: Config, args: argparse.Namespace) -> int:
    configure_logging(cfg, console_level="INFO" if args.verbose else "WARNING")
    candle_time = parse_user_timestamp(args.timestamp, cfg, args.tz)
    m1 = load_replay_candles(cfg, args.csv)
    report = replay_at(cfg, m1, candle_time, direction=args.direction)
    ctx = report.ctx

    print(f"Replay after M1 candle {describe_instant(cfg, candle_time)}")
    source = {"h1": "H1 trend", "override": "forced with --direction", "none": "none (H1 trend undefined)"}[
        ctx.direction_source
    ]
    print(f"Direction: {ctx.direction or '-'} [{source}] | last close {ctx.last_close:.3f} | spread {ctx.spread_pips:.1f} pips")
    print()
    print(format_report(report))
    return EXIT_OK


def _cmd_compare_examples(cfg: Config, args: argparse.Namespace) -> int:
    configure_logging(cfg, console_level="INFO" if args.verbose else "WARNING")
    path = args.file if args.file is not None else cfg.resolve_path(cfg.examples.file)
    examples = load_examples(path, cfg)
    if not examples:
        print(f"No examples yet in {path}. Fill in one row per mentor trade (see willem_examples/README.md).")
        return EXIT_OK
    m1 = load_replay_candles(cfg, args.csv)
    news = load_news(cfg.resolve_path(cfg.news_blackout.file), cfg.news_blackout)
    comparisons = compare_examples(cfg, m1, examples, news=news)
    print(format_comparison(cfg, comparisons, details=args.details))
    return EXIT_OK


def _cmd_backtest(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.backtest.runner import run_backtest
    from gbpjpy_bot.backtest.sweep import MODES

    configure_logging(cfg, console_level="INFO" if args.verbose else "WARNING")
    m1 = load_replay_candles(cfg, args.csv)
    news = load_news(cfg.resolve_path(cfg.news_blackout.file), cfg.news_blackout)
    start = parse_user_timestamp(args.start, cfg, args.tz) if args.start else None
    end = parse_user_timestamp(args.end, cfg, args.tz) if args.end else None
    modes = MODES if args.mode == "both" else (args.mode,)

    def progress(done: int, total: int) -> None:
        print(f"  scanned {done}/{total} engulfing candles ...", file=sys.stderr)

    out_dir = None if args.no_csv else cfg.resolve_path(cfg.backtest.output_dir)
    print(run_backtest(cfg, m1, news, modes=modes, start=start, end=end, sweep=args.sweep, out_dir=out_dir, progress=progress))
    return EXIT_OK


def _load_export(cfg: Config, args: argparse.Namespace) -> "int | tuple[pd.DataFrame, str, list[str]]":
    """Load and validate the MT5 export for ``study`` / ``funnel``.

    Returns:
        an exit code if the run must stop, otherwise ``(candles, data report text, notes)``.
    """
    from gbpjpy_bot.data.mt5_export import DataProblem, load_mt5_export

    path = args.csv if args.csv is not None else cfg.resolve_path(cfg.study.csv)
    if not path.is_file():
        print(
            f"error: MT5 export not found: {path}\n"
            "Export M1 bars of GBPJPY from MetaTrader 5 (View > Symbols > Bars > M1 > Export Bars, tab-separated: "
            "DATE TIME OPEN HIGH LOW CLOSE TICKVOL VOL SPREAD) and save it there, or pass --csv. "
            "The study never falls back to the synthetic sample data.",
            file=sys.stderr,
        )
        return EXIT_ERROR
    configure_logging(cfg, console_level="WARNING")
    try:
        m1, report = load_mt5_export(path, cfg)
    except DataProblem as exc:
        print(exc.report.render() if exc.report is not None else str(exc))
        print("\nSTOPPED: the data file has a problem that cannot be repaired automatically. Fix the export and run again.", file=sys.stderr)
        return EXIT_ERROR
    text = report.render()
    print(text)
    notes: list[str] = []
    if report.soft_problems:
        if not args.accept_data_warnings:
            print("\nSTOPPED: data warnings above. Check the export / server-time offset, or re-run with --accept-data-warnings.", file=sys.stderr)
            return EXIT_ERROR
        notes.append("DATA WARNINGS ACCEPTED BY THE USER: " + " | ".join(report.soft_problems))
    return m1, text, notes


def _cmd_study(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.backtest.study import run_study, write_study_outputs

    loaded = _load_export(cfg, args)
    if isinstance(loaded, int):
        return loaded
    m1, text, notes = loaded
    if args.check_data_only:
        return EXIT_OK
    news = load_news(cfg.resolve_path(cfg.news_blackout.file), cfg.news_blackout)

    def progress(done: int, total: int) -> None:
        print(f"  scanned {done}/{total} engulfing candles ...", file=sys.stderr)

    print("\nRunning the study (candidate scan first; this can take several minutes on a long file) ...", file=sys.stderr)
    result = run_study(cfg, m1, news, notes=notes, progress=progress)
    print()
    print(result.render())
    if not args.no_write:
        out_dir = cfg.resolve_path(cfg.study.output_dir)
        written = write_study_outputs(out_dir, result, text)
        print(f"\nWrote {len(written)} file(s) to {out_dir}")
    return EXIT_OK


def _cmd_presets(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.presets import render_preset_diff

    print(render_preset_diff(cfg, ladder=args.all))
    return EXIT_OK


def _cmd_compare_presets(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.backtest.presets_study import run_compare, write_compare_outputs

    loaded = _load_export(cfg, args)
    if isinstance(loaded, int):
        return loaded
    m1, _text, notes = loaded
    news = load_news(cfg.resolve_path(cfg.news_blackout.file), cfg.news_blackout)

    def say(message: str) -> None:
        print(f"  {message}", file=sys.stderr)

    print("\nComparing presets (one candidate scan per group of presets with identical checks 1-6 / 10; this can take a long time) ...", file=sys.stderr)
    result = run_compare(cfg, m1, news, args.only or (), notes=notes, jobs=args.jobs, progress=say)
    print()
    print(result.text)
    if not args.no_write:
        out_dir = cfg.resolve_path(cfg.study.output_dir) / "presets"
        written = write_compare_outputs(out_dir, result)
        print(f"\nWrote {len(written)} file(s) to {out_dir}")
    return EXIT_OK


def _expand_presets(cfg: Config, names: Sequence[str]) -> list[str]:
    """Expand the words ``main`` / ``all``, check the names, drop repeats (order kept)."""
    from gbpjpy_bot.presets import preset_names

    out: list[str] = []
    for name in names:
        if name == "main":
            out += preset_names(cfg)
        elif name == "all":
            out += preset_names(cfg, ladder=True)
        elif name in cfg.presets:
            out.append(name)
        else:
            raise ValueError(f"unknown preset '{name}'; available: {', '.join(preset_names(cfg, ladder=True))} (or 'main' / 'all')")
    return list(dict.fromkeys(out))


def _cmd_quick_count(cfg: Config, args: argparse.Namespace, *, active: str) -> int:
    from gbpjpy_bot.backtest.presets_study import quick_count

    names = _expand_presets(cfg, args.presets) if args.presets else [active]
    loaded = _load_export(cfg, args)
    if isinstance(loaded, int):
        return loaded
    m1, _text, notes = loaded
    news = load_news(cfg.resolve_path(cfg.news_blackout.file), cfg.news_blackout)

    def say(message: str) -> None:
        print(f"  {message}", file=sys.stderr)

    print("\nQuick count on the first part of the split (candidate scan of that part only) ...", file=sys.stderr)
    result = quick_count(
        cfg,
        m1,
        news,
        names,
        notes=notes,
        jobs=args.jobs,
        batch_size=args.batch_size,
        cache_dir=cfg.root / "cache" / "quick_count",
        results_dir=cfg.root / "results",
        use_cache=not args.no_cache,
        progress=say,
    )
    print()
    print(result.text)
    if result.results_path is not None:
        print(f"\nWrote {result.results_path}", file=sys.stderr)
    return EXIT_OK


def _expand_range_presets(cfg: Config, names: Sequence[str]) -> list[str]:
    from gbpjpy_bot.backtest.range_breakout_study import ny_lab_preset_names, range_preset_names

    out: list[str] = []
    for name in names:
        if name == "all":
            out += range_preset_names(cfg)
        elif name == "ny_lab":
            out += ny_lab_preset_names(cfg)
        elif name in cfg.range_breakout.presets:
            out.append(name)
        else:
            raise ValueError(
                f"unknown range-breakout preset '{name}'; available: {', '.join(range_preset_names(cfg))} "
                "(or 'all' / 'ny_lab')"
            )
    return list(dict.fromkeys(out))


def _cmd_ny_research(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.backtest.ny_research import run_ny_research

    loaded = _load_export(cfg, args)
    if isinstance(loaded, int):
        return loaded
    m1, _text, notes = loaded

    def say(message: str) -> None:
        print(f"  {message}", file=sys.stderr)

    print(
        "\nNY research on train + validation only "
        f"({cfg.ny_research.train_fraction * 100:.0f}/"
        f"{cfg.ny_research.validation_fraction * 100:.0f}; hold-out locked; no live orders) ...",
        file=sys.stderr,
    )
    result = run_ny_research(cfg, m1, notes=notes, progress=say)
    print()
    print(result.text)
    print(f"\nWrote trades CSV: {result.trades_csv}")
    print(f"Wrote summary:    {result.summary_path}")
    print(f"Presets tested:   {result.presets_tested}")
    return EXIT_OK


def _cmd_ny_holdout(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.backtest.ny_research import run_ny_holdout
    from gbpjpy_bot.backtest.range_breakout_study import HoldoutLockError

    preset = args.ny_holdout_preset
    if preset not in cfg.range_breakout.presets:
        print(f"error: unknown preset {preset!r}", file=sys.stderr)
        return EXIT_ERROR
    loaded = _load_export(cfg, args)
    if isinstance(loaded, int):
        return loaded
    m1, _text, notes = loaded

    def say(message: str) -> None:
        print(f"  {message}", file=sys.stderr)

    print(
        f"\nNY ONE-SHOT HOLD-OUT for frozen preset '{preset}' "
        "(last 20%; per-preset lock; no live orders) ...",
        file=sys.stderr,
    )
    try:
        result = run_ny_holdout(cfg, m1, preset, notes=notes, progress=say)
    except HoldoutLockError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print()
    print(result.text)
    return EXIT_OK


def _cmd_range_breakout(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.backtest.range_breakout_study import (
        HOLDOUT_PRESET,
        HoldoutLockError,
        render_range_preset_diff,
        run_range_breakout,
        run_range_breakout_holdout,
    )

    if args.presets == ["list"]:
        print(render_range_preset_diff(cfg))
        return EXIT_OK

    if args.holdout:
        names = args.presets or [HOLDOUT_PRESET]
        if len(names) != 1:
            print(
                "error: --holdout requires exactly one --preset (the frozen candidate, e.g. trend_m15_ema50)",
                file=sys.stderr,
            )
            return EXIT_ERROR
        preset = names[0]
        if preset == "all" or preset not in cfg.range_breakout.presets:
            print(f"error: unknown range-breakout preset '{preset}' for --holdout", file=sys.stderr)
            return EXIT_ERROR
        loaded = _load_export(cfg, args)
        if isinstance(loaded, int):
            return loaded
        m1, _text, notes = loaded

        def say(message: str) -> None:
            print(f"  {message}", file=sys.stderr)

        print(
            f"\nRange-breakout ONE-SHOT HOLD-OUT for frozen preset '{preset}' "
            "(LAST 30% only; writes holdout_lock.json; no live orders) ...",
            file=sys.stderr,
        )
        try:
            result = run_range_breakout_holdout(
                cfg,
                m1,
                preset,
                notes=notes,
                results_dir=cfg.root / cfg.range_breakout.results_dir,
                progress=say,
            )
        except HoldoutLockError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        print()
        print(result.text)
        return EXIT_OK

    names = _expand_range_presets(cfg, args.presets) if args.presets else list(cfg.range_breakout.presets)
    from gbpjpy_bot.backtest.range_breakout_study import range_preset_names

    order = [n for n in range_preset_names(cfg) if n in names] + [n for n in names if n not in range_preset_names(cfg)]
    loaded = _load_export(cfg, args)
    if isinstance(loaded, int):
        return loaded
    m1, _text, notes = loaded

    def say(message: str) -> None:
        print(f"  {message}", file=sys.stderr)

    print("\nRange-breakout lab on the first part of the split (hold-out untouched; no live orders) ...", file=sys.stderr)
    result = run_range_breakout(
        cfg,
        m1,
        order,
        notes=notes,
        jobs=args.jobs,
        batch_size=args.batch_size,
        cache_dir=cfg.root / cfg.range_breakout.cache_dir,
        results_dir=cfg.root / cfg.range_breakout.results_dir,
        use_cache=not args.no_cache,
        progress=say,
    )
    print()
    print(result.text)
    if result.results_path is not None:
        print(f"\nWrote {result.results_path}", file=sys.stderr)
    return EXIT_OK


def _cmd_funnel_presets(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.backtest.funnel import run_funnel_presets, write_preset_funnel_outputs

    names = _expand_presets(cfg, args.presets)
    loaded = _load_export(cfg, args)
    if isinstance(loaded, int):
        return loaded
    m1, _text, notes = loaded
    news = load_news(cfg.resolve_path(cfg.news_blackout.file), cfg.news_blackout)
    period = args.period or "first"

    def progress(name: str, done: int, total: int) -> None:
        print(f"  [{name}] scanned {done}/{total} engulfing candles ...", file=sys.stderr)

    print(f"\nRunning the funnel for {len(names)} preset(s), one full scan each (several minutes per preset on a long file) ...", file=sys.stderr)
    result = run_funnel_presets(cfg, names, m1, news, notes=notes, progress=progress, period=period)
    print()
    print(result.text)
    if not args.no_write:
        out_dir = cfg.resolve_path(cfg.study.output_dir) / "funnel_presets"
        written = write_preset_funnel_outputs(out_dir, result)
        print(f"\nWrote {len(written)} file(s) to {out_dir}")
    return EXIT_OK


def _cmd_funnel(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.backtest.funnel import run_funnel, write_funnel_outputs

    if args.presets:
        return _cmd_funnel_presets(cfg, args)
    loaded = _load_export(cfg, args)
    if isinstance(loaded, int):
        return loaded
    m1, _text, notes = loaded
    news = load_news(cfg.resolve_path(cfg.news_blackout.file), cfg.news_blackout)

    def progress(done: int, total: int) -> None:
        print(f"  scanned {done}/{total} engulfing candles ...", file=sys.stderr)

    print("\nRunning the funnel report (same scan as the study, every instant is analysed; several minutes on a long file) ...", file=sys.stderr)
    result = run_funnel(cfg, m1, news, notes=notes, progress=progress, period=args.period or "full")
    print()
    print(result.render())
    if not args.no_write:
        out_dir = cfg.resolve_path(cfg.study.output_dir)
        written = write_funnel_outputs(out_dir, result)
        print(f"\nWrote {len(written)} file(s) to {out_dir}")
    return EXIT_OK


def _load_env(cfg: Config) -> None:
    """Load ``.env`` from the project root (credentials stay in the environment, never in the config or logs)."""
    from dotenv import load_dotenv

    load_dotenv(cfg.root / ".env", override=False)


def _cmd_paper(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.live.paper import run_paper

    configure_logging(cfg, console_level="WARNING" if args.quiet else "INFO")
    m1 = load_replay_candles(cfg, args.csv)
    start = parse_user_timestamp(args.start, cfg, args.tz) if args.start else None
    summary = run_paper(cfg, m1, start=start, fresh=not args.keep)
    wins = sum(1 for t in summary.trades if t.outcome == "win")
    print()
    print(f"Paper run finished: {summary.candles_played} M1 candles played, {len(summary.trades)} trade(s) closed, {wins} win(s)")
    for t in summary.trades:
        print(f"  #{t.number} {t.direction:<5} {t.entry_time:%Y-%m-%d %H:%M}Z {t.outcome:<4} {t.pnl_pips:+6.1f} pips {t.pnl_usd:+8.2f} USD {t.r_multiple:+5.2f}R")
    print(f"Balance {summary.start_balance:.2f} -> {summary.final_balance:.2f} USD; open positions at the end: {summary.open_positions}")
    print(f"Journal (CSV + SQLite), events and risk state: {summary.journal_dir}")
    return EXIT_OK


def _cmd_demo_live(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.broker.base import BrokerError
    from gbpjpy_bot.broker.mt5_broker import MT5Broker
    from gbpjpy_bot.journal.writer import Journal
    from gbpjpy_bot.live.engine import Engine

    if cfg.broker.type != "mt5":
        print('error: demo-live needs broker.type: "mt5" in config.yaml (use `paper` for the simulated broker)', file=sys.stderr)
        return EXIT_ERROR
    _load_env(cfg)
    configure_logging(cfg, console_level="INFO")
    broker = MT5Broker(cfg)
    engine = Engine(cfg, broker, Journal.from_config(cfg, source="demo-live"))
    try:
        engine.run()
    except BrokerError as exc:  # includes NotDemoAccountError
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


def _cmd_demo_run(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.broker.base import BrokerError, NotDemoAccountError
    from gbpjpy_bot.broker.mt5_broker import MT5Broker
    from gbpjpy_bot.live.demo_run import DemoRunLockError, run_demo

    if cfg.broker.type != "mt5":
        print('error: demo-run needs broker.type: "mt5" in config.yaml', file=sys.stderr)
        return EXIT_ERROR
    preset = getattr(args, "demo_rb_preset", None) or cfg.demo_run.preset
    if preset not in cfg.range_breakout.presets:
        print(f"error: unknown range-breakout preset {preset!r}", file=sys.stderr)
        return EXIT_ERROR
    _load_env(cfg)
    configure_logging(cfg, console_level="INFO")
    mode = "DRY-RUN (no orders)" if args.dry_run else "LIVE DEMO ORDERS"
    print(
        f"demo-run preset={preset} magic={cfg.demo_run.magic_number} mode={mode}. "
        "Hard DEMO guard is on; real accounts are refused.",
        file=sys.stderr,
    )
    try:
        run_demo(cfg, preset=preset, dry_run=bool(args.dry_run), broker=MT5Broker(cfg))
    except DemoRunLockError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except NotDemoAccountError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except BrokerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


def _cmd_demo_report(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.live.demo_report import format_demo_report

    print(format_demo_report(cfg, weekly=bool(getattr(args, "weekly", False))))
    return EXIT_OK


def _cmd_notify_test(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.live.telegram import notify_test

    _load_env(cfg)  # python-dotenv loads project .env into os.environ; values are never printed
    ok, detail = notify_test(timeout_seconds=float(cfg.demo_run.telegram_timeout_seconds))
    # ``detail`` is only status / missing-var names / HTTP code — never the token.
    if ok:
        print(f"Telegram test message sent ({detail}).")
        return EXIT_OK
    print(f"error: Telegram notify-test failed: {detail}", file=sys.stderr)
    return EXIT_ERROR


def _cmd_notify_preview(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.live.telegram import notify_preview, preview_messages

    _load_env(cfg)
    ok, detail, sent = notify_preview(timeout_seconds=float(cfg.demo_run.telegram_timeout_seconds))
    total = len(preview_messages())
    if ok:
        print(f"Telegram notify-preview sent {sent}/{total} samples ({detail}).")
        return EXIT_OK
    print(
        f"error: Telegram notify-preview failed after {sent}/{total}: {detail}",
        file=sys.stderr,
    )
    return EXIT_ERROR


def _cmd_check_config(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.broker.base import BrokerError, NotDemoAccountError
    from gbpjpy_bot.broker.mt5_broker import MT5Broker
    from gbpjpy_bot.checkconfig import render_check_config

    system_utc = pd.Timestamp.now(tz="UTC")
    shown = str(args.config) if args.config else str(cfg.root / "config.yaml")
    reported = None
    note = ""
    account: Optional[str] = None
    code = EXIT_OK
    if args.offline:
        note = "MT5 not queried (--offline). Run `check-config` on the Windows machine to compare with the real server clock."
    else:
        _load_env(cfg)
        broker = MT5Broker(cfg)
        try:
            broker.connect()
            reported, _, system_utc = broker.server_time_report(cfg.instrument.symbol)
            account = broker.account_info().trade_mode
            broker.disconnect()
        except NotDemoAccountError as exc:
            account = "NOT DEMO"
            note = str(exc)
            code = EXIT_ERROR
        except BrokerError as exc:
            note = f"MT5 not available: {exc}"
            if sys.platform == "win32":
                code = EXIT_ERROR
    text, status = render_check_config(cfg, shown, system_utc=system_utc, reported=reported, mt5_note=note, account_type=account)
    print(text)
    return max(code, status)


def _cmd_make_sample(cfg: Config, args: argparse.Namespace) -> int:
    from gbpjpy_bot.sample_data import SCENARIO_AS_OF, write_sample_csv

    target = write_sample_csv(cfg.resolve_path(cfg.csv_data.m1), short=args.short, outcome=args.outcome)
    last_candle = SCENARIO_AS_OF - pd.Timedelta(minutes=1)
    extra = f" with a '{args.outcome}' continuation" if args.outcome else ""
    print(f"Wrote synthetic {'short' if args.short else 'long'} scenario{extra} to {target}")
    print(f'Try: python -m gbpjpy_bot replay-at "{last_candle:%Y-%m-%d %H:%M}" --tz UTC')
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.command in (
            "presets",
            "compare-presets",
            "range-breakout",
            "ny-research",
            "ny-holdout",
            "demo-run",
            "demo-report",
            "notify-test",
            "notify-preview",
        ) or getattr(args, "presets", None):
            if args.command not in ("demo-run", "demo-report", "notify-test", "notify-preview") and args.preset != "strict":
                print("note: --preset is ignored by this command (it always starts from strict)", file=sys.stderr)
        elif args.preset != "strict":
            from gbpjpy_bot.presets import apply_preset, preset_diff

            base = cfg
            cfg = apply_preset(cfg, args.preset)
            print(
                f"PRESET '{args.preset}' active: {len(preset_diff(base, cfg))} setting(s) differ from strict "
                "(run `presets` to list them). The DEMO guard is unaffected.",
                file=sys.stderr,
            )
        if args.command == "presets":
            return _cmd_presets(cfg, args)
        if args.command == "compare-presets":
            return _cmd_compare_presets(cfg, args)
        if args.command == "replay-at":
            return _cmd_replay_at(cfg, args)
        if args.command == "compare-examples":
            return _cmd_compare_examples(cfg, args)
        if args.command == "backtest":
            return _cmd_backtest(cfg, args)
        if args.command == "study":
            return _cmd_study(cfg, args)
        if args.command == "funnel":
            return _cmd_funnel(cfg, args)
        if args.command == "quick-count":
            return _cmd_quick_count(cfg, args, active=args.preset)
        if args.command == "range-breakout":
            return _cmd_range_breakout(cfg, args)
        if args.command == "ny-research":
            return _cmd_ny_research(cfg, args)
        if args.command == "ny-holdout":
            return _cmd_ny_holdout(cfg, args)
        if args.command == "paper":
            return _cmd_paper(cfg, args)
        if args.command == "demo-live":
            return _cmd_demo_live(cfg, args)
        if args.command == "demo-run":
            return _cmd_demo_run(cfg, args)
        if args.command == "demo-report":
            return _cmd_demo_report(cfg, args)
        if args.command == "notify-test":
            return _cmd_notify_test(cfg, args)
        if args.command == "notify-preview":
            return _cmd_notify_preview(cfg, args)
        if args.command == "check-config":
            return _cmd_check_config(cfg, args)
        if args.command == "make-sample":
            return _cmd_make_sample(cfg, args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_ERROR  # pragma: no cover - argparse enforces a command


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
