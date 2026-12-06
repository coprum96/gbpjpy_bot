# gbpjpy_bot - DEMO-only rule-based GBPJPY assistant

Rule-based setup scanner (H1/M15 context, M5 direction, M1 engulfing entry, PSY zones, POC) with a
10-point checklist, a hard-rule risk manager, a replay tool, a backtester and a live engine
(paper broker on any OS, MetaTrader 5 demo on Windows).

> **Demo only - hard-coded.** The MT5 broker checks `account_info().trade_mode` on connect **and before
> every order or stop modification**; on anything but DEMO it raises `NotDemoAccountError` and never reaches
> `order_send` (there is no config switch for this; see `tests/test_mt5_broker.py`). Only `demo-live` talks to MT5.
> Nothing here is financial advice or a promise of profit.

## Status

| Part | State |
|---|---|
| Config (`config.yaml`), data loading, indicators, strategy rules, 10-point checklist | done |
| `replay-at`, `compare-examples`, `make-sample` | done |
| Risk manager (sizing + daily limits), simulator, backtest, parameter sweep, per-window / per-hour reports | done |
| Journal (`signals.csv` with all 10 checks + bonus flag + action, `trades.csv`) | done |
| `BrokerBase`, `PaperBroker` (CSV replay), `MT5Broker`, live engine, journal CSV + SQLite, `check-config` | done (step 5) |
| `funnel`: per-check rejection funnel, bug review, example rejections (no rule changed) | done - needs your real export |
| `study`: strict MT5-export loader, per-window / per-hour / range-day / cost / daily-stop / 70-30 split measurement | done (step 6) - needs your real export |

`MT5Broker` has been tested only against a fake `MetaTrader5` module (guard, time conversion, parsing, order
requests). It has **not** been run against a real terminal yet - the first `demo-live` session is the real test,
so watch it (see "First demo-live session").

## Setup (Mac or Windows; Python >= 3.10)

```bash
cd gbpjpy_bot
python3.10 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # MetaTrader5 is only installed on Windows
python -m pytest -q                  # whole suite
```

Credentials are never stored in the project: `.env` (git-ignored; copy `.env.example`) holds
`MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`, `MT5_TERMINAL_PATH`. Do not paste them anywhere else.

## Commands

All commands accept `--config path/to/config.yaml` (default: `config.yaml` found upwards from the
working directory). Times without an offset are read as **Asia/Jerusalem** unless `--tz` is given.

```bash
python -m gbpjpy_bot make-sample [--short] [--outcome win|loss|be]   # synthetic demo data
python -m gbpjpy_bot replay-at "2024-01-16 11:19" [--tz UTC] [--direction long|short]
python -m gbpjpy_bot compare-examples [--details]
python -m gbpjpy_bot backtest [--mode windows|any_time|both] [--sweep] [--start ..] [--end ..]
python -m gbpjpy_bot study [--csv file] [--check-data-only] [--accept-data-warnings] [--no-write]
python -m gbpjpy_bot funnel [--csv file] [--period full|first|last] [--presets A B|main|all] [--accept-data-warnings] [--no-write]
python -m gbpjpy_bot quick-count [--presets A B|main|all] [--period first] [--jobs N] [--batch-size 3] [--no-cache] [--csv file]
python -m gbpjpy_bot range-breakout [--presets ...] [--jobs N] [--batch-size 3] [--no-cache]   # Asian/London/NY range-breakout, FIRST 70% only
python -m gbpjpy_bot presets [--all]
python -m gbpjpy_bot compare-presets [--only ...] [--jobs N]
python -m gbpjpy_bot paper [--csv file] [--start "2024-01-16 11:00"] [--keep] [-q]
python -m gbpjpy_bot check-config [--offline]
python -m gbpjpy_bot demo-live                  # Windows + MT5 demo account only
```

* `replay-at <candle open time>` prints the 10 checks, then `BOT DECISION: WOULD ENTER ...` or
  `WOULD NOT ENTER - failed ...` with the failed checks and their reasons.
* `compare-examples` runs every row of `willem_examples/examples.csv` (see that folder's README) and prints
  id, bot enters yes/no, failed checks, entry difference in pips, then `SUMMARY: matched X of N`.
* `backtest` prints `windows` vs `any_time` side by side, results per entry window, by hour of day
  (Israel time), and with `--sweep` the `min_rr` x `max_sl_pips` x breakeven comparison
  (expectancy, win rate, max drawdown). Result CSVs and per-mode journals
  (`journal_<mode>/signals.csv` = every signal with its 10 checks, reasons, sweep bonus and what happened;
  `trades.csv`) go to `journal/backtest/`; a new run replaces the old files.

Try it without market data: `make-sample --outcome win`, then `backtest` and
`replay-at "2024-01-16 09:19" --tz UTC`.

## Step 6: measuring the unchanged rules per trading window (`study`)

```bash
# 1. MT5: View > Symbols > Bars, GBPJPY, M1, "Export Bars" (tab-separated, columns DATE TIME OPEN HIGH LOW CLOSE
#    TICKVOL VOL SPREAD) -> save as data/GBPJPY_M1.csv  (git-ignored; `study.csv` in config.yaml)
python -m gbpjpy_bot study --check-data-only     # load + data report only (seconds)
python -m gbpjpy_bot study                       # the full measurement (minutes on a long file)
```

Nothing in the rules is changed or tuned. `study` never falls back to the synthetic sample data.

**Loader and time zone.** `study.server_time` in `config.yaml`: Israel time = server time + `server_to_israel_offset_hours`
(default `0.0`, i.e. a GMT+2/+3 server), then Asia/Jerusalem DST rules give UTC. The report prints the offset, the first
and last candle in server / Israel / UTC time, a winter and a summer example, a cross-check against
`broker.server_timezone`, and a weekly-open check (the first candle of every week must follow Sunday 17:00 New York).
`mode: "server_timezone"` converts with `broker.server_timezone` instead. A fixed offset is wrong on the 1-2 days a year when
Israel and the server change clocks on different dates (Israel: Friday before the last Sunday of March); the report names
those days and the candles in Israel's skipped hour are dropped and counted.

**Stops** (nothing is repaired silently): wrong separator/columns, unparsable values, duplicate timestamps, rows out of
order, inconsistent OHLC, negative spread, collisions after the conversion. **Warnings that stop unless you pass
`--accept-data-warnings`**: a hole longer than `study.data_checks.max_gap_minutes_in_windows` (5) inside an entry window,
and a failed weekly-open check.

**What is measured** (one master table, then a short summary; all in R, net of costs unless marked gross):

| Section | Meaning |
|---|---|
| Window | 10:00-13:00 and 16:00-19:00 as separate runs (only that window enabled, own daily risk counters) plus both together (as the bot trades) |
| Hour | 10, 11, 12 / 16, 17, 18 (hour of the decision time, Israel) |
| Range days | days with high-low below `max_range_to_atr` x ATR(14) of the previous days (hindsight label), and the other days |
| Daily stop | the same run with the 2-stops / -1% rule switched off; rule effect = total R with minus without |
| Time split | first 70% and last 30% of the time span (split at an Israel midnight), separate runs, nothing tuned on either |

Columns: trades, win % (take-profit exits), average R, total R, max drawdown in R, longest losing streak (net R < 0),
average R **gross** (spread 0, no commission) next to the net values. `*` = fewer than 30 trades. Net costs = the SPREAD
column of every candle + `study.costs.spread_safety_margin_pips` + `backtest.commission_usd_per_lot` (set it for a
raw-spread account; 0 = spread-only account). Also written to `journal/study/` (`study_table.csv`, trade lists, reports).

**Limits.** No historical news calendar is loaded by default (`data/news.csv` is empty) - the news blackout is then *not*
applied and the header says so. The simulator is the conservative M1 model described below (bid candles, stop wins ties).

### Why so few trades? `funnel`

```bash
python -m gbpjpy_bot funnel [--csv file] [--accept-data-warnings] [--no-write]
```

Measures only (no rule is changed). Same data check and candidate scan as `study`, but every decision instant is analysed,
so the effect of each rule can be counted. It prints, overall and for each window (by decision time, Israel):

* **Stage 1** - decision instants -> candidates: history, checks 1-6, "the trigger is this candle", "its entry level is not
  yet broken", spread (check 9), Sat/Sun / Friday / rollover blocks (check 9) and check 10.
* **Stage 2** - candidates -> trades: one position at a time, checks 7 (max SL), 8 (min R:R), 9 (spread, entry window),
  risk manager (sizing, daily limits), unfilled orders. Same costs and risk counters as `study` (a window on its own, and both
  windows together).

For every step: entered, rejected, left, "fails alone" (judged on its own), "only this" (the single failing step) and the
`study.funnel.top_reasons` most frequent reasons (numbers in the texts are replaced by `#` to group them). Then the
explicit breakdown of the candidates by SL / R:R / spread / one-position / risk, a **bug review** (units, window handling,
stop-distance arithmetic - `LOOK` marks a value outside the expected one, not a verdict) and `study.funnel.examples`
rejected candidates with the decision time in Israel / UTC / MT5-server time, the plan levels and the exact reasons.
Written to `journal/study/` as `funnel_report.txt`, `funnel_steps.csv` and `funnel_candidates.csv` (one row per candidate).
With the observer the pre-filters no longer skip the analysis, so the scan takes somewhat longer than in `study`; the
candidates and trades are identical (tested).

## Presets (`strict` / `medium` / `loose` / `demo_lab`)

```bash
python -m gbpjpy_bot presets [--all]               # exactly what each preset changes against strict (--all: + single-relaxation experiments)
python -m gbpjpy_bot quick-count --presets main [--jobs N] [--batch-size 3]   # FIRST 70% only; progress, scan cache, batch CSV
python -m gbpjpy_bot funnel --presets main         # instants / setups reaching each step, per preset (first 70% by default)
python -m gbpjpy_bot funnel --period first         # one funnel on the first 70% only (decide what to relax WITHOUT touching the hold-out)
python -m gbpjpy_bot compare-presets [--only strict loose] [--jobs 3]   # FULL study per preset (prints the last 30% too!)
python -m gbpjpy_bot --preset demo_lab paper       # any command can run under a preset
```

Presets live in `config.yaml` (`presets:`) as `section.key: value` overrides. `strict` is the settings as they are (no
overrides). Only strategy filters and risk numbers can be overridden (`presets.PRESET_ALLOWED_SECTIONS`); a preset cannot
touch the broker, the session windows or `checklist.required_passes`, and config validation fails if one tries.
**The DEMO guard is not configuration**: the broker layer refuses every order on a non-demo account under every preset
(tested for all presets, connect time and before each order).

### The relaxations, one rule at a time (in the order of what the strict funnel cut most)

| step cut | parameter (strict value) | relaxed by |
|---|---|---|
| 4 "zone already worked off" | `psy_zones.worked_off.max_prior_touches` (0) | 1, 2: a zone touched and rejected before may be used again (same Israel day) |
| 5 M5 confirmation | `m5_confirmation.max_bars_after_pullback` (12), `m1_trigger.valid_candles` (5) | more M5 bars after the pullback extreme; the engulfing trigger stays valid longer, so the M5 candle has time to close |
| take profit | `take_profit.mode` (`next_zone_edge`), `take_profit.fixed_r` (1.0) | `next_zone_far` = the zone after the nearest one; `fixed_r` = `fixed_r` x the stop distance |
| 7 / 8 | `stop_loss.max_distance_pips` (20), `take_profit.min_rr` (1.2) | 25-30 pips, R:R 1.0 |

Things to know:

* `valid_candles` also keeps the stop order alive longer and multiplies the decision instants per engulfing candle (so the
  funnel's "instants" grow while "setups" stay comparable - read the setups column).
* **SL and R:R alone unlock few trades**: both filters reject the same setups (a far stop and a near target), and with a
  `fixed_r` target the R:R check always passes, so the SL limit becomes the only gate. Hence the combined `cd_*` presets.
* `min_rr` must be <= `fixed_r` with the `fixed_r` mode, or check 8 rejects every setup (tested for all presets).
* **R:R below 1.0 needs a win rate above 50% to break even, and more once spread and commission are paid** (break-even win
  rate = 1 / (1 + R:R) before costs; a 1.0R target needs more than 50%).
* `max_bars_after_pullback` cannot fix "no closed M5 candle after the pullback extreme yet": that is a timing matter, which
  is why `valid_candles` is part of the (b) relaxation. `m5_confirmation.impulse_lookback_bars` and
  `psy_zones.max_distance_to_zone_pips` are deliberately NOT in any preset: a larger value changes WHICH impulse or zone the
  setup is built on, so it can lose setups.

Presets marked `ladder: true` (`a_retouch_1`, `a_retouch_2`, `b_bars_24`, `b_trigger_10`, `c_fixed_r_1_0`, `c_fixed_r_1_5`,
`c_next_zone_far`, `d_sl30_rr1`, `cd_fixed_r_1_0_sl30`, `cd_fixed_r_1_5_sl30`) change one thing against strict, to read the
effect of each relaxation alone. They are not run by default; ask for them with `--presets a_retouch_1 c_next_zone_far` or
`--presets all`.

### `quick-count`

Candidates (decision instants and distinct engulfing candles passing checks 1-6 and 10), trades and trades per week for
each preset, **on the first 70% only** (`study.split.first_fraction`, split at an Israel midnight). Only that part of the
data is scanned, so it is much faster than `study`; the last 30% is neither scanned nor printed (there is no
`--period last`). Trades come from the study's simulator (both windows, shared risk counters, net costs) and equal the study's
first-part trades (tested). No win rate / R / drawdown is computed. Fewer than `backtest.min_trades_for_confidence` (30)
trades are flagged `*`: too few to conclude anything. Presets with identical checks 1-6 and 10 share a scan (and the same
on-disk entry under `cache/quick_count/`). `--jobs N` spreads scan misses and presets inside a batch across processes (M1 is
shared via memmap, one view per worker); `--batch-size` (default 3) prints and writes each batch right away to
`results/quick_count_YYYYMMDD.csv`; `--no-cache` forces a fresh scan.

### `range-breakout`

Second lab strategy (does not change the engulfing rules): Asian / London / New York range breakout on M1/M5, first 70% only.
Presets `base`, `rr_1_0`, `rr_2_0`, `window_08_09`, `window_06_09`, `trend_m15_ema50`, `asian`, `london`, `new_york`, `multi_session`.
Same progress / scan cache / batch CSV style as `quick-count` (`results/range_breakout_YYYYMMDD.csv`). No live path; DEMO guard unchanged.
One-shot hold-out: `range-breakout --holdout --preset trend_m15_ema50` runs the frozen preset on the LAST 30% only, writes `results/holdout_lock.json` (refuses a second run; no bypass) and `results/holdout_trend_m15_ema50.csv`.

### `funnel --presets`

One funnel per preset (`funnel_report_<preset>.txt`, `funnel_steps_<preset>.csv`) plus a grid: for every step of stage 1 and
stage 2, "decision instants / distinct engulfing candles" that reach it, per preset, to see the effect of each relaxation.
`funnel_steps.csv` and the single-preset report have a "Setups in" column as well. Written to
`journal/study/funnel_presets/`. Default period is `first`.

The medium / loose / demo_lab values are **provisional**: they were fixed from the first-70% funnel before any preset result
was seen. Revise them only from first-70% numbers. `compare-presets` runs the study per preset with the same data and the
same 70/30 split (presets with identical checks 1-6 and 10 share one candidate scan), prints trades per window and per
week, win rate, net average R, total R, max drawdown, losing streak, the first-70% and last-30% results and the worst day /
week in R and in % of the starting balance, and says plainly when a preset is better on the first 70% but worse on the last
30%. **It prints the last 30%**, so do not run it until you want to look at the hold-out. Output: `journal/study/presets/`.

## Running the engine

### `check-config` (run this first, on the Windows machine)

```bash
python -m gbpjpy_bot check-config
```

Validates `config.yaml`, then connects to MT5 (needs `.env`), and prints: UTC and Asia/Jerusalem of the computer,
the MT5 server time as reported, the same converted to UTC and Israel time, the implied server offset, a verdict on
`broker.server_timezone` and the account type (`DEMO` expected). On the Mac (no MT5) it prints the computer's clocks
and what the configured server clock should be. If the market is closed the last tick is old and the check says
"cannot verify" - repeat while the market is open.

### Paper mode (any OS, no MT5)

```bash
python -m gbpjpy_bot make-sample --outcome win        # or your exported M1 CSV in csv_data.m1
python -m gbpjpy_bot paper                            # replays csv_data.m1 through the live engine
python -m gbpjpy_bot paper --start "2024-01-16 11:00" # everything before is only history
```

The same engine code as live, on a simulated broker: 4 ticks per M1 candle along the candle's OHLC path, ask = bid +
spread, SL/TP exits, broker-style rejection of invalid stops, breakeven, journal, risk limits. It does not
replace `backtest` (the conservative, fast simulator); it exercises the live machinery. Output goes to
`journal/paper/` (`signals.csv`, `trades.csv`, `journal.sqlite`, `risk_state.json`); a new run starts fresh unless `--keep`.

### demo-live (Windows, MT5 demo account)

1. Install the MT5 terminal, log in once to the **demo** account, enable *Tools > Options > Expert Advisors > Allow
   algorithmic trading*. Install Python >= 3.10 and the requirements (`MetaTrader5` installs on Windows only).
2. Copy `.env.example` to `.env` and fill `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER` (and `MT5_TERMINAL_PATH` if the
   terminal is not found). `.env` is git-ignored; credentials are never logged or printed.
3. `python -m gbpjpy_bot check-config` - fix `broker.server_timezone` if it reports a mismatch.
4. `python -m gbpjpy_bot demo-live` (Ctrl+C stops it; open positions stay at the broker with SL/TP).

### demo-run — frozen London `trend_m15_ema50` on a DEMO account (Windows / PowerShell)

Live DEMO execution of the **frozen** range-breakout preset `trend_m15_ema50` (GBPJPY, London session, Israel clocks
with DST via UTC). Strategy parameters are not changed; the hold-out is not retuned. Orders go to the demo account
by default; use `--dry-run` to log only.

**PowerShell (Windows machine with MT5 already open and logged into DEMO, Algo Trading enabled):**

```powershell
cd path\to\gbpjpy_bot
.\.venv\Scripts\Activate.ps1
python -m gbpjpy_bot check-config
python -m gbpjpy_bot demo-run --preset trend_m15_ema50
# optional: log signals without sending orders
python -m gbpjpy_bot demo-run --preset trend_m15_ema50 --dry-run
# after some sessions:
python -m gbpjpy_bot demo-report
python -m gbpjpy_bot demo-report --weekly
# optional Telegram smoke test (needs TELEGRAM_* in .env):
python -m gbpjpy_bot notify-test
```

If the terminal is already logged in, leave `MT5_LOGIN` / `MT5_PASSWORD` empty in `.env` so the bot attaches to that
session; set `MT5_TERMINAL_PATH` if `initialize()` cannot find the terminal. Credentials are never printed.

Optional Telegram: set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` only (never in `config.yaml`). Missing
variables log a warning and trading continues. Notifications use a short timeout and a background retry; they never
block or crash the trading loop. The bot token is masked if it appears in diagnostics.

Behaviour:

* **Hard DEMO guard** — on start (and before every order) `account_info().trade_mode` must be DEMO; otherwise the
  process exits and never calls `order_send` on a real account.
* **Lock file** `logs/demo_run.lock` — a second `demo-run` refuses to start.
* **Signals** — same `scan_day_session` path as the range-breakout lab; evaluated on each newly closed **M5**
  (entry timeframe) candle, matching the backtest; signals older than one M5 bar are skipped as stale; at most one
  position per signal; open positions are detected by magic `20260606` so a restart does not duplicate.
* **Sizing** — `0.5%` of balance ≈ 1R; lot from tick value / tick size, rounded down to volume step, clamped to min/max.
  SL/TP from the preset; comment `bot_trend_m15_ema50`.
* **Kill-switch** — max 6 trades/day, max 4 consecutive losses, max −5R daily; then no new entries until the next
  Israel calendar day.
* **Logs** — every decision in `logs/demo_trades.csv` (Israel timestamps) including planned entry, fill, slippage
  (pips), spread at entry, and skipped-signal reasons; daily summary under `logs/demo_daily/`. Nearby high-impact
  news is tagged as a `news_label` only (no filtering).
* **Monitoring** — heartbeat every 5 minutes with MT5 connection state; Telegram alert if MT5 stays disconnected
  over 2 minutes or the bot crashes.
* **demo-report** — live closes vs hold-out reference (200 trades, avg +0.039R, win 45%). `--weekly` adds last-7-day
  stats, max drawdown in R, and an equity curve PNG (`logs/demo_equity.png`).

**Disable Windows sleep and hibernate while the bot runs** (Settings > System > Power: "Screen and sleep" = Never
for plugged-in PCs; `powercfg /change standby-timeout-ac 0` and `powercfg /hibernate off`). A sleeping PC stops
the bot while positions stay open. Also stop Windows Update restarts during sessions and keep the MT5 terminal running.

What the engine does, per step (every `engine.poll_interval_seconds`):

* **One order at a time.** On a 10/10 checklist with an unbroken engulfing trigger it *arms* the setup and sends a
  market order the moment the bid breaks the trigger level (stop-style entry, no pending orders at the broker, hence
  no orphan orders). The SL/TP are attached to the order; the lot comes from the risk manager. The armed setup
  expires with the trigger (`m1_trigger.valid_candles`).
* **Breakeven** is managed by the engine (`take_profit.breakeven`).
* **Crash / restart recovery.** On start the open positions with the bot's magic number are read from the broker and
  managed again; `risk_state.json` restores the daily counters (trades, stops in a row, daily loss) and the list of
  managed positions. A position that closed while the bot was down is booked from the deal history. Before an
  order is sent a *pending* record is written to the state file; after a crash or a lost connection the position
  list decides whether that order exists (adopted) or not (discarded) - an order is never sent twice. A position
  with our magic number that the state file does not know is adopted and managed (a warning says plan data is missing).
* **Connection loss.** Clear log line (`CONNECTION LOST ... no new entries ... retrying in 2s`), retries with
  exponential backoff (`engine.reconnect`: 2 s, factor 2, max 60 s), armed setups are cancelled, no new entries
  until the connection is back and positions are re-synced (`CONNECTION RESTORED ...`).
* **Heartbeat** every 5 minutes (`engine.heartbeat_minutes`): `HEARTBEAT time=... UTC / ... Asia/Jerusalem |
  connection=OK | balance=... | open_positions=... | trades_today=... | kill_switch=off | armed=no`.
* **Kill switch.** Create a file named `STOP` in the project folder (`engine.stop_file`) - no new entries are
  made; open positions are still managed (breakeven, booking). Delete the file to allow entries again.
* **Journal.** Every evaluated signal (all 10 checks, reasons, action taken), every trade and operational events
  go to `journal/` as CSV (`journal.csv_enabled`) and SQLite (`journal/journal.sqlite`, tables `signals`, `trades`,
  `events`); the log file is `logs/` (rotating).

### First demo-live session (suggested)

Run it during a window with the market open, with `STOP` ready to create. Check that the heartbeat shows the right
balance, that `check-config` said OK, and let the first trade play out while you compare MT5's history (deal prices,
SL/TP) with `journal/trades.csv`. Remember `MT5Broker` has not met a real terminal before this.

## Rule settings that changed after the mentor examples

| Setting | Value | Sweep |
|---|---|---|
| `take_profit.min_rr` | 1.2 (was 1.5) | 1.0, 1.2, 1.5, 2.0 |
| `stop_loss.max_distance_pips` | 20 (was 15) | 10, 15, 20 |
| `take_profit.breakeven.trigger_r` | 1.0 | off, 0.8, 1.0 |
| `session.mode` | `windows`: 10:00-13:00 and 16:00-19:00 Israel, Mon-Fri | `windows` vs `any_time` |
| `trading.allowed_directions` | long and short (the H1 trend decides) | |

`any_time` removes only the time-of-day filter. Spread limit, news blackout, rollover block (23:30-01:00)
and the Friday cut-off (after 22:00) stay active in both modes. The risk limits (3 trades/day, day ends after
2 stops in a row or -1%) are one shared counter across all windows. `config.yaml` explains how the US/Israel
daylight-saving mismatch moves the second window relative to the US session.

## Backtest model and its limits

* Candles are bid prices; ask = bid + the candle's spread (`spread` column, else `csv_data.simulated_spread_pips`).
  Longs pay the ask and exit on the bid; shorts receive the bid and exit on the ask.
* Decision every minute while an engulfing candle is a valid trigger; the first 10/10 instant with the entry
  level still unbroken places the stop order (valid `m1_trigger.valid_candles` candles).
  Setups where price broke the level before the M5 confirmation are *missed entries* (`replay-at` shows
  them as "would enter" with a note).
* If SL and TP are both reachable inside one candle the stop wins. Breakeven moves apply from the next candle.
  Trades still open when the data ends are excluded. One position at a time.
* Lot size comes from the risk manager with the pip value `broker.pip_value_fallback_usd_per_lot` (CSV mode only;
  live mode will use `symbol_info`). Long stops are sized including the entry spread.
* Cost: about 3 ms per decision instant; a year of M1 data takes a few minutes, the sweep re-uses the same scan.
* Treat results with fewer than `backtest.min_trades_for_confidence` trades as noise, and do not trust the best
  sweep row on the data it was selected on.

## Exporting M1 history from MetaTrader 5 (`export-sample` note)

1. In MT5: **Tools -> History Center** (F2) -> *Forex -> GBPJPY -> 1 Minute (M1)* -> select the range ->
   **Export**. (Alternative: *View -> Symbols -> Bars*, choose GBPJPY, M1, request the date range, **Export Bars**.)
   Make sure enough history has been downloaded first (scroll the M1 chart far back, or use *Download*).
2. Save the file to `data/` (any name) and set `csv_data.m1` in `config.yaml` to its relative path.
3. The loader accepts two layouts:

```text
# canonical (what `make-sample` writes), comma separated, header required
time,open,high,low,close,tick_volume,spread
2024-03-04 09:00:00,189.512,189.534,189.498,189.520,87,18

# MT5 export (tab or comma separated)
<DATE>	<TIME>	<OPEN>	<HIGH>	<LOW>	<CLOSE>	<TICKVOL>	<VOL>	<SPREAD>
2024.03.04	09:00:00	189.512	189.534	189.498	189.520	87	0	18
```

* `time` is the candle **open** time; `spread` is in MT5 points (GBPJPY: 10 points = 1 pip, `0` = unknown).
* MT5 timestamps are **server time**. `csv_data.timezone: "server"` converts them using
  `broker.server_timezone` (currently `Europe/Athens` - an assumption). Verify it before trusting any time-based
  result: a wrong value shifts the sessions by hours. `check-config` prints the MT5 server time next to UTC and
  Asia/Jerusalem on the Windows machine and says whether `broker.server_timezone` fits (exit code 2 if not).
* Build and test on the Mac with CSV files; run live on the separate Windows machine - only the broker layer
  differs, and `MetaTrader5` is imported lazily and only on Windows.

## Layout

```text
config.yaml            every rule parameter
src/gbpjpy_bot/        config, data, indicators, strategy (10 checks), risk, backtest, replay, cli
  broker/              BrokerBase, PaperBroker (csv_broker.py), MT5Broker (Windows only, lazy import)
  live/                engine.py (live loop, recovery, kill switch, heartbeat), paper.py
  journal/             CSV + SQLite journal
tests/                 pytest suite (synthetic candle fixtures)
willem_examples/       mentor examples (examples.csv template + README)
data/                  news.csv (you maintain it), sample/ (synthetic data)
journal/  logs/        outputs (git-ignored)
STOP                   kill-switch file you create (git-ignored)
```
# gbpjpy_bot
