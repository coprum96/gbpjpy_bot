# willem_examples - the mentor's annotated trades

Put every trade you want to compare the bot against into `examples.csv` (one row per trade).
The file starts out with the header only.

| column | meaning | example |
|---|---|---|
| `id` | any short label (unique) | `1` or `gbpjpy-0116` |
| `date` | calendar date of the entry, **Israel date** | `2024-01-16` |
| `entry_time_israel` | entry time in **Asia/Jerusalem** clock time, `HH:MM` (or `HH:MM:SS`) | `11:20` |
| `direction` | `long` or `short` | `long` |
| `entry` | the mentor's entry price | `189.765` |
| `sl` | stop-loss price (optional, may be empty) | `189.668` |
| `tp` | take-profit price (optional) | `189.950` |
| `result` | `win`, `loss` or `be` (breakeven); may be empty | `win` |
| `note` | free text: which zone, which rejection candle, ... | `PSY 189.75, pin bar` |

Lines starting with `#` and empty lines are ignored. Quote a note that contains a comma.

Example row (do not copy it blindly - it is the synthetic demo scenario):

```csv
id,date,entry_time_israel,direction,entry,sl,tp,result,note
demo-1,2024-01-16,11:20,long,189.765,189.668,189.950,win,synthetic scenario
```

## Data you need

The bot can only judge an example if the M1 history around it is available.  Export M1 bars
from MT5 for the example dates (plus **at least ~10 trading days before the first example**,
the bot needs history for the H1 trend and the 10-day POC) and point `csv_data.m1` in
`config.yaml` at that file.  Check `broker.server_timezone` first (`check-config` on the
Windows machine) - a wrong server time zone shifts every example by hours.  `compare-examples`
prints a *DATA WARNING* if the mentor's entry price is not inside the CSV candle at that minute.

## Commands

```bash
# Decide at one M1 candle (time = candle OPEN time, Israel time unless --tz is given).
# Prints all 10 checks, whether the bot WOULD ENTER, and otherwise which checks failed.
python -m gbpjpy_bot replay-at "2024-01-16 11:19"

# Force the mentor's direction when the bot's own H1 trend disagrees:
python -m gbpjpy_bot replay-at "2024-01-16 11:19" --direction short

# Run every row of examples.csv:
python -m gbpjpy_bot compare-examples
python -m gbpjpy_bot compare-examples --details     # full 10-point report per example
```

`compare-examples` prints one row per example (id, bot enters yes/no, failed checks, entry
difference in pips = bot entry minus mentor entry) and finishes with
`SUMMARY: the bot matched X of N examples`.

How an example is evaluated: the bot is run at every M1 candle from
`m1_trigger.valid_candles + examples.tolerance_minutes` minutes before the mentor's entry
until `examples.tolerance_minutes` after it, with the direction forced to the mentor's.
The example is *matched* if the bot would enter (10/10) at any of those instants; otherwise
the instant with the most passed checks is reported.  "Within N pips" uses
`examples.entry_tolerance_pips`.

Read the result as a diagnosis, not a score to maximise: a miss tells you which rule the
bot applies differently from the mentor (for example check 3 "no zone touched" = the mentor
trades zones the bot does not construct), and that is the place to adjust `config.yaml`.
