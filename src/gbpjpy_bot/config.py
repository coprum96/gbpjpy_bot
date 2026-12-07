"""Typed, validated loader for ``config.yaml``.

Every strategy / risk parameter lives in the YAML file; this module only
declares its shape.  Unknown keys are rejected so typos fail loudly, and all
configured file paths must be *relative* to the project root so the project
stays portable between the Mac (development) and the Windows machine (MT5).
"""

from __future__ import annotations

import os
import re
from datetime import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from gbpjpy_bot.timeutils import SERVER_TZ_TOKEN, TIMEFRAME_MINUTES, get_zoneinfo

CONFIG_FILENAME = "config.yaml"
CONFIG_ENV_VAR = "GBPJPY_BOT_CONFIG"

_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


class _Section(BaseModel):
    """Base class: forbid unknown keys, keep values immutable after load."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- helpers
def _check_relative_path(value: str) -> str:
    """Reject absolute paths (POSIX or Windows style) in config."""
    if PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute():
        raise ValueError(f"Path must be relative to the project root, got {value!r}")
    return value


def _check_timezone(value: str, allow_server: bool = False) -> str:
    if allow_server and value.lower() == SERVER_TZ_TOKEN:
        return value
    get_zoneinfo(value)  # raises ValueError on unknown names
    return value


def _check_timeframe(value: str) -> str:
    if value.upper() not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unknown timeframe {value!r}; supported: {sorted(TIMEFRAME_MINUTES)}")
    return value.upper()


# Validator functions shared by several sections (first arg named ``cls`` -> classmethod).
def _v_tz(cls: Any, v: str) -> str:
    return _check_timezone(v)


def _v_server_tz(cls: Any, v: str) -> str:
    return _check_timezone(v, allow_server=True)


def _v_tf(cls: Any, v: str) -> str:
    return _check_timeframe(v)


def _v_path(cls: Any, v: str) -> str:
    return _check_relative_path(v)


def parse_hhmm(value: str) -> time:
    """Parse ``"9:00"`` / ``"09:00"`` / ``"13:30"`` into a :class:`datetime.time`."""
    match = _TIME_RE.match(str(value).strip())
    if not match:
        raise ValueError(f"Time must look like 'H:MM' or 'HH:MM', got {value!r}")
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour > 23 or minute > 59:
        raise ValueError(f"Time out of range: {value!r}")
    return time(hour, minute)


# --------------------------------------------------------------------------- sections
class InstrumentCfg(_Section):
    symbol: str
    pip_size: float = Field(gt=0)
    point_size: float = Field(gt=0)
    psy_step_price: float = Field(gt=0)


class CredentialsEnvCfg(_Section):
    login: str
    password: str
    server: str
    terminal_path: str


class OrderCfg(_Section):
    magic_number: int
    deviation_points: int = Field(ge=0)
    comment: str
    type_filling: Literal["IOC", "FOK", "RETURN"]


class BrokerCfg(_Section):
    type: Literal["mt5", "csv"]
    server_timezone: str
    credentials_env: CredentialsEnvCfg
    connect_timeout_ms: int = Field(gt=0)
    order: OrderCfg
    pip_value_fallback_usd_per_lot: float = Field(gt=0)

    check_server_timezone = field_validator("server_timezone")(_v_tz)


class CsvDataCfg(_Section):
    m1: str
    timezone: str
    simulated_spread_pips: float = Field(ge=0)
    initial_balance: float = Field(gt=0)
    volume_min: float = Field(gt=0)
    volume_step: float = Field(gt=0)
    volume_max: float = Field(gt=0)

    check_m1 = field_validator("m1")(_v_path)
    check_timezone = field_validator("timezone")(_v_server_tz)


class TradingCfg(_Section):
    allowed_directions: list[Literal["long", "short"]]

    @field_validator("allowed_directions")
    @classmethod
    def _dirs(cls, v: list[str]) -> list[str]:
        if not v or len(set(v)) != len(v):
            raise ValueError("allowed_directions must be a non-empty list without duplicates")
        return v


class TimeframesCfg(_Section):
    context: list[str]
    direction: str
    entry: str
    history_bars: dict[str, int]

    @field_validator("context")
    @classmethod
    def _ctx(cls, v: list[str]) -> list[str]:
        return [_check_timeframe(tf) for tf in v]

    @field_validator("direction", "entry")
    @classmethod
    def _tf(cls, v: str) -> str:
        return _check_timeframe(v)

    @field_validator("history_bars")
    @classmethod
    def _hist(cls, v: dict[str, int]) -> dict[str, int]:
        out: dict[str, int] = {}
        for tf, bars in v.items():
            if bars <= 0:
                raise ValueError(f"history_bars[{tf}] must be > 0")
            out[_check_timeframe(tf)] = bars
        return out


class WeaknessCfg(_Section):
    enabled: bool
    timeframes: list[str]
    lower_high_after_impulse: bool
    min_impulse_pips: float = Field(gt=0)
    weakness_blocks_entry: bool

    @field_validator("timeframes")
    @classmethod
    def _tfs(cls, v: list[str]) -> list[str]:
        return [_check_timeframe(tf) for tf in v]


class TrendCfg(_Section):
    pivot_bars_each_side: int = Field(ge=1)
    agreement_mode: Literal["agree_or_h1_close_decides", "strict_agree"]
    h1_close_decides_when_ambiguous: bool
    m15_must_not_contradict_h1: bool
    weakness: WeaknessCfg


class WorkedOffCfg(_Section):
    touch_required: bool
    confirm_timeframe: str
    confirm_close_on_trade_side: bool
    reset_new_day: bool
    max_prior_touches: int = Field(ge=0)
    """How many earlier completed touch-and-reject episodes of a zone are tolerated (0 = the first one blocks it)."""

    check_confirm_timeframe = field_validator("confirm_timeframe")(_v_tf)


class PsyZonesCfg(_Section):
    enabled: bool
    half_width_pips: float = Field(gt=0)
    worked_off: WorkedOffCfg
    max_distance_to_zone_pips: float = Field(ge=0)
    levels_lookaround_pips: float = Field(gt=0)


class PocDailyCfg(_Section):
    enabled: bool
    use_previous_day: bool


class PocSecondaryCfg(_Section):
    enabled: bool
    lookback_days: int = Field(ge=1)


class PocCfg(_Section):
    enabled: bool
    source: Literal["tick_volume"]
    value_area_pct: float = Field(gt=0, le=100)
    price_bin_pips: float = Field(gt=0)
    day_timezone: str
    min_day_bars: int = Field(ge=0)
    daily: PocDailyCfg
    secondary: PocSecondaryCfg
    half_width_pips: float = Field(gt=0)

    check_day_timezone = field_validator("day_timezone")(_v_server_tz)


class M5ConfirmationCfg(_Section):
    swing_pivot_bars: int = Field(ge=1)
    impulse_lookback_bars: int = Field(ge=2)
    min_impulse_pips: float = Field(gt=0)
    require_close_beyond_last_swing: bool
    max_bars_after_pullback: int = Field(ge=1)
    min_pullback_pips: float = Field(ge=0)


class M1TriggerCfg(_Section):
    pattern: Literal["engulfing"]
    body_min_pct_of_range: float = Field(ge=0, le=100)
    body_min_pips: float = Field(ge=0)
    entry_mode: Literal["break_of_trigger_extreme"]
    entry_offset_pips: float = Field(ge=0)
    valid_candles: int = Field(ge=1)


class LiquiditySweepCfg(_Section):
    enabled: bool
    timeframes: list[str]
    local_extreme_lookback_bars: int = Field(ge=1)
    pierce_min_pips: float = Field(ge=0)
    pierce_max_pips: float = Field(gt=0)
    close_back_within_candles: int = Field(ge=1)

    @field_validator("timeframes")
    @classmethod
    def _tfs(cls, v: list[str]) -> list[str]:
        return [_check_timeframe(tf) for tf in v]

    @model_validator(mode="after")
    def _range(self) -> "LiquiditySweepCfg":
        if self.pierce_min_pips > self.pierce_max_pips:
            raise ValueError("pierce_min_pips must be <= pierce_max_pips")
        return self


class NoChaseCfg(_Section):
    enabled: bool
    impulse_timeframe: str
    min_distance_from_extreme_pips: float = Field(ge=0)
    min_pullback_pct_of_impulse: float = Field(ge=0, le=100)

    check_impulse_timeframe = field_validator("impulse_timeframe")(_v_tf)


class StopLossCfg(_Section):
    invalidation_swing_source: Literal["M5_pullback_swing"]
    buffer_pips: float = Field(ge=0)
    add_current_spread: bool
    max_distance_pips: float = Field(gt=0)
    skip_if_exceeded: bool


class BreakevenCfg(_Section):
    enabled: bool
    trigger_r: float = Field(gt=0)
    offset_pips: float = Field(ge=0)


class PartialCloseCfg(_Section):
    enabled: bool


class TakeProfitCfg(_Section):
    mode: Literal["next_zone_edge", "fixed_r", "next_zone_far"]
    """``next_zone_edge``: nearest opposing zone ahead; ``next_zone_far``: the zone after it; ``fixed_r``: ``fixed_r`` x the stop distance."""
    fixed_r: float = Field(gt=0)
    target_source: list[Literal["psy", "poc"]]
    zone_edge: Literal["near", "far", "center"]
    min_rr: float = Field(gt=0)
    skip_if_below_min_rr: bool
    no_target_found_action: Literal["skip"]
    breakeven: BreakevenCfg
    partial_close: PartialCloseCfg


class SpreadCfg(_Section):
    max_pips: float = Field(gt=0)


def _parse_time_value(v: Any) -> time:
    return v if isinstance(v, time) else parse_hhmm(v)


class TimeWindowCfg(_Section):
    """A same-day time window ``[start, end)``."""

    start: time
    end: time

    @field_validator("start", "end", mode="before")
    @classmethod
    def _parse(cls, v: Any) -> time:
        return _parse_time_value(v)

    @model_validator(mode="after")
    def _order(self) -> "TimeWindowCfg":
        if self.start >= self.end:
            raise ValueError("window start must be earlier than its end (windows cannot cross midnight)")
        return self


class RolloverBlockCfg(_Section):
    """Daily no-entry period; may cross midnight (e.g. 23:30-01:00)."""

    enabled: bool
    start: time
    end: time

    @field_validator("start", "end", mode="before")
    @classmethod
    def _parse(cls, v: Any) -> time:
        return _parse_time_value(v)


class FridayBlockCfg(_Section):
    enabled: bool
    weekday: int = Field(ge=0, le=6)
    after: time

    @field_validator("after", mode="before")
    @classmethod
    def _parse(cls, v: Any) -> time:
        return _parse_time_value(v)


class SessionCfg(_Section):
    timezone: str
    mode: Literal["windows", "any_time"]
    windows: list[TimeWindowCfg]
    trading_days: list[int]
    rollover_block: RolloverBlockCfg
    friday_block: FridayBlockCfg
    close_positions_at_end: bool

    check_timezone = field_validator("timezone")(_v_tz)

    @field_validator("windows")
    @classmethod
    def _windows(cls, v: list[TimeWindowCfg]) -> list[TimeWindowCfg]:
        if not v:
            raise ValueError("session.windows must contain at least one window")
        ordered = sorted(v, key=lambda w: w.start)
        for first, second in zip(ordered[:-1], ordered[1:]):
            if second.start < first.end:
                raise ValueError("session.windows must not overlap")
        return ordered

    @field_validator("trading_days")
    @classmethod
    def _days(cls, v: list[int]) -> list[int]:
        if not v or any(d < 0 or d > 6 for d in v):
            raise ValueError("trading_days must be a non-empty list of weekday numbers 0 (Mon) .. 6 (Sun)")
        return sorted(set(v))


class NewsBlackoutCfg(_Section):
    enabled: bool
    file: str
    file_timezone: str
    currencies: list[str]
    impacts: list[str]
    minutes_before: int = Field(ge=0)
    minutes_after: int = Field(ge=0)
    missing_file_action: Literal["block", "allow"]

    check_file = field_validator("file")(_v_path)
    check_file_timezone = field_validator("file_timezone")(_v_tz)


class ChecklistCfg(_Section):
    required_passes: int = Field(ge=10, le=10)  # hard rule: an entry needs all 10 checks
    log_all_checks: bool


class SmallAccountCfg(_Section):
    balance_threshold_usd: float = Field(gt=0)
    max_lot: float = Field(gt=0)


class RiskCfg(_Section):
    risk_per_trade_pct: float = Field(gt=0, le=100)
    rounding: Literal["down_to_volume_step"]
    small_account: SmallAccountCfg
    below_min_volume_action: Literal["skip", "use_min_lot_if_risk_le_1pct"]
    min_lot_max_risk_pct: float = Field(gt=0, le=100)
    max_trades_per_day: int = Field(ge=1)
    max_consecutive_stops: int = Field(ge=1)
    daily_loss_limit_pct: float = Field(gt=0, le=100)
    max_open_positions: int = Field(ge=1)
    day_boundary_timezone: str
    count_breakeven_exit_as_stop: bool
    state_file: str

    check_day_boundary_timezone = field_validator("day_boundary_timezone")(_v_tz)
    check_state_file = field_validator("state_file")(_v_path)


class JournalCfg(_Section):
    directory: str
    trades_file: str
    signals_file: str
    csv_enabled: bool
    sqlite_enabled: bool
    sqlite_file: str
    include_bonus_sweep_flag: bool

    check_directory = field_validator("directory")(_v_path)

    @field_validator("sqlite_file", "trades_file", "signals_file")
    @classmethod
    def _plain_name(cls, v: str) -> str:
        if "/" in v or "\\" in v or not v:
            raise ValueError("journal file names must be plain names inside journal.directory")
        return v


class LoggingCfg(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    directory: str
    file: str
    rotate_max_mb: int = Field(gt=0)
    backup_count: int = Field(ge=0)

    check_directory = field_validator("directory")(_v_path)


class ReconnectCfg(_Section):
    initial_delay_seconds: float = Field(gt=0)
    max_delay_seconds: float = Field(gt=0)
    backoff_factor: float = Field(ge=1)

    @model_validator(mode="after")
    def _order(self) -> "ReconnectCfg":
        if self.max_delay_seconds < self.initial_delay_seconds:
            raise ValueError("reconnect.max_delay_seconds must be >= initial_delay_seconds")
        return self


class EngineCfg(_Section):
    poll_interval_seconds: float = Field(gt=0)
    warmup_bars_required: int = Field(ge=1)
    incremental_fetch_bars: int = Field(ge=2)
    heartbeat_minutes: float = Field(gt=0)
    stop_file: str
    breakeven_tolerance_pips: float = Field(ge=0)
    reconnect: ReconnectCfg
    server_time_tolerance_seconds: float = Field(gt=0)
    tick_stale_seconds: float = Field(gt=0)

    check_stop_file = field_validator("stop_file")(_v_path)


class PaperCfg(_Section):
    directory: str

    check_directory = field_validator("directory")(_v_path)


class DemoRunCfg(_Section):
    """DEMO-only live runner for a frozen range-breakout preset (see ``demo-run``)."""

    preset: str = "trend_m15_ema50"
    magic_number: int = 20260606
    comment: str = "bot_trend_m15_ema50"
    risk_per_trade_pct: float = Field(default=0.5, gt=0)
    max_trades_per_day: int = Field(default=6, ge=1)
    max_consecutive_losses: int = Field(default=4, ge=1)
    max_daily_loss_r: float = Field(default=5.0, gt=0)
    max_spread_pips: float = Field(default=4.0, gt=0)
    m1_lookback_bars: int = Field(default=2500, ge=500)
    poll_interval_seconds: float = Field(default=5.0, gt=0)
    heartbeat_minutes: float = Field(default=5.0, gt=0)
    disconnect_alert_minutes: float = Field(default=2.0, gt=0)
    """Telegram alert if MT5 stays disconnected longer than this."""
    news_label_minutes: int = Field(default=60, ge=0)
    """Label (not filter) high-impact news within this many minutes of the trade time."""
    telegram_timeout_seconds: float = Field(default=5.0, gt=0)
    lock_file: str = "logs/demo_run.lock"
    trades_csv: str = "logs/demo_trades.csv"
    daily_summary_dir: str = "logs/demo_daily"
    state_file: str = "logs/demo_run_state.json"
    equity_curve_file: str = "logs/demo_equity.png"
    holdout_trades: int = Field(default=200, ge=0)
    holdout_avg_r: float = 0.039
    holdout_win_rate_pct: float = 45.0
    # Dry-run paper: spread models short ask triggers / context; R friction uses slippage only
    # (long fill is already ask; shorts shift SL/TP by spread in virtual_m5_exit).
    dry_run_spread_pips: float = Field(default=1.5, ge=0)
    dry_run_slippage_pips: float = Field(default=0.5, ge=0)
    # Dry-run / paper limits only (live DEMO orders keep risk_per_trade_pct / max_trades_per_day / max_daily_loss_r).
    dry_run_max_trades_per_day: int = Field(default=5, ge=1)
    dry_run_risk_per_trade_pct: float = Field(default=1.0, gt=0)
    dry_run_daily_stop_pct: float = Field(default=5.0, gt=0)
    """Halt new dry-run entries when realized R × risk_pct reaches −this % of balance (demo_lab: 5%)."""

    check_lock_file = field_validator("lock_file")(_v_path)
    check_trades_csv = field_validator("trades_csv")(_v_path)
    check_daily_summary_dir = field_validator("daily_summary_dir")(_v_path)
    check_state_file = field_validator("state_file")(_v_path)
    check_equity_curve_file = field_validator("equity_curve_file")(_v_path)


class NyResearchCfg(_Section):
    """New York Israel-session research lab (train/validation/hold-out; separate from London freeze)."""

    session_name: str = "ny_israel"
    """``range_breakout.sessions`` key: pre-NY range + entry window (Israel clocks by default)."""
    train_fraction: float = Field(default=0.6, gt=0, lt=1)
    validation_fraction: float = Field(default=0.2, gt=0, lt=1)
    min_trades_train_val: int = Field(default=150, ge=1)
    """Reject a preset unless train+validation trades reach this count."""
    reports_dir: str = "reports/ny"
    candidates: list[str] = Field(default_factory=list)
    """Small candidate list (max ~6). Names must exist under ``range_breakout.presets``."""

    check_reports_dir = field_validator("reports_dir")(_v_path)

    @model_validator(mode="after")
    def _fractions(self) -> "NyResearchCfg":
        if self.train_fraction + self.validation_fraction >= 1.0 - 1e-9:
            raise ValueError("ny_research train+validation fractions must leave a positive hold-out remainder")
        if len(self.candidates) > 6:
            raise ValueError("ny_research.candidates: keep the search small (max 6 presets)")
        if not self.candidates:
            raise ValueError("ny_research.candidates must list at least one preset")
        return self


class ExamplesCfg(_Section):
    file: str
    file_timezone: str
    tolerance_minutes: int = Field(ge=0)
    entry_tolerance_pips: float = Field(ge=0)

    check_file = field_validator("file")(_v_path)
    check_file_timezone = field_validator("file_timezone")(_v_tz)


class SweepCfg(_Section):
    min_rr: list[float]
    max_sl_pips: list[float]
    breakeven_trigger_r: list[Optional[float]]

    @field_validator("min_rr", "max_sl_pips", "breakeven_trigger_r")
    @classmethod
    def _non_empty(cls, v: list[Any]) -> list[Any]:
        if not v:
            raise ValueError("sweep lists must not be empty")
        if any(x is not None and x <= 0 for x in v):
            raise ValueError("sweep values must be > 0 (use null for 'breakeven off')")
        return v


class BacktestCfg(_Section):
    initial_balance: float = Field(gt=0)
    commission_usd_per_lot: float = Field(ge=0)
    output_dir: str
    min_trades_for_confidence: int = Field(ge=1)
    top_rows: int = Field(ge=1)
    sweep: SweepCfg

    check_output_dir = field_validator("output_dir")(_v_path)


class StudyServerTimeCfg(_Section):
    mode: Literal["israel_offset", "server_timezone"]
    server_to_israel_offset_hours: float = Field(ge=-12, le=12)
    weekly_open_tolerance_minutes: int = Field(ge=0)
    weekly_open_min_match_share: float = Field(gt=0, le=1)


class StudyDataChecksCfg(_Section):
    max_gap_minutes_in_windows: int = Field(ge=1)
    weekend_gap_min_hours: float = Field(gt=0)


class StudyCostsCfg(_Section):
    spread_safety_margin_pips: float = Field(ge=0)


class StudyRangeDaysCfg(_Section):
    atr_period: int = Field(ge=1)
    max_range_to_atr: float = Field(gt=0)
    min_day_candles: int = Field(ge=1)


class StudySplitCfg(_Section):
    first_fraction: float = Field(gt=0, lt=1)


class StudyStatisticsCfg(_Section):
    confidence_z: float = Field(gt=0)


class StudyFunnelCfg(_Section):
    """``funnel`` command: how much detail the rejection report prints."""

    top_reasons: int = Field(ge=1)
    examples: int = Field(ge=1)
    reason_max_chars: int = Field(ge=20)
    plausible_median_spread_pips: tuple[float, float]
    plausible_median_m1_range_pips: tuple[float, float]


class StudyCfg(_Section):
    """Step 6: measuring the unchanged rules on a real MT5 export (``study`` command)."""

    csv: str
    output_dir: str
    server_time: StudyServerTimeCfg
    data_checks: StudyDataChecksCfg
    costs: StudyCostsCfg
    range_days: StudyRangeDaysCfg
    split: StudySplitCfg
    statistics: StudyStatisticsCfg
    funnel: StudyFunnelCfg

    check_csv = field_validator("csv")(_v_path)
    check_output_dir = field_validator("output_dir")(_v_path)


class PresetCfg(_Section):
    """A named set of overrides (``dotted.key: value``) applied on top of the base settings (see ``presets.py``)."""

    description: str
    overrides: dict[str, Union[bool, int, float, str]]
    ladder: bool = False
    """``True`` = a single-relaxation experiment (not one of the four main presets); hidden from defaults."""



class RangeBreakoutSessionCfg(_Section):
    """One session's range / entry / forced-exit clocks.

    ``timezone`` defaults to the lab's Israel zone; cash-open New York experiments set ``America/New_York``.
    """

    name: str
    range_start: time
    range_end: time
    entry_start: time
    entry_end: time
    close_at: time
    timezone: Optional[str] = None

    @field_validator("range_start", "range_end", "entry_start", "entry_end", "close_at", mode="before")
    @classmethod
    def _parse(cls, v: Any) -> time:
        return _parse_time_value(v)

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        return _check_timezone(v)

    @model_validator(mode="after")
    def _order(self) -> "RangeBreakoutSessionCfg":
        if self.range_start >= self.range_end:
            raise ValueError(f"range_breakout session {self.name!r}: range_start must be before range_end")
        if self.entry_start >= self.entry_end:
            raise ValueError(f"range_breakout session {self.name!r}: entry_start must be before entry_end")
        if self.range_end > self.entry_start:
            raise ValueError(f"range_breakout session {self.name!r}: range must end at or before entry_start")
        if self.entry_end > self.close_at:
            raise ValueError(f"range_breakout session {self.name!r}: entry_end must be at or before close_at")
        return self


class RangeBreakoutTrendFilterCfg(_Section):
    enabled: bool
    timeframe: str
    ema_period: int = Field(ge=2)


class RangeBreakoutPresetCfg(_Section):
    description: str
    overrides: dict[str, Union[bool, int, float, str, list]] = Field(default_factory=dict)


class RangeBreakoutCfg(_Section):
    """London / Asian / New York range-breakout lab (separate from the engulfing checklist strategy)."""

    timezone: str
    entry_timeframe: str
    min_range_pips: float = Field(gt=0)
    max_range_pips: float = Field(gt=0)
    max_sl_pips: float = Field(gt=0)
    fixed_r: float = Field(gt=0)
    max_trades_per_day: int = Field(ge=1)
    max_trades_per_session: int = Field(ge=1)
    sessions_enabled: list[str]
    sessions: dict[str, RangeBreakoutSessionCfg]
    trend_filter: RangeBreakoutTrendFilterCfg
    entry_style: Literal["breakout", "fade", "retest"] = "breakout"
    """``breakout`` = first M5 close beyond the range; ``fade`` = mean reversion after a failed breakout; ``retest`` = breakout then retest."""
    fade_max_bars: int = Field(default=3, ge=1)
    """M5 candles after the breakout within which a close back inside the range may trigger a fade."""
    retest_max_bars: int = Field(default=6, ge=1)
    """M5 candles after the breakout within which a retest + close beyond the level may trigger entry."""
    require_london_same_direction: bool = False
    """If true, keep a New York signal only when London that calendar day broke out in the same direction."""
    presets: dict[str, RangeBreakoutPresetCfg]
    cache_dir: str
    results_dir: str

    check_timezone = field_validator("timezone")(_v_tz)

    @model_validator(mode="after")
    def _sessions_exist(self) -> "RangeBreakoutCfg":
        if self.min_range_pips >= self.max_range_pips:
            raise ValueError("range_breakout.min_range_pips must be < max_range_pips")
        if not self.sessions_enabled:
            raise ValueError("range_breakout.sessions_enabled must list at least one session")
        for name in self.sessions_enabled:
            if name not in self.sessions:
                raise ValueError(f"range_breakout.sessions_enabled has unknown session {name!r}")
        if "base" not in self.presets:
            raise ValueError("range_breakout.presets.base is required")
        if self.presets["base"].overrides:
            raise ValueError("range_breakout.presets.base must have no overrides")
        return self


class Config(_Section):
    """Root configuration object (one field per YAML section)."""

    instrument: InstrumentCfg
    broker: BrokerCfg
    csv_data: CsvDataCfg
    trading: TradingCfg
    timeframes: TimeframesCfg
    trend: TrendCfg
    psy_zones: PsyZonesCfg
    poc: PocCfg
    m5_confirmation: M5ConfirmationCfg
    m1_trigger: M1TriggerCfg
    liquidity_sweep: LiquiditySweepCfg
    no_chase_rule: NoChaseCfg
    stop_loss: StopLossCfg
    take_profit: TakeProfitCfg
    spread: SpreadCfg
    session: SessionCfg
    news_blackout: NewsBlackoutCfg
    checklist: ChecklistCfg
    risk: RiskCfg
    journal: JournalCfg
    logging: LoggingCfg
    engine: EngineCfg
    paper: PaperCfg
    examples: ExamplesCfg
    backtest: BacktestCfg
    study: StudyCfg
    range_breakout: RangeBreakoutCfg
    demo_run: DemoRunCfg = Field(default_factory=DemoRunCfg)
    ny_research: NyResearchCfg
    presets: dict[str, PresetCfg]

    _root: Path = PrivateAttr(default_factory=Path.cwd)

    @property
    def root(self) -> Path:
        """Project root directory (the folder that contains ``config.yaml``)."""
        return self._root

    def resolve_path(self, relative: str) -> Path:
        """Resolve a config-relative path against the project root."""
        _check_relative_path(relative)
        return (self._root / relative).resolve()

    def server_timezone_for(self, name: str) -> str:
        """Expand the ``"server"`` token to the configured broker time-zone name."""
        return self.broker.server_timezone if name.lower() == SERVER_TZ_TOKEN else name


def find_config_path(start: Optional[Path] = None) -> Path:
    """Locate ``config.yaml``.

    Order: ``$GBPJPY_BOT_CONFIG`` -> ``config.yaml`` in ``start`` (default:
    current directory) or any parent directory.

    Raises:
        FileNotFoundError: if nothing is found.
    """
    env_value = os.environ.get(CONFIG_ENV_VAR)
    if env_value:
        return Path(env_value)
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        candidate = folder / CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"{CONFIG_FILENAME} not found from {here}; run from the project folder "
        f"or set ${CONFIG_ENV_VAR}"
    )


def load_config(path: Optional[Path] = None) -> Config:
    """Load and validate the configuration.

    Args:
        path: path to a YAML file; default: :func:`find_config_path`.

    Raises:
        FileNotFoundError: if the file does not exist.
        pydantic.ValidationError: if the content is invalid.
    """
    config_path = Path(path) if path is not None else find_config_path()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping at the top level")
    cfg = Config.model_validate(raw)
    cfg._root = config_path.resolve().parent
    from gbpjpy_bot.presets import validate_presets  # local import: presets.py imports this module

    validate_presets(cfg)
    return cfg


def apply_overrides(cfg: Config, **changes: Any) -> Config:
    """Return a validated copy of ``cfg`` with dotted-path changes.

    Keys use ``__`` as separator: ``apply_overrides(cfg, stop_loss__max_distance_pips=10)``.

    Raises:
        KeyError: for a path that does not exist (typos must not pass silently).
        pydantic.ValidationError: if the changed config is invalid.
    """
    data = cfg.model_dump(mode="python")
    for dotted, value in changes.items():
        keys = dotted.split("__")
        target: Any = data
        for key in keys[:-1]:
            target = target[key]
        if keys[-1] not in target:
            raise KeyError(dotted)
        target[keys[-1]] = value
    new = Config.model_validate(data)
    new._root = cfg.root
    return new
