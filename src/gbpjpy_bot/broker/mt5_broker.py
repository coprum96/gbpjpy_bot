"""MetaTrader 5 broker (Windows + MT5 terminal + the ``MetaTrader5`` package).

**DEMO ONLY - hard-coded.**  There is no configuration switch for it:

* :meth:`MT5Broker.connect` verifies ``account_info().trade_mode`` and raises
  :class:`NotDemoAccountError` (after shutting the terminal connection down) unless it is
  ``ACCOUNT_TRADE_MODE_DEMO``;
* :meth:`open_position` and :meth:`modify_sl` re-read the account type *before every request* and
  refuse with :class:`NotDemoAccountError` - ``order_send`` is never reached on a real or contest account.

The ``MetaTrader5`` module is imported lazily and only on Windows.  Credentials come from environment
variables (names in ``broker.credentials_env``; values in the git-ignored ``.env``) and are never logged.

MT5 reports time as "server time stored as if it were UTC" (epoch seconds of the server wall clock).  All
such values are converted with ``broker.server_timezone``; ``check-config`` verifies that setting.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional

import pandas as pd

from gbpjpy_bot.broker.base import (
    AccountInfo,
    BrokerBase,
    BrokerConnectionError,
    BrokerError,
    ClosedTrade,
    NotDemoAccountError,
    OrderResult,
    Position,
    Tick,
)
from gbpjpy_bot.config import Config
from gbpjpy_bot.models import CANDLE_COLUMNS, Direction
from gbpjpy_bot.risk.manager import SymbolSpec
from gbpjpy_bot.timeutils import get_zoneinfo, to_utc_timestamp

logger = logging.getLogger("gbpjpy_bot.broker.mt5")

DEMO_TRADE_MODE = 0
"""``ACCOUNT_TRADE_MODE_DEMO`` of the MT5 API (hard-coded on purpose; compared against the module's own constant too)."""

_TRADE_MODE_NAMES = {0: "DEMO", 1: "CONTEST", 2: "REAL"}
_RETCODES_OK = (10008, 10009)  # TRADE_RETCODE_PLACED, TRADE_RETCODE_DONE
_DEAL_REASONS = {4: "sl", 5: "tp"}  # DEAL_REASON_SL, DEAL_REASON_TP
_HISTORY_MARGIN = timedelta(days=2)


def load_mt5_module() -> Any:
    """Import ``MetaTrader5`` (Windows only).

    Raises:
        BrokerError: on other operating systems or if the package is missing.
    """
    if sys.platform != "win32":
        raise BrokerError("MetaTrader5 works only on Windows (with the MT5 terminal installed); use `paper` on this OS")
    try:
        return importlib.import_module("MetaTrader5")
    except ImportError as exc:
        raise BrokerError("the MetaTrader5 package is not installed (pip install MetaTrader5, Windows only)") from exc


class MT5Broker(BrokerBase):
    """Broker implementation on the MetaTrader5 Python API.

    Args:
        cfg: configuration.
        mt5_module: injected API module (tests); ``None`` imports the real package lazily.
        env: environment mapping holding the credentials (default ``os.environ``).
    """

    def __init__(self, cfg: Config, *, mt5_module: Any = None, env: Optional[Mapping[str, str]] = None) -> None:
        self.cfg = cfg
        self._mt5 = mt5_module
        self._env = env if env is not None else os.environ
        self._connected = False
        self._server_zone = get_zoneinfo(cfg.broker.server_timezone)

    # ------------------------------------------------------------------ helpers
    @property
    def mt5(self) -> Any:
        if self._mt5 is None:
            self._mt5 = load_mt5_module()
        return self._mt5

    def _to_utc(self, epoch_seconds: float) -> pd.Timestamp:
        """MT5 'server time as epoch' -> UTC."""
        naive = pd.Timestamp(datetime.utcfromtimestamp(float(epoch_seconds)))
        return to_utc_timestamp(naive, self._server_zone)

    def _server_naive(self, moment: pd.Timestamp) -> datetime:
        """UTC -> naive server wall-clock datetime (what MT5 history calls expect)."""
        return moment.tz_convert(self._server_zone).tz_localize(None).to_pydatetime()

    def _last_error(self) -> str:
        try:
            return str(self.mt5.last_error())
        except Exception:  # noqa: BLE001 - diagnostics only
            return "unknown"

    def _guard_connection(self) -> None:
        if not self._connected:
            raise BrokerConnectionError("MT5 is not connected")

    @staticmethod
    def trade_mode_name(mode: int) -> str:
        return _TRADE_MODE_NAMES.get(int(mode), "UNKNOWN")

    def _require_demo(self) -> None:
        """The hard DEMO guard: raise unless the *current* account is a demo account."""
        info = self.mt5.account_info()
        if info is None:
            raise BrokerConnectionError(f"account_info() failed: {self._last_error()}")
        mode = int(info.trade_mode)
        module_demo = getattr(self.mt5, "ACCOUNT_TRADE_MODE_DEMO", DEMO_TRADE_MODE)
        if mode != DEMO_TRADE_MODE or mode != module_demo:
            raise NotDemoAccountError(
                f"account trade mode is {self.trade_mode_name(mode)}, not DEMO - refusing to trade (this bot is demo-only)"
            )

    # --------------------------------------------------------------- connection
    def connect(self) -> None:
        names = self.cfg.broker.credentials_env
        kwargs: dict[str, Any] = {"timeout": self.cfg.broker.connect_timeout_ms}
        terminal_path = self._env.get(names.terminal_path, "").strip()
        if terminal_path:
            kwargs["path"] = terminal_path
        login = self._env.get(names.login, "").strip()
        if login:
            try:
                kwargs["login"] = int(login)
            except ValueError as exc:
                raise BrokerConnectionError(f"{names.login} must be a number") from exc
            kwargs["password"] = self._env.get(names.password, "")
            server = self._env.get(names.server, "").strip()
            if server:
                kwargs["server"] = server
        if not self.mt5.initialize(**kwargs):
            raise BrokerConnectionError(f"MT5 initialize() failed: {self._last_error()}")
        self._connected = True
        try:
            self._require_demo()
            symbol = self.cfg.instrument.symbol
            if not self.mt5.symbol_select(symbol, True):
                raise BrokerConnectionError(f"symbol {symbol} is not available on this account")
        except BaseException:
            self.disconnect()
            raise
        logger.info("MT5 connected (account type DEMO)")

    def disconnect(self) -> None:
        try:
            if self._mt5 is not None:
                self._mt5.shutdown()
        except Exception:  # noqa: BLE001 - never raises
            logger.debug("MT5 shutdown raised", exc_info=True)
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def now(self) -> pd.Timestamp:
        """System clock in UTC (``check-config`` reports its difference to the server clock)."""
        return pd.Timestamp.now(tz="UTC")

    def server_time_report(self, symbol: str) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
        """``(reported_server_clock, converted_to_utc, system_utc)`` from the latest tick.

        ``reported_server_clock`` is the tick time exactly as MT5 delivers it (a naive wall-clock
        timestamp in server time); ``converted_to_utc`` applies ``broker.server_timezone``.
        """
        self._guard_connection()
        raw = self.mt5.symbol_info_tick(symbol)
        if raw is None:
            raise BrokerConnectionError(f"symbol_info_tick({symbol}) failed: {self._last_error()}")
        reported = pd.Timestamp(datetime.utcfromtimestamp(float(raw.time)))
        return reported, self._to_utc(raw.time), self.now()

    # -------------------------------------------------------------- market data
    def account_info(self) -> AccountInfo:
        self._guard_connection()
        info = self.mt5.account_info()
        if info is None:
            self._connected = False
            raise BrokerConnectionError(f"account_info() failed: {self._last_error()}")
        mode = int(info.trade_mode)
        return AccountInfo(float(info.balance), float(info.equity), str(info.currency), mode == DEMO_TRADE_MODE, self.trade_mode_name(mode))

    def symbol_spec(self, symbol: str) -> SymbolSpec:
        self._guard_connection()
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise BrokerError(f"symbol_info({symbol}) failed: {self._last_error()}")
        if not info.trade_tick_size:
            raise BrokerError(f"{symbol}: trade_tick_size is 0, cannot derive the pip value")
        pip_value = float(info.trade_tick_value) / float(info.trade_tick_size) * self.cfg.instrument.pip_size
        return SymbolSpec(float(info.volume_min), float(info.volume_step), float(info.volume_max), pip_value)

    def tick(self, symbol: str) -> Tick:
        self._guard_connection()
        raw = self.mt5.symbol_info_tick(symbol)
        if raw is None:
            self._connected = False
            raise BrokerConnectionError(f"symbol_info_tick({symbol}) failed: {self._last_error()}")
        return Tick(float(raw.bid), float(raw.ask), self._to_utc(raw.time))

    def get_m1_candles(self, symbol: str, count: int) -> pd.DataFrame:
        self._guard_connection()
        # start position 1 skips the candle that is still forming
        rates = self.mt5.copy_rates_from_pos(symbol, self.mt5.TIMEFRAME_M1, 1, int(count))
        if rates is None:
            self._connected = False
            raise BrokerConnectionError(f"copy_rates_from_pos failed: {self._last_error()}")
        if len(rates) == 0:
            return pd.DataFrame(columns=list(CANDLE_COLUMNS), index=pd.DatetimeIndex([], tz="UTC", name="time"), dtype="float64")
        frame = pd.DataFrame(rates)
        index = pd.DatetimeIndex([self._to_utc(t) for t in frame["time"]], name="time")
        out = frame.loc[:, ["open", "high", "low", "close", "tick_volume", "spread"]].astype("float64")
        out.index = index
        return out.loc[:, list(CANDLE_COLUMNS)]

    # ---------------------------------------------------------------- positions
    def _position_from(self, raw: Any) -> Position:
        direction: Direction = "long" if int(raw.type) == 0 else "short"
        return Position(
            ticket=int(raw.ticket),
            direction=direction,
            volume=float(raw.volume),
            price_open=float(raw.price_open),
            sl=float(raw.sl),
            tp=float(raw.tp),
            time_open=self._to_utc(raw.time),
            magic=int(raw.magic),
            comment=str(getattr(raw, "comment", "")),
        )

    def positions(self, symbol: str, magic: int) -> list[Position]:
        self._guard_connection()
        raw = self.mt5.positions_get(symbol=symbol)
        if raw is None:
            self._connected = False
            raise BrokerConnectionError(f"positions_get failed: {self._last_error()}")
        return [self._position_from(p) for p in raw if int(p.magic) == magic]

    def closed_trades(self, magic: int, since: pd.Timestamp) -> list[ClosedTrade]:
        self._guard_connection()
        start = self._server_naive(since - _HISTORY_MARGIN)
        end = self._server_naive(self.now() + _HISTORY_MARGIN)
        deals = self.mt5.history_deals_get(start, end)
        if deals is None:
            self._connected = False
            raise BrokerConnectionError(f"history_deals_get failed: {self._last_error()}")
        by_position: dict[int, dict[str, Any]] = {}
        for deal in deals:
            if int(deal.magic) != magic or int(deal.entry) not in (0, 1):  # DEAL_ENTRY_IN / DEAL_ENTRY_OUT
                continue
            slot = by_position.setdefault(int(deal.position_id), {})
            slot["in" if int(deal.entry) == 0 else "out"] = deal
        result: list[ClosedTrade] = []
        for position_id, slot in by_position.items():
            if "in" not in slot or "out" not in slot:
                continue
            opened, closed = slot["in"], slot["out"]
            time_close = self._to_utc(closed.time)
            if time_close < since:
                continue
            # the closing deal of a long is a sell and vice versa; the opening deal tells the direction
            direction: Direction = "long" if int(opened.type) == 0 else "short"
            pnl = float(closed.profit) + float(closed.commission) + float(closed.swap) + float(opened.commission)
            result.append(
                ClosedTrade(
                    ticket=position_id,
                    direction=direction,
                    volume=float(opened.volume),
                    price_open=float(opened.price),
                    price_close=float(closed.price),
                    pnl_usd=pnl,
                    time_open=self._to_utc(opened.time),
                    time_close=time_close,
                    reason=_DEAL_REASONS.get(int(closed.reason), "manual" if int(closed.reason) in (0, 1, 2, 3) else "other"),
                )
            )
        return sorted(result, key=lambda t: t.time_close)

    # ------------------------------------------------------------------- orders
    def _filling(self) -> int:
        name = self.cfg.broker.order.type_filling
        return int(getattr(self.mt5, f"ORDER_FILLING_{name}"))

    def _result(self, result: Any) -> OrderResult:
        if result is None:
            return OrderResult(False, f"order_send returned None: {self._last_error()}")
        retcode = int(result.retcode)
        ok = retcode in _RETCODES_OK
        return OrderResult(
            ok,
            str(getattr(result, "comment", "")) or f"retcode {retcode}",
            ticket=int(getattr(result, "order", 0) or 0),  # a market order's ticket is the position ticket (hedging account)
            price=float(getattr(result, "price", 0.0) or 0.0),
            retcode=retcode,
        )

    def open_position(
        self, symbol: str, direction: Direction, volume: float, sl: float, tp: float, magic: int, comment: str
    ) -> OrderResult:
        self._guard_connection()
        self._require_demo()  # hard guard, before every order
        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None:
            self._connected = False
            raise BrokerConnectionError(f"symbol_info_tick({symbol}) failed: {self._last_error()}")
        buy = direction == "long"
        request = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(volume),
            "type": self.mt5.ORDER_TYPE_BUY if buy else self.mt5.ORDER_TYPE_SELL,
            "price": float(tick.ask if buy else tick.bid),
            "sl": float(sl),
            "tp": float(tp),
            "deviation": self.cfg.broker.order.deviation_points,
            "magic": int(magic),
            "comment": comment,
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self._filling(),
        }
        return self._result(self.mt5.order_send(request))

    def modify_sl(self, ticket: int, sl: float, tp: float) -> OrderResult:
        self._guard_connection()
        self._require_demo()
        request = {
            "action": self.mt5.TRADE_ACTION_SLTP,
            "position": int(ticket),
            "symbol": self.cfg.instrument.symbol,
            "sl": float(sl),
            "tp": float(tp),
        }
        return self._result(self.mt5.order_send(request))

    def close_position(self, position: Position, comment: str = "close") -> OrderResult:
        """Market-close by ticket (demo guard applied). Used for London ``close_at`` force-flat."""
        self._guard_connection()
        self._require_demo()
        symbol = self.cfg.instrument.symbol
        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None:
            self._connected = False
            raise BrokerConnectionError(f"symbol_info_tick({symbol}) failed: {self._last_error()}")
        buy_to_close = position.direction == "short"
        request = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(position.volume),
            "type": self.mt5.ORDER_TYPE_BUY if buy_to_close else self.mt5.ORDER_TYPE_SELL,
            "position": int(position.ticket),
            "price": float(tick.ask if buy_to_close else tick.bid),
            "deviation": self.cfg.broker.order.deviation_points,
            "magic": int(position.magic),
            "comment": comment[:31],
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self._filling(),
        }
        return self._result(self.mt5.order_send(request))
