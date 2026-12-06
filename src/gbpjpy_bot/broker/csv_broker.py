"""Paper broker: a simulated broker that replays the M1 CSV history (any OS, no terminal).

Time advances through :meth:`PaperBroker.steps`: every M1 candle yields four ticks following the
conventional OHLC path (bullish candle ``O -> L -> H -> C``, bearish ``O -> H -> L -> C``), 15 s apart.
Quotes: bid = candle price, ask = bid + the candle's spread (``csv_data.simulated_spread_pips`` when the
CSV has none).  Positions close on SL/TP at those ticks (gaps exit at the tick price); the stop-loss
is honoured like a real broker would: moving it to a level the market is already beyond is rejected.

This broker is *always* a demo/paper account.  It is not the backtester (``backtest`` is the fast,
conservative simulator); it exists to exercise the live engine - orders, breakeven, journal, crash
recovery - end to end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import pandas as pd

from gbpjpy_bot.broker.base import (
    AccountInfo,
    BrokerBase,
    BrokerConnectionError,
    ClosedTrade,
    OrderResult,
    Position,
    Tick,
)
from gbpjpy_bot.config import Config
from gbpjpy_bot.models import Direction, validate_candles
from gbpjpy_bot.risk.manager import SymbolSpec

RETCODE_OK = 10009
RETCODE_REJECTED = 10013
RETCODE_INVALID_VOLUME = 10014
RETCODE_INVALID_STOPS = 10016

_SUBTICKS = 4
_MINUTE_SECONDS = 60


@dataclass
class _PaperPosition:
    ticket: int
    direction: Direction
    volume: float
    price_open: float
    sl: float
    tp: float
    time_open: pd.Timestamp
    magic: int
    comment: str


class PaperBroker(BrokerBase):
    """Simulated broker over an M1 candle frame.

    Args:
        cfg: configuration (symbol limits, pip value fallback, commission, spread).
        m1: M1 candle frame (UTC).
        initial_balance: starting balance (default ``csv_data.initial_balance``).
        start: first candle to play (default: the first candle); earlier candles are history.
    """

    def __init__(
        self,
        cfg: Config,
        m1: pd.DataFrame,
        *,
        initial_balance: Optional[float] = None,
        start: Optional[pd.Timestamp] = None,
    ) -> None:
        validate_candles(m1)
        self.cfg = cfg
        self.m1 = m1
        self.balance = float(initial_balance if initial_balance is not None else cfg.csv_data.initial_balance)
        self._cursor = int(m1.index.searchsorted(start)) if start is not None else 0
        self._tick: Optional[Tick] = None
        self._positions: dict[int, _PaperPosition] = {}
        self._closed: list[ClosedTrade] = []
        self._next_ticket = 1
        self._connected = False
        self.available = True
        """Set to ``False`` to simulate a terminal outage (every call raises ``BrokerConnectionError``)."""
        self.orders_sent = 0

    # ----------------------------------------------------------------- connection
    def _require(self) -> None:
        if not self.available:
            self._connected = False
            raise BrokerConnectionError("paper broker: simulated connection loss")
        if not self._connected:
            raise BrokerConnectionError("paper broker: not connected")

    def connect(self) -> None:
        if not self.available:
            raise BrokerConnectionError("paper broker: simulated connection loss")
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected and self.available

    def now(self) -> pd.Timestamp:
        if self._tick is not None:
            return self._tick.time
        return self.m1.index[self._cursor] if len(self.m1) else pd.Timestamp("1970-01-01", tz="UTC")

    # ---------------------------------------------------------------- market data
    def account_info(self) -> AccountInfo:
        self._require()
        equity = self.balance + sum(self._floating(p) for p in self._positions.values())
        return AccountInfo(self.balance, equity, "USD", True, "PAPER")

    def symbol_spec(self, symbol: str) -> SymbolSpec:
        self._require()
        data = self.cfg.csv_data
        return SymbolSpec(data.volume_min, data.volume_step, data.volume_max, self.cfg.broker.pip_value_fallback_usd_per_lot)

    def tick(self, symbol: str) -> Tick:
        self._require()
        if self._tick is None:
            raise BrokerConnectionError("paper broker: no tick yet (the replay has not started)")
        return self._tick

    def get_m1_candles(self, symbol: str, count: int) -> pd.DataFrame:
        self._require()
        return self.m1.iloc[max(0, self._cursor - count) : self._cursor]

    # ------------------------------------------------------------------ positions
    def positions(self, symbol: str, magic: int) -> list[Position]:
        self._require()
        return [
            Position(p.ticket, p.direction, p.volume, p.price_open, p.sl, p.tp, p.time_open, p.magic, p.comment)
            for p in self._positions.values()
            if p.magic == magic
        ]

    def closed_trades(self, magic: int, since: pd.Timestamp) -> list[ClosedTrade]:
        self._require()
        return [t for t in self._closed if t.time_close >= since]

    def open_position(
        self, symbol: str, direction: Direction, volume: float, sl: float, tp: float, magic: int, comment: str
    ) -> OrderResult:
        self._require()
        tick = self.tick(symbol)
        spec = self.symbol_spec(symbol)
        self.orders_sent += 1
        steps = round(volume / spec.volume_step)
        if volume < spec.volume_min - 1e-9 or volume > spec.volume_max + 1e-9 or abs(steps * spec.volume_step - volume) > 1e-9:
            return OrderResult(False, f"invalid volume {volume}", retcode=RETCODE_INVALID_VOLUME)
        price = tick.ask if direction == "long" else tick.bid
        bad = (direction == "long" and not (sl < tick.bid and tp > tick.ask)) or (
            direction == "short" and not (sl > tick.ask and tp < tick.bid)
        )
        if bad:
            return OrderResult(False, "invalid stops (SL/TP on the wrong side of the market)", retcode=RETCODE_INVALID_STOPS)
        ticket = self._next_ticket
        self._next_ticket += 1
        self._positions[ticket] = _PaperPosition(ticket, direction, volume, price, sl, tp, tick.time, magic, comment)
        return OrderResult(True, "done", ticket=ticket, price=price, retcode=RETCODE_OK)

    def modify_sl(self, ticket: int, sl: float, tp: float) -> OrderResult:
        self._require()
        pos = self._positions.get(ticket)
        tick = self.tick("")
        if pos is None:
            return OrderResult(False, f"position {ticket} not found", retcode=RETCODE_REJECTED)
        wrong_side = sl > tick.bid if pos.direction == "long" else sl < tick.ask
        if wrong_side:
            return OrderResult(False, "invalid stops: the market is already beyond the new stop", retcode=RETCODE_INVALID_STOPS)
        pos.sl, pos.tp = sl, tp
        return OrderResult(True, "done", ticket=ticket, retcode=RETCODE_OK)

    def close_position(self, position: Position, comment: str = "close") -> OrderResult:
        self._require()
        pos = self._positions.get(position.ticket)
        if pos is None:
            return OrderResult(False, f"position {position.ticket} not found", retcode=RETCODE_REJECTED)
        tick = self.tick("")
        exit_price = tick.bid if pos.direction == "long" else tick.ask
        pnl = self._pnl(pos, exit_price)
        self._closed.append(
            ClosedTrade(
                ticket=pos.ticket,
                direction=pos.direction,
                volume=pos.volume,
                price_open=pos.price_open,
                price_close=exit_price,
                pnl_usd=pnl,
                time_open=pos.time_open,
                time_close=tick.time,
                reason="manual",
            )
        )
        del self._positions[pos.ticket]
        return OrderResult(True, comment or "closed", ticket=pos.ticket, price=exit_price, retcode=RETCODE_OK)

    # --------------------------------------------------------------- replay driver
    @property
    def exhausted(self) -> bool:
        return self._cursor >= len(self.m1)

    def steps(self) -> Iterator[pd.Timestamp]:
        """Advance the simulated market tick by tick; yields the tick time after every update.

        The caller (the engine runner) does its work between ``next()`` calls.
        """
        pip = self.cfg.instrument.pip_size
        default_spread = self.cfg.csv_data.simulated_spread_pips * pip
        point = self.cfg.instrument.point_size
        while self._cursor < len(self.m1):
            row = self.m1.iloc[self._cursor]
            opened = self.m1.index[self._cursor]
            spread = float(row["spread"]) * point if float(row["spread"]) > 0 else default_spread
            o, h, l, c = (float(row[k]) for k in ("open", "high", "low", "close"))
            path = (o, l, h, c) if c >= o else (o, h, l, c)
            for j, price in enumerate(path):
                moment = opened + pd.Timedelta(seconds=j * _MINUTE_SECONDS // _SUBTICKS)
                self._tick = Tick(price, price + spread, moment)
                self._check_exits()
                yield moment
            self._cursor += 1

    # ------------------------------------------------------------------- internals
    def _pip_value(self) -> float:
        return self.cfg.broker.pip_value_fallback_usd_per_lot

    def _floating(self, pos: _PaperPosition) -> float:
        if self._tick is None:
            return 0.0
        exit_price = self._tick.bid if pos.direction == "long" else self._tick.ask
        return self._pnl(pos, exit_price)

    def _pnl(self, pos: _PaperPosition, exit_price: float) -> float:
        pips = ((exit_price - pos.price_open) if pos.direction == "long" else (pos.price_open - exit_price)) / self.cfg.instrument.pip_size
        return pips * self._pip_value() * pos.volume - self.cfg.backtest.commission_usd_per_lot * pos.volume

    def _check_exits(self) -> None:
        tick = self._tick
        assert tick is not None
        for pos in list(self._positions.values()):
            if pos.direction == "long":
                if pos.sl and tick.bid <= pos.sl:
                    self._close(pos, min(pos.sl, tick.bid), "sl")
                elif pos.tp and tick.bid >= pos.tp:
                    self._close(pos, pos.tp, "tp")
            else:
                if pos.sl and tick.ask >= pos.sl:
                    self._close(pos, max(pos.sl, tick.ask), "sl")
                elif pos.tp and tick.ask <= pos.tp:
                    self._close(pos, pos.tp, "tp")

    def _close(self, pos: _PaperPosition, price: float, reason: str) -> None:
        assert self._tick is not None
        pnl = self._pnl(pos, price)
        self.balance += pnl
        self._closed.append(
            ClosedTrade(pos.ticket, pos.direction, pos.volume, pos.price_open, price, pnl, pos.time_open, self._tick.time, reason)
        )
        del self._positions[pos.ticket]


CsvBroker = PaperBroker
"""Alias: the "csv broker" is the paper broker."""
