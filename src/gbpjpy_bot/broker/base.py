"""Broker interface.

Everything outside ``broker/`` talks to this interface only, so the strategy, the risk manager
and the engine run unchanged on the simulated :class:`~gbpjpy_bot.broker.csv_broker.PaperBroker`
(any OS) and on the MetaTrader 5 broker (Windows).

Conventions: all times are tz-aware UTC; candle frames follow ``models.CANDLE_COLUMNS`` and only
contain **closed** candles; prices are bid prices.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from gbpjpy_bot.models import Direction
from gbpjpy_bot.risk.manager import SymbolSpec


class BrokerError(Exception):
    """Any broker-layer failure."""


class BrokerConnectionError(BrokerError):
    """The terminal / connection is unavailable (the engine reconnects with backoff)."""


class NotDemoAccountError(BrokerError):
    """The connected account is not a DEMO account: no order may ever be sent."""


@dataclass(frozen=True)
class AccountInfo:
    """Account state (the account number and password are deliberately not part of it)."""

    balance: float
    equity: float
    currency: str
    is_demo: bool
    trade_mode: str  # "DEMO" | "CONTEST" | "REAL" | "PAPER" | "UNKNOWN"


@dataclass(frozen=True)
class Tick:
    """Latest quote."""

    bid: float
    ask: float
    time: pd.Timestamp

    @property
    def spread(self) -> float:
        return self.ask - self.bid


@dataclass(frozen=True)
class Position:
    """An open position."""

    ticket: int
    direction: Direction
    volume: float
    price_open: float
    sl: float  # 0.0 = none
    tp: float  # 0.0 = none
    time_open: pd.Timestamp
    magic: int
    comment: str = ""


@dataclass(frozen=True)
class ClosedTrade:
    """A position that has been closed (from the deal history)."""

    ticket: int
    direction: Direction
    volume: float
    price_open: float
    price_close: float
    pnl_usd: float  # profit + commission + swap
    time_open: pd.Timestamp
    time_close: pd.Timestamp
    reason: str  # "sl" | "tp" | "manual" | "other"


@dataclass(frozen=True)
class OrderResult:
    """Outcome of an order request."""

    ok: bool
    message: str
    ticket: int = 0
    price: float = 0.0
    retcode: int = 0


class BrokerBase(ABC):
    """Abstract broker; see module docstring for the conventions."""

    @abstractmethod
    def connect(self) -> None:
        """Connect and verify the account.

        Raises:
            BrokerConnectionError: terminal / login problem.
            NotDemoAccountError: the account is not a demo account.
        """

    @abstractmethod
    def disconnect(self) -> None:
        """Release the connection (never raises)."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Whether the connection is believed to be alive (cheap check, no I/O)."""

    @abstractmethod
    def now(self) -> pd.Timestamp:
        """The current time in UTC (simulated time for the paper broker)."""

    @abstractmethod
    def account_info(self) -> AccountInfo: ...

    @abstractmethod
    def symbol_spec(self, symbol: str) -> SymbolSpec:
        """Volume limits and USD value of one pip per 1.0 lot."""

    @abstractmethod
    def tick(self, symbol: str) -> Tick: ...

    @abstractmethod
    def get_m1_candles(self, symbol: str, count: int) -> pd.DataFrame:
        """The last ``count`` **closed** M1 candles (UTC index)."""

    @abstractmethod
    def positions(self, symbol: str, magic: int) -> list[Position]:
        """Open positions of this bot (filtered by symbol and magic number)."""

    @abstractmethod
    def closed_trades(self, magic: int, since: pd.Timestamp) -> list[ClosedTrade]:
        """Positions of this bot closed at or after ``since`` (UTC)."""

    @abstractmethod
    def open_position(
        self, symbol: str, direction: Direction, volume: float, sl: float, tp: float, magic: int, comment: str
    ) -> OrderResult:
        """Market order with SL and TP attached.  Demo accounts only."""

    @abstractmethod
    def modify_sl(self, ticket: int, sl: float, tp: float) -> OrderResult:
        """Move the stop-loss of an open position (``tp`` is re-sent unchanged)."""

    def close_position(self, position: Position, comment: str = "close") -> OrderResult:
        """Market-close an open position. Optional for brokers that only manage SL/TP exits."""
        raise BrokerError("close_position is not implemented for this broker")
