"""MT5Broker against a fake ``MetaTrader5`` module: the hard DEMO-only guard, time conversion, parsing."""

from __future__ import annotations

import calendar
import logging
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from gbpjpy_bot.broker.base import BrokerConnectionError, BrokerError, NotDemoAccountError
from gbpjpy_bot.broker.mt5_broker import MT5Broker, load_mt5_module

FAKE_PASSWORD = "not-a-real-password-xyz"
FAKE_LOGIN = "1234567"
ENV = {"MT5_LOGIN": FAKE_LOGIN, "MT5_PASSWORD": FAKE_PASSWORD, "MT5_SERVER": "Fake-Demo"}


def epoch(text: str) -> int:
    """Epoch seconds of a wall-clock time written as if it were UTC (MT5's way of reporting server time)."""
    return calendar.timegm(pd.Timestamp(text).timetuple())


class FakeMT5:
    """Just enough of the MetaTrader5 API; records every call."""

    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2
    TIMEFRAME_M1 = 1
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_SLTP = 6
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_RETURN = 2

    def __init__(self, trade_mode: int = 0) -> None:
        self.trade_mode = trade_mode
        self.calls: list[str] = []
        self.initialize_kwargs: dict[str, Any] = {}
        self.order_requests: list[dict[str, Any]] = []
        self.rates_args: Optional[tuple] = None
        self.tick_time = epoch("2026-01-14 12:00:00")  # server wall clock (Athens, winter = UTC+2)
        self.deals: list[Any] = []
        self.position_rows: list[Any] = []
        self.initialize_ok = True

    def initialize(self, **kwargs: Any) -> bool:
        self.calls.append("initialize")
        self.initialize_kwargs = kwargs
        return self.initialize_ok

    def shutdown(self) -> None:
        self.calls.append("shutdown")

    def last_error(self) -> tuple[int, str]:
        return (1, "fake error")

    def account_info(self) -> Any:
        return SimpleNamespace(trade_mode=self.trade_mode, balance=1000.0, equity=1001.0, currency="USD")

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        return True

    def symbol_info(self, symbol: str) -> Any:
        return SimpleNamespace(volume_min=0.01, volume_step=0.01, volume_max=100.0, trade_tick_size=0.001, trade_tick_value=0.0065)

    def symbol_info_tick(self, symbol: str) -> Any:
        return SimpleNamespace(bid=190.000, ask=190.015, time=self.tick_time)

    def copy_rates_from_pos(self, symbol: str, timeframe: int, start_pos: int, count: int) -> Any:
        self.rates_args = (symbol, timeframe, start_pos, count)
        dtype = [("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8")]
        rows = [(epoch("2026-01-14 11:58:00"), 190.0, 190.1, 189.9, 190.05, 10, 15, 0), (epoch("2026-01-14 11:59:00"), 190.05, 190.2, 190.0, 190.1, 12, 16, 0)]
        return np.array(rows, dtype=dtype)

    def positions_get(self, symbol: Optional[str] = None) -> Any:
        return tuple(self.position_rows)

    def history_deals_get(self, start: Any, end: Any) -> Any:
        return tuple(self.deals)

    def order_send(self, request: dict[str, Any]) -> Any:
        self.calls.append("order_send")
        self.order_requests.append(request)
        return SimpleNamespace(retcode=10009, order=555, price=190.015, comment="done")


def make_broker(cfg, mt5: Optional[FakeMT5] = None, env: Optional[dict[str, str]] = None) -> tuple[MT5Broker, FakeMT5]:
    fake = mt5 or FakeMT5()
    return MT5Broker(cfg, mt5_module=fake, env=ENV if env is None else env), fake


# ------------------------------------------------------------------------ DEMO guard
def test_demo_account_connects(base_cfg) -> None:
    broker, fake = make_broker(base_cfg)
    broker.connect()
    assert broker.is_connected()
    assert broker.account_info().is_demo
    assert fake.initialize_kwargs["login"] == int(FAKE_LOGIN)
    assert fake.initialize_kwargs["server"] == "Fake-Demo"


@pytest.mark.parametrize("mode", [1, 2])
def test_non_demo_account_is_refused_at_connect_and_never_sends_an_order(base_cfg, mode) -> None:
    broker, fake = make_broker(base_cfg, FakeMT5(trade_mode=mode))
    with pytest.raises(NotDemoAccountError):
        broker.connect()
    assert not broker.is_connected()
    assert "shutdown" in fake.calls  # terminal connection is dropped again
    with pytest.raises(BrokerConnectionError):  # nothing can be done on a refused connection
        broker.open_position("GBPJPY", "long", 0.01, 189.0, 191.0, 1, "x")
    assert "order_send" not in fake.calls


@pytest.mark.parametrize("mode", [1, 2])
def test_account_switching_to_non_demo_blocks_every_order(base_cfg, mode) -> None:
    """Even after a successful DEMO connect, each order re-checks the account type first."""
    broker, fake = make_broker(base_cfg)
    broker.connect()
    fake.trade_mode = mode  # e.g. the terminal is re-logged into a real account
    with pytest.raises(NotDemoAccountError):
        broker.open_position("GBPJPY", "long", 0.01, 189.0, 191.0, 770031, "x")
    with pytest.raises(NotDemoAccountError):
        broker.modify_sl(555, 190.0, 191.0)
    assert fake.order_requests == []
    assert "order_send" not in fake.calls


def test_module_with_unexpected_demo_constant_is_refused(base_cfg) -> None:
    fake = FakeMT5()
    fake.ACCOUNT_TRADE_MODE_DEMO = 7  # the module does not agree that 0 is "demo": do not trust it
    broker, _ = make_broker(base_cfg, fake)
    with pytest.raises(NotDemoAccountError):
        broker.connect()
    assert "order_send" not in fake.calls


def test_demo_order_request_contents(base_cfg) -> None:
    broker, fake = make_broker(base_cfg)
    broker.connect()
    result = broker.open_position("GBPJPY", "long", 0.01, 189.5, 190.9, 770031, "bot")
    assert result.ok and result.ticket == 555
    req = fake.order_requests[0]
    assert req["action"] == FakeMT5.TRADE_ACTION_DEAL and req["type"] == FakeMT5.ORDER_TYPE_BUY
    assert req["price"] == 190.015  # long pays the ask
    assert (req["sl"], req["tp"], req["magic"], req["volume"]) == (189.5, 190.9, 770031, 0.01)
    assert req["type_filling"] == FakeMT5.ORDER_FILLING_IOC
    short = broker.open_position("GBPJPY", "short", 0.01, 190.5, 189.0, 770031, "bot")
    assert short.ok
    assert fake.order_requests[1]["price"] == 190.0 and fake.order_requests[1]["type"] == FakeMT5.ORDER_TYPE_SELL
    assert broker.modify_sl(555, 190.015, 190.9).ok
    assert fake.order_requests[2]["action"] == FakeMT5.TRADE_ACTION_SLTP


def test_credentials_are_never_logged(base_cfg, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    broker, fake = make_broker(base_cfg)
    broker.connect()
    broker.open_position("GBPJPY", "long", 0.01, 189.5, 190.9, 770031, "bot")
    broker.disconnect()
    text = caplog.text
    assert FAKE_PASSWORD not in text
    assert FAKE_LOGIN not in text


def test_failed_initialize_is_a_connection_error(base_cfg) -> None:
    fake = FakeMT5()
    fake.initialize_ok = False
    broker, _ = make_broker(base_cfg, fake)
    with pytest.raises(BrokerConnectionError):
        broker.connect()


def test_login_must_be_numeric(base_cfg) -> None:
    broker, _ = make_broker(base_cfg, env={"MT5_LOGIN": "abc"})
    with pytest.raises(BrokerConnectionError):
        broker.connect()


# ------------------------------------------------------------------ data conversion
def test_server_time_is_converted_with_the_configured_zone(base_cfg) -> None:
    broker, fake = make_broker(base_cfg)  # server_timezone Europe/Athens
    broker.connect()
    assert broker.tick("GBPJPY").time == pd.Timestamp("2026-01-14 10:00:00", tz="UTC")  # winter: UTC+2
    fake.tick_time = epoch("2026-07-14 12:00:00")
    assert broker.tick("GBPJPY").time == pd.Timestamp("2026-07-14 09:00:00", tz="UTC")  # summer: UTC+3
    reported, converted, _ = broker.server_time_report("GBPJPY")
    assert reported == pd.Timestamp("2026-07-14 12:00:00") and reported.tzinfo is None
    assert converted == pd.Timestamp("2026-07-14 09:00:00", tz="UTC")


def test_candles_skip_the_forming_candle_and_use_utc(base_cfg) -> None:
    broker, fake = make_broker(base_cfg)
    broker.connect()
    frame = broker.get_m1_candles("GBPJPY", 2)
    assert fake.rates_args == ("GBPJPY", FakeMT5.TIMEFRAME_M1, 1, 2)  # start position 1 = skip the forming candle
    assert str(frame.index.tz) == "UTC"
    assert list(frame.index) == [pd.Timestamp("2026-01-14 09:58", tz="UTC"), pd.Timestamp("2026-01-14 09:59", tz="UTC")]
    assert list(frame.columns) == ["open", "high", "low", "close", "tick_volume", "spread"]


def test_pip_value_comes_from_the_symbol_info(base_cfg) -> None:
    broker, _ = make_broker(base_cfg)
    broker.connect()
    spec = broker.symbol_spec("GBPJPY")
    # tick_value / tick_size * pip_size = 0.0065 / 0.001 * 0.01 = 0.065 USD per pip per 1.0 lot-unit as reported
    assert spec.pip_value_per_lot == pytest.approx(0.065)
    assert (spec.volume_min, spec.volume_step, spec.volume_max) == (0.01, 0.01, 100.0)


def test_positions_are_filtered_by_magic_number(base_cfg) -> None:
    broker, fake = make_broker(base_cfg)
    broker.connect()

    def row(ticket: int, magic: int) -> Any:
        return SimpleNamespace(ticket=ticket, type=0, volume=0.01, price_open=190.0, sl=189.5, tp=191.0, time=epoch("2026-01-14 11:00:00"), magic=magic, comment="")

    fake.position_rows = [row(1, 770031), row(2, 999)]
    found = broker.positions("GBPJPY", 770031)
    assert [p.ticket for p in found] == [1]
    assert found[0].direction == "long" and found[0].time_open == pd.Timestamp("2026-01-14 09:00", tz="UTC")


def test_closed_trades_are_built_from_deal_pairs(base_cfg) -> None:
    broker, fake = make_broker(base_cfg)
    broker.connect()

    def deal(entry: int, typ: int, price: float, profit: float, reason: int, hhmm: str, position: int = 10) -> Any:
        return SimpleNamespace(magic=770031, entry=entry, position_id=position, type=typ, volume=0.01, price=price, profit=profit,
                               commission=-0.04, swap=0.0, reason=reason, time=epoch(f"2026-01-14 {hhmm}:00"))

    fake.deals = [deal(0, 0, 190.0, 0.0, 3, "11:00"), deal(1, 1, 190.5, 3.25, 5, "11:30"), deal(0, 0, 190.0, 0.0, 3, "11:40", position=11)]
    trades = broker.closed_trades(770031, pd.Timestamp("2026-01-14 08:00", tz="UTC"))
    assert len(trades) == 1  # position 11 is still open (no OUT deal)
    t = trades[0]
    assert (t.ticket, t.direction, t.reason) == (10, "long", "tp")
    assert t.pnl_usd == pytest.approx(3.25 - 0.08)
    assert t.time_close == pd.Timestamp("2026-01-14 09:30", tz="UTC")


# ------------------------------------------------------------------- portability
def test_the_real_module_is_unavailable_off_windows(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(BrokerError, match="Windows"):
        load_mt5_module()


def test_importing_the_broker_does_not_import_metatrader5() -> None:
    code = "import sys, gbpjpy_bot.broker.mt5_broker, gbpjpy_bot.live.engine; assert 'MetaTrader5' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
