"""PaperBroker: tick path, fills, SL/TP exits, broker-like rejections, outage simulation."""

from __future__ import annotations

import pandas as pd
import pytest

from gbpjpy_bot.broker.base import BrokerConnectionError
from gbpjpy_bot.broker.csv_broker import PaperBroker

from conftest import make_candles

# spread column is in points (0.001): 15 points = 1.5 pips = 0.015
CANDLES = make_candles(
    "2024-01-16 09:00",
    [
        (190.00, 190.10, 189.95, 190.08, 10, 15),  # bullish
        (190.08, 190.12, 189.60, 189.70, 10, 15),  # bearish, drops through 189.80
        (189.70, 190.50, 189.65, 190.40, 10, 15),  # bullish, rallies
    ],
)


def broker_at(cfg, start: str = "2024-01-16 09:00") -> PaperBroker:
    broker = PaperBroker(cfg, CANDLES, start=pd.Timestamp(start, tz="UTC"))
    broker.connect()
    return broker


def test_ticks_follow_the_ohlc_path(base_cfg) -> None:
    broker = broker_at(base_cfg)
    seen = []
    for moment in broker.steps():
        seen.append((moment, broker.tick("GBPJPY").bid))
        if len(seen) == 8:
            break
    assert [p for _, p in seen[:4]] == [190.00, 189.95, 190.10, 190.08]  # bullish: O, L, H, C
    assert [p for _, p in seen[4:8]] == [190.08, 190.12, 189.60, 189.70]  # bearish: O, H, L, C
    assert seen[1][0] - seen[0][0] == pd.Timedelta(seconds=15)
    assert broker.tick("GBPJPY").ask == pytest.approx(189.70 + 0.015)


def test_candles_only_include_closed_ones(base_cfg) -> None:
    broker = broker_at(base_cfg, "2024-01-16 09:01")
    gen = broker.steps()
    next(gen)  # first tick of the 09:01 candle: 09:00 closed, 09:01 forming
    assert list(broker.get_m1_candles("GBPJPY", 10).index) == [pd.Timestamp("2024-01-16 09:00", tz="UTC")]


def test_long_fills_at_ask_and_stops_out_on_the_bid(base_cfg) -> None:
    broker = broker_at(base_cfg)
    gen = broker.steps()
    next(gen)
    result = broker.open_position("GBPJPY", "long", 0.01, 189.80, 191.00, 1, "t")
    assert result.ok and result.price == pytest.approx(190.015)
    assert [p.ticket for p in broker.positions("GBPJPY", 1)] == [result.ticket]
    assert broker.positions("GBPJPY", 2) == []
    for _ in gen:
        if not broker.positions("GBPJPY", 1):
            break
    closed = broker.closed_trades(1, pd.Timestamp("2024-01-16 09:00", tz="UTC"))
    assert len(closed) == 1 and closed[0].reason == "sl" and closed[0].price_close == 189.60  # gap: exits at the tick price
    assert broker.balance < 1000.0


def test_short_takes_profit_on_the_ask(base_cfg) -> None:
    broker = broker_at(base_cfg, "2024-01-16 09:01")
    gen = broker.steps()
    next(gen)
    assert broker.open_position("GBPJPY", "short", 0.01, 190.30, 189.80, 1, "t").ok
    for _ in gen:
        if not broker.positions("GBPJPY", 1):
            break
    closed = broker.closed_trades(1, pd.Timestamp("2024-01-16 09:00", tz="UTC"))
    assert closed[0].reason == "tp" and closed[0].price_close == 189.80 and closed[0].pnl_usd > 0


def test_invalid_stops_and_volume_are_rejected_like_a_broker(base_cfg) -> None:
    broker = broker_at(base_cfg)
    next(broker.steps())
    assert not broker.open_position("GBPJPY", "long", 0.01, 190.5, 191.0, 1, "t").ok  # SL above the market
    assert not broker.open_position("GBPJPY", "short", 0.01, 189.0, 188.0, 1, "t").ok
    assert not broker.open_position("GBPJPY", "long", 0.005, 189.0, 191.0, 1, "t").ok  # below volume_min
    assert not broker.open_position("GBPJPY", "long", 0.015, 189.0, 191.0, 1, "t").ok  # off the volume step
    assert broker.positions("GBPJPY", 1) == []


def test_modify_sl_rejects_a_stop_beyond_the_market(base_cfg) -> None:
    broker = broker_at(base_cfg)
    next(broker.steps())
    ticket = broker.open_position("GBPJPY", "long", 0.01, 189.0, 191.0, 1, "t").ticket
    assert not broker.modify_sl(ticket, 191.0, 192.0).ok  # above the bid
    assert broker.modify_sl(ticket, 189.5, 191.0).ok
    assert broker.positions("GBPJPY", 1)[0].sl == 189.5
    assert not broker.modify_sl(999, 189.5, 191.0).ok


def test_outage_raises_connection_errors_until_reconnected(base_cfg) -> None:
    broker = broker_at(base_cfg)
    next(broker.steps())
    broker.available = False
    with pytest.raises(BrokerConnectionError):
        broker.tick("GBPJPY")
    with pytest.raises(BrokerConnectionError):
        broker.connect()
    assert not broker.is_connected()
    broker.available = True
    broker.connect()
    assert broker.tick("GBPJPY").bid == 190.00
    assert broker.account_info().is_demo
