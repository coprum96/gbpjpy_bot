"""demo-run ops: Telegram, monitoring, execution quality, weekly report, news labels."""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from gbpjpy_bot.config import Config, NewsBlackoutCfg
from gbpjpy_bot.live.demo_report import filter_weekly_closes, format_demo_report, write_equity_curve_png
from gbpjpy_bot.live.demo_run import DemoTradeLog, slippage_pips
from gbpjpy_bot.live.telegram import (
    ENV_CHAT,
    ENV_TOKEN,
    TelegramNotifier,
    load_telegram_config,
    mask_token,
    notify_test,
    send_telegram_message,
)
from gbpjpy_bot.strategy.news import NewsCalendar, NewsEvent, nearby_news_label


def test_mask_token_never_leaks_full_secret() -> None:
    assert mask_token("1234567890:ABCDEF") == "1234…CDEF"
    assert mask_token("") == "(empty)"
    assert mask_token("short") == "***"
    assert "SECRETPART" not in mask_token("1234567890:SECRETPARTxxxxxxxxx")


def test_telegram_loads_from_env_only() -> None:
    cfg = load_telegram_config(env={})
    assert not cfg.enabled
    cfg2 = load_telegram_config(env={ENV_TOKEN: "tok", ENV_CHAT: "42"})
    assert cfg2.enabled and cfg2.token == "tok" and cfg2.chat_id == "42"


def test_telegram_missing_env_is_noop_and_notify_test_fails() -> None:
    ok, detail = notify_test(env={})
    assert not ok
    assert ENV_TOKEN in detail or ENV_CHAT in detail
    notifier = TelegramNotifier(load_telegram_config(env={}))
    notifier.notify("should not raise")  # no-op
    notifier.close()


def test_send_telegram_message_uses_timeout_and_masks_on_http(monkeypatch) -> None:
    seen: dict = {}

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout=None):
        seen["timeout"] = timeout
        seen["url"] = request.full_url
        return _Resp()

    monkeypatch.setattr("gbpjpy_bot.live.telegram.urllib.request.urlopen", fake_urlopen)
    cfg = load_telegram_config(timeout_seconds=3.5, env={ENV_TOKEN: "secret-token-value", ENV_CHAT: "99"})
    # CLI path: allow_live=True (still mocked — no real network).
    ok, detail = send_telegram_message(cfg, "hello", allow_live=True)
    assert ok and detail == "ok"
    assert seen["timeout"] == 3.5
    assert "secret-token-value" in seen["url"]
    assert "…" in mask_token(cfg.token)


def test_telegram_notifier_records_under_test_harness() -> None:
    import gbpjpy_bot.live.telegram as tg

    # Use the patched class from the module (autouse fake), not the name imported at collect time.
    notifier = tg.TelegramNotifier(tg.load_telegram_config(env={ENV_TOKEN: "t", ENV_CHAT: "1"}))
    notifier.notify("ping")
    notifier.close()
    assert "ping" in notifier.messages


def test_slippage_and_execution_csv_fields(tmp_path) -> None:
    assert slippage_pips("long", 190.00, 190.03, 0.01) == pytest.approx(3.0)
    assert slippage_pips("short", 190.00, 189.97, 0.01) == pytest.approx(3.0)
    log = DemoTradeLog(tmp_path / "demo_trades.csv", tmp_path / "daily", "Asia/Jerusalem")
    moment = pd.Timestamp("2024-02-06 10:00", tz="UTC")
    log.write(
        moment,
        "fill",
        direction="long",
        planned_entry=190.00,
        fill_price=190.02,
        slip_pips=2.0,
        spread_at_entry=1.5,
        news_label="GBP:CPI@09:30UTC",
    )
    log.write(moment, "skipped_signal", reason="spread: 5.0 > max 4")
    log.write(moment, "skipped_signal", reason="kill-switch: 4 consecutive losses")
    log.write(moment, "skipped_signal", reason="outside_window: outside London session")
    log.write(moment, "skipped_signal", reason="lock: signal already acted on")
    with (tmp_path / "demo_trades.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fill = rows[0]
    assert fill["planned_entry"] == "190.00000"
    assert fill["fill_price"] == "190.02000"
    assert fill["slippage_pips"] == "2.00"
    assert fill["spread_at_entry"] == "1.50"
    assert fill["news_label"] == "GBP:CPI@09:30UTC"
    reasons = [r["reason"] for r in rows if r["event"] == "skipped_signal"]
    assert any(r.startswith("spread") for r in reasons)
    assert any(r.startswith("kill-switch") for r in reasons)
    assert any(r.startswith("outside_window") for r in reasons)
    assert any(r.startswith("lock") for r in reasons)


def test_weekly_report_equity_and_holdout(base_cfg, tmp_path) -> None:
    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir()
    csv_path = tmp_path / "logs" / "demo_trades.csv"
    now = pd.Timestamp("2024-02-10 12:00", tz="UTC")
    lines = [
        "timestamp_israel,event,reason,direction,price,spread_pips,sl,tp,lot,ticket,r_multiple,balance,dry_run,"
        "planned_entry,fill_price,slippage_pips,spread_at_entry,news_label",
        "2024-02-09 10:00:00+0200,close,tp/win,long,190.5,,,,0.10,1,0.5000,50000,0,,,,,",
        "2024-02-09 11:00:00+0200,close,sl/loss,short,190.2,,,,0.10,2,-1.0000,49800,0,,,,,",
        "2024-01-01 10:00:00+0200,close,tp/win,long,190.5,,,,0.10,3,2.0000,50000,0,,,,,",
    ]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    closes = filter_weekly_closes(
        pd.read_csv(csv_path).assign(r_multiple=lambda d: pd.to_numeric(d["r_multiple"], errors="coerce")),
        now=now,
    )
    # Prefer report helper path:
    text = format_demo_report(cfg, csv_path, weekly=True, equity_path=tmp_path / "logs" / "eq.png", now=now)
    assert "WEEKLY" in text
    assert "hold-out reference" in text
    assert "+0.039" in text
    assert "45.0" in text
    assert "max DD R" in text
    assert "2" in text  # two weekly trades (Jan excluded)
    png = write_equity_curve_png(
        pd.DataFrame({"r_multiple": [0.5, -1.0]}),
        tmp_path / "logs" / "eq2.png",
    )
    assert png is not None and png.is_file()


def test_nearby_news_label_only_no_filter() -> None:
    cfg = NewsBlackoutCfg(
        enabled=True,
        file="data/news.csv",
        file_timezone="Asia/Jerusalem",
        currencies=["GBP", "JPY"],
        impacts=["high"],
        minutes_before=15,
        minutes_after=15,
        missing_file_action="block",
    )
    event = NewsEvent(
        time=pd.Timestamp("2024-02-06 10:00", tz="UTC"),
        currency="GBP",
        impact="high",
        title="UK CPI",
    )
    cal = NewsCalendar(events=(event,))
    label = nearby_news_label(
        pd.Timestamp("2024-02-06 10:30", tz="UTC"),
        cal,
        cfg,
        minutes=60,
    )
    assert "GBP" in label and "UK CPI" in label
    far = nearby_news_label(
        pd.Timestamp("2024-02-06 14:00", tz="UTC"),
        cal,
        cfg,
        minutes=60,
    )
    assert far == ""


def test_heartbeat_mentions_mt5_state(base_cfg, tmp_path, caplog) -> None:
    from gbpjpy_bot.live.demo_run import DemoRunner
    from tests.test_mt5_broker import make_broker

    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _ = make_broker(cfg)
    broker.connect()
    runner = DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")
    runner._last_heartbeat = 0.0
    import logging

    with caplog.at_level(logging.INFO, logger="gbpjpy_bot.demo_run"):
        runner._heartbeat(pd.Timestamp("2024-02-06 10:00", tz="UTC"), 50_000.0, [])
    assert "mt5=connected" in caplog.text


def test_disconnect_alert_after_threshold(base_cfg, tmp_path, monkeypatch) -> None:
    from gbpjpy_bot.live.demo_run import DemoRunner
    from tests.test_mt5_broker import make_broker

    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _ = make_broker(cfg)
    broker.connect()
    runner = DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")
    notes: list[str] = []
    runner._notify = notes.append  # type: ignore[method-assign]
    runner._disconnect_since = 0.0
    monkeypatch.setattr("gbpjpy_bot.live.demo_run.time.monotonic", lambda: 130.0)
    runner._check_disconnect_alert(False)
    assert any("MT5 ОТКЛЮЧЁН" in n or "🔌" in n for n in notes)


def test_cli_notify_test_and_weekly_flags() -> None:
    from gbpjpy_bot.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["notify-test"])
    assert args.command == "notify-test"
    args2 = parser.parse_args(["demo-report", "--weekly"])
    assert args2.weekly is True
    args3 = parser.parse_args(["notify-preview"])
    assert args3.command == "notify-preview"


def test_preview_messages_cover_all_types_in_russian_with_preview_tag() -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from gbpjpy_bot.live.telegram import preview_messages

    fixed = datetime(2024, 2, 6, 10, 30, tzinfo=ZoneInfo("Asia/Jerusalem"))
    samples = preview_messages(now=fixed)
    kinds = [k for k, _ in samples]
    for required in (
        "start",
        "stop",
        "entry",
        "close_win",
        "close_loss",
        "kill_switch",
        "mt5_disconnect",
        "mt5_reconnect",
        "error",
        "order_not_placed",
        "eod",
    ):
        assert required in kinds
    assert "skipped" not in kinds and "partial_fill" not in kinds
    for _kind, text in samples:
        assert text.startswith("PREVIEW")
        assert "10:30" in text
        assert "<b>" in text
        assert "BOT_TOKEN" not in text
        assert "CHAT_ID" not in text
    win = dict(samples)["close_win"]
    loss = dict(samples)["close_loss"]
    risk = dict(samples)["kill_switch"]
    assert "🟢" in win and "ЗАКРЫТО" in win
    assert "🔴" in loss
    assert "⚠️" in risk and "СТОП НА ДЕНЬ" in risk


def test_notify_preview_reports_missing_env() -> None:
    from gbpjpy_bot.live.telegram import notify_preview

    ok, detail, sent = notify_preview(env={}, pause_seconds=0)
    assert not ok and sent == 0
    assert "TELEGRAM_BOT_TOKEN" in detail
