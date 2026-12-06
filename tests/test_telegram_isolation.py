"""Telegram must never send real HTTP during the automated test suite."""

from __future__ import annotations

import urllib.request

import pytest

from gbpjpy_bot.live import telegram as tg


def test_testing_flag_blocks_live_send_without_allow_live() -> None:
    assert tg.is_testing()
    cfg = tg.load_telegram_config(env={tg.ENV_TOKEN: "tok", tg.ENV_CHAT: "1"})
    ok, detail = tg.send_telegram_message(cfg, "should not send")
    assert not ok
    assert "testing" in detail.lower() or "blocked" in detail.lower()


def test_real_telegram_http_is_forbidden(_isolate_telegram) -> None:
    """Any attempt to open api.telegram.org must raise (fixture guard)."""
    with pytest.raises(AssertionError, match="api.telegram.org"):
        urllib.request.urlopen("https://api.telegram.org/botXXX/getMe", timeout=1)


def test_demo_runner_uses_fake_notifier(base_cfg, tmp_path, _isolate_telegram) -> None:
    from gbpjpy_bot.config import Config
    from gbpjpy_bot.live.demo_run import DemoRunner
    from tests.test_mt5_broker import make_broker

    cfg = Config.model_validate(base_cfg.model_dump(mode="python"))
    cfg._root = tmp_path
    (tmp_path / "logs").mkdir(exist_ok=True)
    broker, _ = make_broker(cfg)
    broker.connect()
    runner = DemoRunner(cfg, broker, dry_run=True, preset_name="trend_m15_ema50")
    runner._notify("<b>probe</b>")
    assert any("probe" in m for m in runner._tg.messages)
    # Credentials must stay cleared even after DemoRunner init.
    assert not tg.load_telegram_config().enabled
