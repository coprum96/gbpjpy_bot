"""Non-blocking Telegram notifications for ``demo-run``.

Credentials come **only** from the environment: ``TELEGRAM_BOT_TOKEN`` and
``TELEGRAM_CHAT_ID``. They are never read from config, never written to logs
unmasked, and a missing pair is a warning + no-op (trading continues).

When ``GBPJPY_BOT_TESTING=1``, dotenv is skipped and live HTTP to
``api.telegram.org`` is blocked unless ``allow_live=True`` (CLI notify-* only).
"""

from __future__ import annotations

import html
import logging
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence
from zoneinfo import ZoneInfo

logger = logging.getLogger("gbpjpy_bot.telegram")

ENV_TOKEN = "TELEGRAM_BOT_TOKEN"
ENV_CHAT = "TELEGRAM_CHAT_ID"
TESTING_ENV = "GBPJPY_BOT_TESTING"
_ISRAEL = ZoneInfo("Asia/Jerusalem")


def is_testing() -> bool:
    return str(os.environ.get(TESTING_ENV, "")).strip().lower() in ("1", "true", "yes")


def mask_token(token: str) -> str:
    """Return a safe token preview for diagnostics (never the full secret)."""
    if not token:
        return "(empty)"
    if len(token) <= 8:
        return "***"
    return f"{token[:4]}…{token[-4:]}"


def maybe_load_dotenv(root: Path) -> None:
    """Load project ``.env`` unless we are under the test harness."""
    if is_testing():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(root) / ".env", override=False)
    except Exception:  # noqa: BLE001
        logger.warning("could not load .env for Telegram", exc_info=True)


@dataclass(frozen=True)
class TelegramConfig:
    token: str
    chat_id: str
    timeout_seconds: float = 5.0

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)


def load_telegram_config(timeout_seconds: float = 5.0, env: Optional[dict[str, str]] = None) -> TelegramConfig:
    source = env if env is not None else os.environ
    return TelegramConfig(
        token=str(source.get(ENV_TOKEN, "") or "").strip(),
        chat_id=str(source.get(ENV_CHAT, "") or "").strip(),
        timeout_seconds=timeout_seconds,
    )


def send_telegram_message(
    cfg: TelegramConfig,
    text: str,
    *,
    allow_live: bool = False,
    parse_mode: str = "HTML",
) -> tuple[bool, str]:
    """Synchronous send. Returns ``(ok, detail)``. Never raises; never logs the raw token.

    Live HTTP is refused while ``GBPJPY_BOT_TESTING`` is set unless ``allow_live=True``
    (only ``notify-test`` / ``notify-preview`` CLI).
    """
    if not cfg.enabled:
        return False, "telegram disabled (missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID)"
    if is_testing() and not allow_live:
        logger.warning("Telegram send blocked (GBPJPY_BOT_TESTING=1, allow_live=False)")
        return False, "blocked in testing"
    url = f"https://api.telegram.org/bot{cfg.token}/sendMessage"
    payload: dict[str, str] = {"chat_id": cfg.chat_id, "text": text[:3500]}
    if parse_mode:
        payload["parse_mode"] = parse_mode
        payload["disable_web_page_preview"] = "true"
    body = urllib.parse.urlencode(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=cfg.timeout_seconds) as response:
            if 200 <= int(response.status) < 300:
                return True, "ok"
            return False, f"HTTP {response.status}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - must never break trading
        return False, f"{type(exc).__name__}"


class TelegramNotifier:
    """Background queue: short timeout, retry once, never blocks the trading loop."""

    def __init__(self, cfg: TelegramConfig, *, max_retries: int = 1) -> None:
        self.cfg = cfg
        self.max_retries = max_retries
        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=200)
        self._thread: Optional[threading.Thread] = None
        if not cfg.enabled:
            logger.warning(
                "Telegram notifications disabled: set %s and %s in the environment to enable",
                ENV_TOKEN,
                ENV_CHAT,
            )
            return
        self._thread = threading.Thread(target=self._worker, name="telegram-notifier", daemon=True)
        self._thread.start()
        logger.info("Telegram notifier started (token %s)", mask_token(cfg.token))

    def notify(self, text: str) -> None:
        if not self.cfg.enabled:
            return
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            logger.warning("Telegram queue full — dropping notification")

    def close(self) -> None:
        if not self.cfg.enabled:
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=self.cfg.timeout_seconds + 1.0)

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            ok, detail = send_telegram_message(self.cfg, item, allow_live=False)
            if ok:
                continue
            for _ in range(self.max_retries):
                time.sleep(0.5)
                ok, detail = send_telegram_message(self.cfg, item, allow_live=False)
                if ok:
                    break
            if not ok:
                logger.warning("Telegram unreachable (%s) — notification dropped", detail)


@dataclass
class RecordingNotifier:
    """Test double: records messages, never opens HTTP."""

    messages: list[str] = field(default_factory=list)
    cfg: TelegramConfig = field(default_factory=lambda: TelegramConfig("", ""))

    def notify(self, text: str) -> None:
        self.messages.append(text)

    def close(self) -> None:
        return


# --------------------------------------------------------------------------- messages (RU / HTML)
def _esc(value: Any) -> str:
    return html.escape(str(value), quote=False)


def israel_hhmm(moment: Optional[datetime] = None) -> str:
    when = moment.astimezone(_ISRAEL) if moment is not None else datetime.now(tz=_ISRAEL)
    return when.strftime("%H:%M")


def israel_date(moment: Optional[datetime] = None) -> str:
    when = moment.astimezone(_ISRAEL) if moment is not None else datetime.now(tz=_ISRAEL)
    return when.strftime("%Y-%m-%d")


def msg_bot_start(*, preset: str, magic: int, mode: str, risk_pct: float, when: Optional[datetime] = None) -> str:
    t = israel_hhmm(when)
    return (
        f"▶️ <b>СТАРТ</b>\n"
        f"preset {_esc(preset)} · magic {_esc(magic)}\n"
        f"режим {_esc(mode)} · риск {_esc(f'{risk_pct:g}')}%\n"
        f"{_esc(t)}"
    )


def msg_bot_stop(*, preset: str, magic: int, mode: str, risk_pct: float, when: Optional[datetime] = None) -> str:
    t = israel_hhmm(when)
    return (
        f"⏹ <b>СТОП</b>\n"
        f"preset {_esc(preset)} · magic {_esc(magic)}\n"
        f"режим {_esc(mode)} · риск {_esc(f'{risk_pct:g}')}%\n"
        f"{_esc(t)}"
    )


def msg_entry(
    *,
    direction: str,
    symbol: str,
    price: float,
    sl: float,
    tp: float,
    lot: float,
    risk_usd: float,
    risk_r: float,
    rr: float,
    when: Optional[datetime] = None,
) -> str:
    t = israel_hhmm(when)
    side = direction.upper()
    return (
        f"📈 <b>ВХОД {_esc(side)} {_esc(symbol)}</b>\n"
        f"цена {_esc(f'{price:.2f}')} · SL {_esc(f'{sl:.2f}')} · TP {_esc(f'{tp:.2f}')}\n"
        f"лот {_esc(f'{lot:.2f}')} · риск ${_esc(f'{risk_usd:.0f}')} ({_esc(f'{risk_r:.1f}')}R) · RR {_esc(f'{rr:.1f}')}\n"
        f"{_esc(t)}"
    )


def msg_close(
    *,
    win: bool,
    r_mult: float,
    pnl_usd: float,
    entry: float,
    exit_price: float,
    duration: str,
    day_r: float,
    trades_today: int,
    max_trades: int,
    when: Optional[datetime] = None,
) -> str:
    t = israel_hhmm(when)
    emoji = "🟢" if win else "🔴"
    sign_r = f"{r_mult:+.1f}"
    sign_usd = f"{pnl_usd:+.0f}"
    return (
        f"{emoji} <b>ЗАКРЫТО {_esc(sign_r)}R ({_esc(sign_usd)}$)</b>\n"
        f"вход {_esc(f'{entry:.2f}')} → выход {_esc(f'{exit_price:.2f}')} · {_esc(duration)}\n"
        f"день {_esc(f'{day_r:+.1f}')}R · сделки {_esc(trades_today)}/{_esc(max_trades)}\n"
        f"{_esc(t)}"
    )


def msg_kill_switch(*, reason: str, when: Optional[datetime] = None) -> str:
    t = israel_hhmm(when)
    return (
        f"⚠️ <b>СТОП НА ДЕНЬ</b>\n"
        f"{_esc(reason)}\n"
        f"новых входов нет до завтра\n"
        f"{_esc(t)}"
    )


def msg_mt5_disconnect(*, minutes: float, when: Optional[datetime] = None) -> str:
    t = israel_hhmm(when)
    return (
        f"🔌 <b>MT5 ОТКЛЮЧЁН</b>\n"
        f"больше {_esc(f'{minutes:g}')} мин · новых входов нет\n"
        f"{_esc(t)}"
    )


def msg_mt5_reconnect(*, when: Optional[datetime] = None) -> str:
    t = israel_hhmm(when)
    return f"🔌 <b>MT5 СНОВА НА СВЯЗИ</b>\nаккаунт DEMO\n{_esc(t)}"


def msg_error(*, reason: str, when: Optional[datetime] = None) -> str:
    t = israel_hhmm(when)
    short = reason.strip().replace("\n", " ")[:160]
    return f"❌ <b>ОШИБКА</b>\n{_esc(short)}\n{_esc(t)}"


def msg_order_not_placed(*, reason: str, when: Optional[datetime] = None) -> str:
    t = israel_hhmm(when)
    return f"⚠️ <b>ОРДЕР НЕ РАЗМЕЩЁН</b>\n{_esc(reason)}\n{_esc(t)}"


def msg_eod(
    *,
    day: str,
    trades: int,
    day_r: float,
    win_rate_pct: float,
    balance: float,
    life_trades: int,
    life_avg_r: float,
    life_win_pct: float,
    holdout_avg_r: float = 0.039,
    holdout_win_pct: float = 45.0,
    when: Optional[datetime] = None,
) -> str:
    t = israel_hhmm(when)
    return (
        f"🌙 <b>ИТОГ ДНЯ {_esc(day)}</b>\n"
        f"сделки {_esc(trades)} · R {_esc(f'{day_r:+.2f}')} · вин {_esc(f'{win_rate_pct:.0f}')}%\n"
        f"баланс {_esc(f'{balance:.0f}')}\n"
        f"с старта: n={_esc(life_trades)} avg {_esc(f'{life_avg_r:+.3f}')}R win {_esc(f'{life_win_pct:.0f}')}%\n"
        f"hold-out: avg {_esc(f'{holdout_avg_r:+.3f}')}R win {_esc(f'{holdout_win_pct:.0f}')}%\n"
        f"{_esc(t)}"
    )


def preview_messages(*, now: Optional[datetime] = None) -> list[tuple[str, str]]:
    """One PREVIEW sample per live notification type (HTML, Russian)."""
    when = now or datetime(2024, 2, 6, 10, 30, tzinfo=_ISRAEL)
    samples = [
        ("start", msg_bot_start(preset="trend_m15_ema50", magic=20260606, mode="DEMO", risk_pct=0.5, when=when)),
        ("stop", msg_bot_stop(preset="trend_m15_ema50", magic=20260606, mode="DEMO", risk_pct=0.5, when=when)),
        (
            "entry",
            msg_entry(
                direction="long",
                symbol="GBPJPY",
                price=190.12,
                sl=189.50,
                tp=190.80,
                lot=0.15,
                risk_usd=250,
                risk_r=1.0,
                rr=1.5,
                when=when,
            ),
        ),
        (
            "close_win",
            msg_close(
                win=True,
                r_mult=1.5,
                pnl_usd=375,
                entry=190.12,
                exit_price=190.80,
                duration="42м",
                day_r=1.5,
                trades_today=2,
                max_trades=6,
                when=when,
            ),
        ),
        (
            "close_loss",
            msg_close(
                win=False,
                r_mult=-1.0,
                pnl_usd=-250,
                entry=190.12,
                exit_price=189.50,
                duration="18м",
                day_r=0.5,
                trades_today=3,
                max_trades=6,
                when=when,
            ),
        ),
        ("kill_switch", msg_kill_switch(reason="достигнут лимит −5R за день", when=when)),
        ("mt5_disconnect", msg_mt5_disconnect(minutes=2, when=when)),
        ("mt5_reconnect", msg_mt5_reconnect(when=when)),
        ("error", msg_error(reason="broker reject: requote", when=when)),
        ("order_not_placed", msg_order_not_placed(reason="отклонён после 3 попыток", when=when)),
        (
            "eod",
            msg_eod(
                day="2024-02-06",
                trades=4,
                day_r=0.75,
                win_rate_pct=50,
                balance=50120,
                life_trades=12,
                life_avg_r=0.020,
                life_win_pct=42,
                when=when,
            ),
        ),
    ]
    out: list[tuple[str, str]] = []
    for kind, body in samples:
        # PREVIEW as plain lead-in (outside bold title already in body).
        out.append((kind, f"PREVIEW\n{body}"))
    return out


def notify_test(timeout_seconds: float = 5.0, env: Optional[dict[str, str]] = None) -> tuple[bool, str]:
    """Send one synchronous test message. Used by ``notify-test`` CLI (allow_live)."""
    cfg = load_telegram_config(timeout_seconds=timeout_seconds, env=env)
    if not cfg.enabled:
        missing = [name for name, value in ((ENV_TOKEN, cfg.token), (ENV_CHAT, cfg.chat_id)) if not value]
        return False, f"missing {', '.join(missing)} in the environment (.env / shell)"
    ok, detail = send_telegram_message(
        cfg,
        "gbpjpy_bot <b>notify-test</b>: Telegram is working.",
        allow_live=True,
    )
    if ok:
        return True, "HTTP 200"
    return False, detail


def notify_preview(
    timeout_seconds: float = 5.0,
    env: Optional[dict[str, str]] = None,
    *,
    now: Optional[datetime] = None,
    pause_seconds: float = 0.35,
) -> tuple[bool, str, int]:
    """Send one PREVIEW sample of every live type. CLI only (``allow_live=True``)."""
    cfg = load_telegram_config(timeout_seconds=timeout_seconds, env=env)
    if not cfg.enabled:
        missing = [name for name, value in ((ENV_TOKEN, cfg.token), (ENV_CHAT, cfg.chat_id)) if not value]
        return False, f"missing {', '.join(missing)} in the environment (.env / shell)", 0
    sent = 0
    last_detail = "ok"
    for _kind, text in preview_messages(now=now):
        ok, detail = send_telegram_message(cfg, text, allow_live=True)
        last_detail = detail
        if not ok:
            return False, last_detail, sent
        sent += 1
        if pause_seconds > 0:
            time.sleep(pause_seconds)
    return True, "HTTP 200", sent


__all__ = [
    "ENV_CHAT",
    "ENV_TOKEN",
    "TESTING_ENV",
    "RecordingNotifier",
    "TelegramConfig",
    "TelegramNotifier",
    "is_testing",
    "israel_date",
    "israel_hhmm",
    "load_telegram_config",
    "mask_token",
    "maybe_load_dotenv",
    "msg_bot_start",
    "msg_bot_stop",
    "msg_close",
    "msg_eod",
    "msg_entry",
    "msg_error",
    "msg_kill_switch",
    "msg_mt5_disconnect",
    "msg_mt5_reconnect",
    "msg_order_not_placed",
    "notify_preview",
    "notify_test",
    "preview_messages",
    "send_telegram_message",
]
