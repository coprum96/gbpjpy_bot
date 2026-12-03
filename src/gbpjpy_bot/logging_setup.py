"""Logging configuration (console + rotating file).

Credentials are never passed to the logging system; only the strategy, the
broker layer and the risk manager emit log lines, and none of them handle
secrets.
"""

from __future__ import annotations

import logging
import logging.handlers
from typing import Optional

from gbpjpy_bot.config import Config

PACKAGE_LOGGER = "gbpjpy_bot"
_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_HANDLER_TAG = "_gbpjpy_bot_handler"


def configure_logging(
    cfg: Config,
    *,
    console_level: Optional[str] = None,
    to_file: bool = True,
) -> logging.Logger:
    """Attach console and (optionally) rotating-file handlers to the package logger.

    Safe to call repeatedly: handlers installed earlier are replaced.

    Args:
        cfg: configuration (``logging`` section).
        console_level: console threshold; default ``cfg.logging.level``.
        to_file: also log to ``logging.directory/logging.file``.
    """
    logger = logging.getLogger(PACKAGE_LOGGER)
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_TAG, False):
            logger.removeHandler(handler)
            handler.close()

    logger.setLevel(getattr(logging, cfg.logging.level))
    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setLevel(getattr(logging, (console_level or cfg.logging.level).upper()))
    console.setFormatter(formatter)
    setattr(console, _HANDLER_TAG, True)
    logger.addHandler(console)

    if to_file:
        directory = cfg.resolve_path(cfg.logging.directory)
        directory.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            directory / cfg.logging.file,
            maxBytes=cfg.logging.rotate_max_mb * 1024 * 1024,
            backupCount=cfg.logging.backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(getattr(logging, cfg.logging.level))
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_TAG, True)
        logger.addHandler(file_handler)
    return logger
