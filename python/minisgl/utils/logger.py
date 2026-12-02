"""统一日志配置：子进程用前缀区分来源。"""

from __future__ import annotations

import logging
import os

_FORMAT = "%(asctime)s %(levelname)s %(name)s%(prefix)s: %(message)s"


def init_logger(name: str, prefix: str | None = None) -> logging.Logger:
    """创建带统一格式的 logger；重复调用不会叠加 handler。"""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level = os.getenv("MINISGL_LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level, logging.INFO))
    logger.propagate = False

    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(_FORMAT, defaults={"prefix": f" [{prefix}]" if prefix else ""})
    )
    logger.addHandler(handler)
    return logger


def set_log_level(level: str) -> None:
    value = getattr(logging, level.upper(), logging.INFO)
    logging.getLogger().setLevel(value)
    for name in list(logging.Logger.manager.loggerDict):
        logging.getLogger(name).setLevel(value)
