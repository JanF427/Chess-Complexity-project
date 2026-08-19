"""Consistent console and timestamped file logging for project workflows."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path


def configure_logging(
    name: str,
    log_dir: Path,
    *,
    level: str = "INFO",
) -> tuple[logging.Logger, Path]:
    """Create an isolated logger and return it with its generated log path."""

    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"{name}_{timestamp}.log"

    logger = logging.getLogger(f"chess_complexity.{name}")
    logger.setLevel(getattr(logging, level.upper()))
    logger.propagate = False
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, log_path
