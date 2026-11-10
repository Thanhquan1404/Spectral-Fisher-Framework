"""
Stream Logging and Observability Module.

Configures colored console streaming via Rich and clean plain-text
disk logging to logs/experiment_{timestamp}.log.
"""

from __future__ import annotations
import os
import sys
import logging
from datetime import datetime
from pathlib import Path
from rich.console import Console
from rich.logging import RichHandler

console = Console()


def setup_logger(
    name: str = "SFF_OD",
    log_dir: str = "logs",
    console_level: str = "INFO",
    file_level: str = "DEBUG"
) -> logging.Logger:
    """
    Initializes and configures the dual console + file stream logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Avoid duplicate handlers if re-initialized
    if logger.handlers:
        return logger

    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"experiment_{timestamp}.log"

    # 1. Console Rich Handler
    c_level = getattr(logging, console_level.upper(), logging.INFO)
    rich_handler = RichHandler(
        console=console,
        show_time=True,
        show_path=False,
        rich_tracebacks=True,
        markup=True
    )
    rich_handler.setLevel(c_level)
    logger.addHandler(rich_handler)

    # 2. File Handler (clean plain text, no ANSI codes)
    f_level = getattr(logging, file_level.upper(), logging.DEBUG)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(f_level)
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
