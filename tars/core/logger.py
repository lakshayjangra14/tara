"""
TARS Logger
~~~~~~~~~~~
Structured logging setup with console + file output.

Design:
- Colored console output for readability during development
- Rotating file log for persistence
- Per-module loggers: logger = logging.getLogger("tars.voice.stt")
- Structured format: timestamp, level, module, message

Usage:
    from tars.core.logger import setup_logger
    setup_logger(level="DEBUG", log_file="./logs/tars.log")
    
    # Then in any module:
    import logging
    logger = logging.getLogger("tars.vision.detector")
    logger.info("Detected %d objects", count)
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from tars.core.config import LoggingConfig


# ANSI color codes for console output
class _Colors:
    RESET = "\033[0m"
    GREY = "\033[38;5;245m"
    BLUE = "\033[38;5;75m"
    GREEN = "\033[38;5;114m"
    YELLOW = "\033[38;5;221m"
    RED = "\033[38;5;203m"
    BOLD_RED = "\033[1;38;5;196m"
    CYAN = "\033[38;5;117m"

    LEVEL_COLORS = {
        logging.DEBUG: GREY,
        logging.INFO: GREEN,
        logging.WARNING: YELLOW,
        logging.ERROR: RED,
        logging.CRITICAL: BOLD_RED,
    }


class _ColoredFormatter(logging.Formatter):
    """
    Console formatter with ANSI colors.
    
    Output format:
        12:34:56 INFO  tars.voice.stt │ Transcribed: "hello TARS"
    """

    def __init__(self):
        super().__init__()

    def format(self, record: logging.LogRecord) -> str:
        color = _Colors.LEVEL_COLORS.get(record.levelno, _Colors.RESET)
        
        timestamp = _Colors.GREY + self.formatTime(record, "%H:%M:%S") + _Colors.RESET
        level = color + f"{record.levelname:<5}" + _Colors.RESET
        name = _Colors.CYAN + record.name + _Colors.RESET
        message = record.getMessage()

        formatted = f"{timestamp} {level} {name} │ {message}"

        if record.exc_info and record.exc_info[0] is not None:
            formatted += "\n" + self.formatException(record.exc_info)

        return formatted


class _FileFormatter(logging.Formatter):
    """
    Plain text formatter for file output.
    
    Output format:
        2025-01-15 12:34:56,789 INFO  tars.voice.stt | Transcribed: "hello TARS"
    """

    def __init__(self):
        super().__init__(
            fmt="%(asctime)s %(levelname)-5s %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )


def setup_logger(config: LoggingConfig | None = None) -> logging.Logger:
    """
    Configure the root 'tars' logger with console and file handlers.
    
    Call this once at startup. After this, any module can do:
        logger = logging.getLogger("tars.module_name")
        logger.info("message")
    
    Args:
        config: LoggingConfig instance. If None, uses defaults.
        
    Returns:
        The configured 'tars' root logger.
    """
    if config is None:
        config = LoggingConfig()

    # Get or create the root tars logger
    root_logger = logging.getLogger("tars")
    root_logger.setLevel(getattr(logging, config.level.upper(), logging.INFO))

    # Remove existing handlers (prevents duplicate output on reload)
    root_logger.handlers.clear()

    # Console handler
    if config.console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(_ColoredFormatter())
        root_logger.addHandler(console_handler)

    # File handler (rotating)
    if config.file:
        log_path = Path(config.file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            filename=str(log_path),
            maxBytes=config.max_file_size_mb * 1024 * 1024,
            backupCount=config.backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(_FileFormatter())
        root_logger.addHandler(file_handler)

    root_logger.info("Logger initialized (level=%s)", config.level)
    return root_logger
