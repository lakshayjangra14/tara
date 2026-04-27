"""
TARS Core Module
~~~~~~~~~~~~~~~~
Foundation components: event bus, configuration, logging.
"""

from tars.core.event_bus import EventBus
from tars.core.config import TarsConfig, load_config
from tars.core.logger import setup_logger

__all__ = ["EventBus", "TarsConfig", "load_config", "setup_logger"]
