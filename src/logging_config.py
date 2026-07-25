"""
logging_config.py
-------------------
Central logging setup for every CloudData-Pulse module/script.

Usage:
    from logging_config import get_logger
    logger = get_logger(__name__)
    logger.info("Something happened")

Behavior:
- Log level is read from the LOG_LEVEL env var (default INFO).
- Logs go to stdout (so they show up in `docker logs`, CI output, etc.)
  and also to a rotating file under logs/clouddata_pulse.log so history
  survives across runs.
- Calling get_logger() multiple times (e.g. once per module) is safe -
  handlers are only attached to the root "clouddata_pulse" logger once.
"""

import logging
import os
from logging.handlers import RotatingFileHandler

_LOG_DIR = "logs"
_LOG_FILE = os.path.join(_LOG_DIR, "clouddata_pulse.log")
_ROOT_LOGGER_NAME = "clouddata_pulse"
_configured = False


def _configure_root_logger() -> None:
    global _configured
    if _configured:
        return

    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    root = logging.getLogger(_ROOT_LOGGER_NAME)
    root.setLevel(level)
    root.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    try:
        os.makedirs(_LOG_DIR, exist_ok=True)
        file_handler = RotatingFileHandler(
            _LOG_FILE, maxBytes=5_000_000, backupCount=3
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError:
        # Read-only filesystem or similar - console logging still works.
        root.warning("Could not create log file at %s; logging to console only.", _LOG_FILE)

    _configured = True


def get_logger(name: str = _ROOT_LOGGER_NAME) -> logging.Logger:
    """Return a module-level logger nested under the shared root logger."""
    _configure_root_logger()
    if name and name != _ROOT_LOGGER_NAME:
        return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")
    return logging.getLogger(_ROOT_LOGGER_NAME)
