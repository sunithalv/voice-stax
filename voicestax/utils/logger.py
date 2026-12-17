import atexit
import logging
import queue
import sys
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path

logger = logging.getLogger("voicestax")
logger.addHandler(logging.NullHandler())

_DEFAULT_LOG_FILE = Path("voicestax.log")      # relative to the working directory
_listener: QueueListener | None = None


def logging_is_configured() -> bool:
    """True if the host application (or an earlier setup_logging call) set up logging."""
    own = any(not isinstance(h, logging.NullHandler) for h in logger.handlers)
    return own or bool(logging.getLogger().handlers)


def setup_logging(
    level: str = "INFO",
    mode: str = "both",                  # "console" | "file" | "both"
    log_file: str | Path = _DEFAULT_LOG_FILE,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    global _listener

    # Re-calls: stop the previous background writer first.
    if _listener is not None:
        _listener.stop()
        _listener = None

    _logger = logging.getLogger("voicestax")
    _logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    _logger.handlers.clear()
    _logger.propagate = False

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handlers: list[logging.Handler] = []
    resolved_log_file = None

    if mode in ("console", "both"):
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        handlers.append(console_handler)

    if mode in ("file", "both"):
        resolved_log_file = Path(log_file).resolve()
        resolved_log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            resolved_log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)

    if handlers:
        # The event loop only puts records on a queue. A background
        # thread does the slow console and disk writes.
        log_queue: queue.SimpleQueue = queue.SimpleQueue()
        _listener = QueueListener(log_queue, *handlers, respect_handler_level=True)
        _listener.start()
        atexit.register(_listener.stop)
        _logger.addHandler(QueueHandler(log_queue))

    if resolved_log_file is not None:
        _logger.info(f"Logging to: {resolved_log_file}")

    _logger.info("=" * 60)
    _logger.info("  VoiceStax logging initialized")
    _logger.info("=" * 60)

    return _logger