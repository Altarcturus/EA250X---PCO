import time
import logging
import sys
from typing import Any, Callable


def configure_logging() -> logging.Logger:
    """Configure and return the shared logger."""
    logger = logging.getLogger('Logger')  # Shared logger name
    logger.setLevel(logging.INFO)
    if not logger.hasHandlers():  # Prevent duplicate handlers
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def runtime(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator to log the runtime of a function."""
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.time()
        res = func(*args, **kwargs)
        end = time.time()
        with open("data/log/runtime.log", 'a') as f:
            current = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            minutes = int((end - start) // 60)
            seconds = int((end - start) % 60)
            f.write(
                f"{current}: {func.__name__} performed in {minutes:02d} min {seconds:02d} s.\n")
        return res
    return wrapper


logger = configure_logging()
