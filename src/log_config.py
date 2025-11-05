import logging
import sys


def configure_logging():
    logger = logging.getLogger('Logger')  # Shared logger name
    logger.setLevel(logging.INFO)
    if not logger.hasHandlers():  # Prevent duplicate handlers
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


logger = configure_logging()
