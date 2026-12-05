import logging
import os
import re
from logging.handlers import RotatingFileHandler

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "greenthumb.log")
MAX_LOG_SIZE = 10 * 1024 * 1024  # 10MB
BACKUP_COUNT = 5
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
CONSOLE_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
FILE_FORMAT = (
    "%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s"
)
logger = logging.getLogger(__name__)


def get_logger(name: str) -> logging.Logger:
    """Return a hierarchical child logger under 'greenthumb'."""
    configure_logging()
    return logging.getLogger(f"greenthumb.{name}")


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the hierarchical root logger for greenthumb."""
    logger = logging.getLogger("greenthumb")
    logger.setLevel(level)
    if logger.handlers:
        return logger
    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=MAX_LOG_SIZE, backupCount=BACKUP_COUNT, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(FILE_FORMAT))
    file_handler.addFilter(SensitiveDataFilter())

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(CONSOLE_FORMAT))
    console_handler.addFilter(SensitiveDataFilter())

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.info("Logging configured successfully")
    return logger


class SensitiveDataFilter(logging.Filter):
    """Filter to remove sensitive data from the logs"""

    def filter(self, record: logging.LogRecord) -> bool:
        """Filter the record"""
        msg = record.getMessage()
        if msg:
            msg = re.sub(r'password="[^"]*"', 'password="********"', msg)
            msg = re.sub(r'token="[^"]*"', 'token="********"', msg)
            msg = re.sub(r'api_key="[^"]*"', 'api_key="********"', msg)
            msg = re.sub(r'secret_key="[^"]*"', 'secret_key="********"', msg)
            msg = re.sub(r'access_token="[^"]*"', 'access_token="********"', msg)
            msg = re.sub(r'refresh_token="[^"]*"', 'refresh_token="********"', msg)
            msg = re.sub(r'client_secret="[^"]*"', 'client_secret="********"', msg)
            msg = re.sub(r'client_id="[^"]*"', 'client_id="********"', msg)
            msg = re.sub(r'prompt="[^"]*"', 'prompt="********"', msg)
            record.msg = msg
            record.args = ()  # Message has been formatted and sanitized; prevent re-formatting
        return True
