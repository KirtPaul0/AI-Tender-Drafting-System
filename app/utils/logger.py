"""
Centralized logging configuration for the AI Tender Drafting System.

Every module in the project should import its logger from this file.
"""

import logging
from pathlib import Path


# -------------------------------------------------
# Create the logs directory if it doesn't exist
# -------------------------------------------------

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / "application.log"


# -------------------------------------------------
# Configure the root logger
# -------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)


def get_logger(name: str) -> logging.Logger:
    """
    Returns a logger instance.

    Parameters
    ----------
    name : str
        Usually pass __name__ from the calling module.

    Returns
    -------
    logging.Logger
        Configured logger object.
    """
    return logging.getLogger(name)