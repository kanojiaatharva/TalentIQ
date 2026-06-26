import logging
import logging.config
from src.configs.config import settings

def setup_logger(name: str) -> logging.Logger:
    """Initialize and get a logger using the centralized config."""
    config_dict = settings.get_logging_config()
    if config_dict:
        logging.config.dictConfig(config_dict)
    else:
        logging.basicConfig(level=logging.INFO)
    return logging.getLogger(name)
