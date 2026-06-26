"""
src/core/logger.py
==================
Centralised logger factory for the TalentIQ pipeline.

All pipeline modules obtain their logger through ``get_logger(name)`` so
that the logging configuration from ``configs/logging.yaml`` is applied
consistently.  The factory is lazy: the YAML config is loaded at most once
per process regardless of how many times ``get_logger()`` is called.
"""

from __future__ import annotations

import logging
import logging.config
import logging.handlers
from pathlib import Path
from typing import Optional

_configured: bool = False
"""Module-level flag so dictConfig is called at most once per process."""

_LOGGING_YAML = Path(__file__).resolve().parents[2] / "configs" / "logging.yaml"


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """Return a named logger, applying the YAML config on first call.

    On the first call the function attempts to load
    ``configs/logging.yaml`` via ``logging.config.dictConfig``.  If the
    file is absent or malformed it falls back to ``basicConfig(INFO)``.
    Subsequent calls skip the configuration step entirely.

    Args:
        name: Logger name — use ``__name__`` in every module.
        level: Optional level override applied *only* to the returned
            logger instance (does not affect other loggers).

    Returns:
        A configured ``logging.Logger`` instance.
    """
    global _configured

    if not _configured:
        _configure_logging()
        _configured = True

    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    return logger


def _configure_logging() -> None:
    """Apply the YAML logging config or fall back to basicConfig.

    Raises nothing: a misconfigured logging setup must never crash the
    pipeline.
    """
    if _LOGGING_YAML.exists():
        try:
            import yaml  # type: ignore[import]

            with _LOGGING_YAML.open("r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)

            # Ensure the log directory exists before applying the config.
            _ensure_log_dir(cfg)
            logging.config.dictConfig(cfg)
            return
        except Exception as exc:  # noqa: BLE001
            # Fall through to basicConfig below.
            print(f"[TalentIQ] Warning: could not load logging.yaml – {exc}")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _ensure_log_dir(cfg: dict) -> None:
    """Create the log directory referenced by any RotatingFileHandler.

    Args:
        cfg: The dict produced by ``yaml.safe_load`` on ``logging.yaml``.
    """
    for handler in cfg.get("handlers", {}).values():
        filename = handler.get("filename")
        if filename:
            Path(filename).parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Backwards-compatible alias (keeps existing code that calls setup_logger)
# ---------------------------------------------------------------------------

def setup_logger(name: str) -> logging.Logger:
    """Alias for ``get_logger``.  Kept for backwards compatibility.

    Args:
        name: Logger name.

    Returns:
        A configured ``logging.Logger``.
    """
    return get_logger(name)
