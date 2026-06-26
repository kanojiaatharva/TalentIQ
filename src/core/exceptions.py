"""
src/core/exceptions.py
======================
Centralised exception hierarchy for the TalentIQ pipeline.

All custom exceptions inherit from ``TalentIQException`` so callers can
choose to catch the base class when they want to silence all pipeline errors,
or catch a specific subclass when they need finer control.

Design rules
------------
- Every exception carries a human-readable ``message`` and an optional
  ``context`` dict for structured logging.
- No exception class does any work beyond storing its payload; logic lives
  in the raising module.
- The hierarchy is flat (one level below the base) to keep ``except`` clauses
  readable.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class TalentIQException(Exception):
    """Base class for all TalentIQ pipeline exceptions.

    Args:
        message: Human-readable error description.
        context: Optional mapping of additional diagnostic key-value pairs
            (candidate ID, file path, line number, …) attached for
            structured logging.
    """

    def __init__(
        self,
        message: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.context: Dict[str, Any] = context or {}

    def __repr__(self) -> str:
        ctx = f", context={self.context}" if self.context else ""
        return f"{type(self).__name__}({self.message!r}{ctx})"


class ParserError(TalentIQException):
    """Raised when a raw record cannot be converted to a domain model.

    This is a *hard* failure: the record is structurally invalid (missing
    mandatory fields, completely unrecognisable schema, etc.) and should be
    counted as a failed parse and excluded from downstream processing.

    Contrast with ``ValidationWarning``, which records *soft* anomalies on
    records that are still usable.
    """


class DataLoaderError(TalentIQException):
    """Raised when file I/O or data ingestion fails."""


class ValidationError(TalentIQException):
    """Raised when a field value violates a hard constraint.

    Unlike ``ParserError``, a ``ValidationError`` may be raised on an
    otherwise parseable record when the caller has set ``strict=True``.
    In non-strict mode the same condition is recorded as a warning.
    """


class EmbeddingError(TalentIQException):
    """Raised when embedding generation or cache operations fail."""


class ConfigurationError(TalentIQException):
    """Raised when the resolved configuration is invalid or inconsistent."""
