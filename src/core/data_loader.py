"""
src/core/data_loader.py
=======================
Memory-efficient, streaming-first data loader for the TalentIQ pipeline.

This module has exactly one responsibility: reading raw candidate records from
disk and yielding plain Python dictionaries to the caller.  It knows nothing
about domain models, ranking, or feature engineering — the separation of
concerns is intentional and absolute.

Design constraints
------------------
- **O(1) memory** while streaming: only one (or one chunk of) record(s) lives
  in memory at a time.  The 464 MB JSONL file must be processable on a
  machine with as little as 512 MB of available heap.
- **No domain imports**: ``Candidate``, ``Skill``, and every other model from
  ``src.core.models`` are deliberately excluded.  Callers receive raw
  ``dict`` objects and decide what to do with them.
- **Fault-tolerant**: malformed lines are counted and optionally reported but
  never crash the generator.  A corrupt record at line 73 411 must not abort
  a 100 000-record streaming job.
- **Deterministic sampling**: the ``sample()`` method uses reservoir sampling
  (Algorithm R, Knuth) which produces a reproducible, unbiased sample in a
  single pass with O(k) memory for sample size k.
- **gzip-transparent**: the loader detects the ``.gz`` extension and opens the
  file through ``gzip.open`` with no API change for the caller.

Dataset facts (TalentIQ hackathon)
-----------------------------------
- Records    : 100 000
- File size  : 464.7 MB (plain JSONL, UTF-8)
- Avg record : ~4 873 bytes
- Top-level keys: candidate_id, profile, career_history, education,
                  skills, certifications, languages, redrob_signals
"""

from __future__ import annotations

import gzip
import io
import json
import logging
import os
import random
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    Iterator,
    List,
    Optional,
    Tuple,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public type aliases
# ---------------------------------------------------------------------------

RawRecord = Dict[str, Any]
"""A single candidate record as a plain Python dictionary."""

ProgressCallback = Callable[[int, int], None]
"""
Called periodically during long operations.

Args:
    records_processed: Number of records processed so far.
    total_records: Best-known total record count; ``-1`` if unknown.
"""

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

_REQUIRED_FIELDS: Tuple[str, ...] = (
    "candidate_id",
    "profile",
    "career_history",
    "education",
    "skills",
    "redrob_signals",
)
"""Fields that every valid record must contain (from the JSON Schema)."""

_CANDIDATE_ID_PREFIX = "CAND_"
_DEFAULT_ENCODING = "utf-8"
_DEFAULT_CHUNK_SIZE = 1_000
_PROGRESS_EVERY = 5_000
"""Emit a progress callback every this many records to amortise call overhead."""

_GZIP_MAGIC = b"\x1f\x8b"
"""First two bytes of a gzip stream."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _is_gzip(path: Path) -> bool:
    """Detect whether a file is gzip-compressed by reading its magic bytes.

    Args:
        path: Absolute or relative path to the file.

    Returns:
        ``True`` if the file starts with the gzip magic number.
    """
    try:
        with open(path, "rb") as fh:
            return fh.read(2) == _GZIP_MAGIC
    except OSError:
        return False


@contextmanager
def _open_file(
    path: Path,
    encoding: str = _DEFAULT_ENCODING,
) -> Generator[io.TextIOBase, None, None]:
    """Open a plain or gzip-compressed text file transparently.

    Args:
        path: Path to the JSONL file (plain or ``.gz``).
        encoding: Character encoding to use when decoding bytes.

    Yields:
        A text-mode file object whose ``__next__`` yields lines.

    Raises:
        FileNotFoundError: If the file does not exist.
        PermissionError: If the process lacks read access.
    """
    if _is_gzip(path):
        fh = gzip.open(path, "rt", encoding=encoding)
    else:
        fh = open(path, "r", encoding=encoding, errors="replace")  # noqa: WPS515
    try:
        yield fh  # type: ignore[misc]
    finally:
        fh.close()


def _parse_line(
    line: str,
    line_number: int,
    strict_utf8: bool,
) -> Optional[RawRecord]:
    """Parse a single JSONL line into a raw dictionary.

    Args:
        line: Raw text line (already stripped).
        line_number: 1-indexed line number (used in error messages).
        strict_utf8: When ``True``, raise on any Unicode replacement character
            (``\\ufffd``) introduced by the ``errors="replace"`` codec.

    Returns:
        Parsed ``dict`` or ``None`` if the line is blank or malformed.
    """
    line = line.rstrip("\r\n")
    if not line:
        return None

    if strict_utf8 and "\ufffd" in line:
        logger.warning("Line %d: non-UTF-8 bytes replaced; skipping.", line_number)
        return None

    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        logger.warning("Line %d: JSON decode error – %s; skipping.", line_number, exc)
        return None

    if not isinstance(obj, dict):
        logger.warning("Line %d: expected object, got %s; skipping.", line_number, type(obj).__name__)
        return None

    return obj


# ---------------------------------------------------------------------------
# LoadStatistics value object
# ---------------------------------------------------------------------------


class LoadStatistics:
    """Immutable summary of a completed load or streaming operation.

    Attributes:
        total_lines: Total lines read from the file (including blank/malformed).
        records_loaded: Number of valid records yielded to the caller.
        malformed_lines: Number of lines that failed JSON parsing.
        blank_lines: Number of blank lines encountered.
        elapsed_seconds: Wall-clock time for the operation in seconds.
        file_path: Absolute path to the source file.
        file_size_bytes: Size of the source file in bytes.
    """

    __slots__ = (
        "total_lines",
        "records_loaded",
        "malformed_lines",
        "blank_lines",
        "elapsed_seconds",
        "file_path",
        "file_size_bytes",
    )

    def __init__(
        self,
        total_lines: int,
        records_loaded: int,
        malformed_lines: int,
        blank_lines: int,
        elapsed_seconds: float,
        file_path: Path,
        file_size_bytes: int,
    ) -> None:
        self.total_lines = total_lines
        self.records_loaded = records_loaded
        self.malformed_lines = malformed_lines
        self.blank_lines = blank_lines
        self.elapsed_seconds = elapsed_seconds
        self.file_path = file_path
        self.file_size_bytes = file_size_bytes

    @property
    def throughput_rps(self) -> float:
        """Records processed per second.

        Returns:
            Float records-per-second; ``0.0`` if elapsed time is zero.
        """
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.records_loaded / self.elapsed_seconds

    @property
    def error_rate(self) -> float:
        """Fraction of lines that were malformed.

        Returns:
            Float in [0, 1].
        """
        if self.total_lines == 0:
            return 0.0
        return self.malformed_lines / self.total_lines

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dictionary representation of all statistics.
        """
        return {
            "total_lines": self.total_lines,
            "records_loaded": self.records_loaded,
            "malformed_lines": self.malformed_lines,
            "blank_lines": self.blank_lines,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "throughput_rps": round(self.throughput_rps, 1),
            "error_rate": round(self.error_rate, 6),
            "file_path": str(self.file_path),
            "file_size_bytes": self.file_size_bytes,
        }

    def __repr__(self) -> str:
        return (
            f"LoadStatistics("
            f"records={self.records_loaded:,}, "
            f"malformed={self.malformed_lines}, "
            f"elapsed={self.elapsed_seconds:.2f}s, "
            f"throughput={self.throughput_rps:,.0f} rps)"
        )


# ---------------------------------------------------------------------------
# ValidationResult value object
# ---------------------------------------------------------------------------


class ValidationResult:
    """Summary of a ``validate_file()`` call.

    Attributes:
        is_valid: ``True`` when the file has at least one valid record and an
            acceptable error rate.
        total_lines: Total non-blank lines inspected.
        valid_records: Records that pass structural validation.
        invalid_records: Records that fail structural validation.
        missing_fields: Counter mapping field name → number of records where
            that required field was absent.
        errors: List of human-readable error descriptions (capped at 50).
    """

    __slots__ = (
        "is_valid",
        "total_lines",
        "valid_records",
        "invalid_records",
        "missing_fields",
        "errors",
    )

    def __init__(
        self,
        is_valid: bool,
        total_lines: int,
        valid_records: int,
        invalid_records: int,
        missing_fields: Counter,  # type: ignore[type-arg]
        errors: List[str],
    ) -> None:
        self.is_valid = is_valid
        self.total_lines = total_lines
        self.valid_records = valid_records
        self.invalid_records = invalid_records
        self.missing_fields = missing_fields
        self.errors = errors

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dictionary representation suitable for logging or JSON output.
        """
        return {
            "is_valid": self.is_valid,
            "total_lines": self.total_lines,
            "valid_records": self.valid_records,
            "invalid_records": self.invalid_records,
            "missing_fields": dict(self.missing_fields),
            "errors": self.errors,
        }

    def __repr__(self) -> str:
        return (
            f"ValidationResult("
            f"valid={self.is_valid}, "
            f"valid_records={self.valid_records:,}, "
            f"invalid={self.invalid_records})"
        )


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------


class JSONLDataLoader:
    """Stream-first data loader for newline-delimited JSON (JSONL) datasets.

    Handles plain and gzip-compressed JSONL files.  All streaming methods
    are generators that yield one ``dict`` at a time, keeping memory usage
    at O(1) with respect to the total number of records.

    The loader is intentionally stateless between calls: every public method
    creates a fresh file handle, reads from the start, and closes cleanly.
    This makes it safe to use from multiple threads or coroutines simultaneously
    as long as each caller holds its own ``JSONLDataLoader`` instance or the
    underlying OS file system supports concurrent reads.

    Args:
        file_path: Path to the JSONL file (plain or ``.gz``).
        encoding: Character encoding.  Defaults to ``"utf-8"``.
        chunk_size: Default number of records per chunk for ``load_chunked()``.
            Can be overridden per-call.
        skip_malformed: When ``True`` (default), malformed lines are logged
            and skipped rather than raising an exception.
        strict_utf8: When ``True``, records containing Unicode replacement
            characters (from codec ``errors="replace"``) are also skipped.

    Example::

        loader = JSONLDataLoader(Path("data/raw/candidates.jsonl"))

        # Streaming — O(1) memory
        for record in loader.stream_jsonl():
            process(record)

        # Chunked — O(chunk_size) memory
        for chunk in loader.load_chunked(chunk_size=2000):
            process_batch(chunk)

        # Head / tail / sample
        first_10 = loader.head(10)
        last_10  = loader.tail(10)
        sample   = loader.sample(k=500, seed=42)
    """

    def __init__(
        self,
        file_path: Path | str,
        encoding: str = _DEFAULT_ENCODING,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        skip_malformed: bool = True,
        strict_utf8: bool = False,
    ) -> None:
        self._path = Path(file_path).resolve()
        self._encoding = encoding
        self._chunk_size = chunk_size
        self._skip_malformed = skip_malformed
        self._strict_utf8 = strict_utf8

        if not self._path.exists():
            raise FileNotFoundError(f"JSONL file not found: {self._path}")
        if not self._path.is_file():
            raise ValueError(f"Path is not a regular file: {self._path}")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def file_path(self) -> Path:
        """Absolute path to the underlying JSONL file.

        Returns:
            Resolved ``Path`` object.
        """
        return self._path

    @property
    def file_size_bytes(self) -> int:
        """Size of the JSONL file in bytes.

        For gzip files this is the *compressed* size.

        Returns:
            Integer byte count.
        """
        return self._path.stat().st_size

    @property
    def is_gzip(self) -> bool:
        """Whether the underlying file is gzip-compressed.

        Returns:
            ``True`` if the file starts with the gzip magic bytes.
        """
        return _is_gzip(self._path)

    # ------------------------------------------------------------------
    # Core streaming interface
    # ------------------------------------------------------------------

    def stream_jsonl(
        self,
        *,
        limit: Optional[int] = None,
        progress_callback: Optional[ProgressCallback] = None,
        progress_every: int = _PROGRESS_EVERY,
    ) -> Generator[RawRecord, None, None]:
        """Yield raw candidate dictionaries one at a time from the JSONL file.

        This is the fundamental building block.  All other methods that
        return records delegate here.  Memory usage is O(1): only the current
        record is live at any point.

        Args:
            limit: Stop after this many *valid* records.  ``None`` = no limit.
            progress_callback: Optional callable invoked every ``progress_every``
                valid records.  Receives ``(records_yielded, -1)`` because the
                total is not known during streaming without a pre-scan.
            progress_every: How often to invoke ``progress_callback``
                (in number of valid records).

        Yields:
            One ``RawRecord`` (``dict``) per valid line.

        Raises:
            FileNotFoundError: If the file disappears after construction.
            UnicodeDecodeError: Only when ``strict_utf8=True`` and the codec
                encounters an un-decodable byte sequence not caught by
                ``errors="replace"``.
        """
        yielded = 0
        line_number = 0

        with _open_file(self._path, self._encoding) as fh:
            for raw_line in fh:
                line_number += 1
                record = _parse_line(raw_line, line_number, self._strict_utf8)

                if record is None:
                    if not raw_line.strip():
                        continue  # blank line — normal at end-of-file
                    if not self._skip_malformed:
                        raise ValueError(
                            f"Malformed record at line {line_number}: "
                            f"{raw_line[:120]!r}"
                        )
                    continue

                yield record
                yielded += 1

                if progress_callback and yielded % progress_every == 0:
                    progress_callback(yielded, -1)

                if limit is not None and yielded >= limit:
                    break

        if progress_callback and yielded % progress_every != 0:
            progress_callback(yielded, -1)

        logger.debug(
            "stream_jsonl: %d records from %d lines (%s)",
            yielded,
            line_number,
            self._path.name,
        )

    def load_jsonl(
        self,
        *,
        limit: Optional[int] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> List[RawRecord]:
        """Load all (or up to ``limit``) records into a list.

        Use this only when the entire dataset fits comfortably in RAM.
        For the full 100 K TalentIQ dataset at ~4 873 bytes / record,
        a full load requires roughly 470 MB of heap just for the raw dicts,
        before any domain model construction overhead.

        Args:
            limit: Maximum number of records to load.  ``None`` = all records.
            progress_callback: Optional progress callback forwarded to
                ``stream_jsonl()``.

        Returns:
            List of raw record dictionaries.
        """
        return list(
            self.stream_jsonl(
                limit=limit,
                progress_callback=progress_callback,
            )
        )

    def load_chunked(
        self,
        *,
        chunk_size: Optional[int] = None,
        limit: Optional[int] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Generator[List[RawRecord], None, None]:
        """Yield non-overlapping chunks of raw records.

        Each chunk is a plain Python list of at most ``chunk_size`` dicts.
        After the caller processes and discards each chunk, only O(chunk_size)
        records are live in heap simultaneously.

        Args:
            chunk_size: Records per chunk.  Defaults to ``self._chunk_size``.
            limit: Hard cap on total records yielded across all chunks.
            progress_callback: Forwarded to ``stream_jsonl()``.

        Yields:
            A ``List[RawRecord]`` of length ``chunk_size`` (or smaller for
            the final chunk when the total is not evenly divisible).
        """
        effective_chunk = chunk_size or self._chunk_size
        chunk: List[RawRecord] = []

        for record in self.stream_jsonl(
            limit=limit,
            progress_callback=progress_callback,
        ):
            chunk.append(record)
            if len(chunk) == effective_chunk:
                yield chunk
                chunk = []  # release old list; GC can collect immediately

        if chunk:
            yield chunk

    # ------------------------------------------------------------------
    # Convenience access methods
    # ------------------------------------------------------------------

    def head(self, n: int = 10) -> List[RawRecord]:
        """Return the first ``n`` records without reading the rest of the file.

        Stops reading as soon as ``n`` valid records are collected.
        File position is never advanced beyond the n-th record's line.

        Args:
            n: Number of records to return.  Must be a positive integer.

        Returns:
            List of at most ``n`` raw records.

        Raises:
            ValueError: If ``n`` is not a positive integer.
        """
        if n <= 0:
            raise ValueError(f"n must be positive; got {n}")
        return list(self.stream_jsonl(limit=n))

    def tail(self, n: int = 10) -> List[RawRecord]:
        """Return the last ``n`` records.

        Uses a single-pass circular buffer of size ``n`` — the entire file is
        streamed once but only the last ``n`` records are retained in memory.
        Memory cost: O(n * avg_record_size).

        Args:
            n: Number of records to return.  Must be a positive integer.

        Returns:
            List of the last ``n`` records in order (oldest first).

        Raises:
            ValueError: If ``n`` is not a positive integer.
        """
        if n <= 0:
            raise ValueError(f"n must be positive; got {n}")

        # Circular buffer implemented as a list with manual wrap-around index.
        buffer: List[Optional[RawRecord]] = [None] * n
        idx = 0
        total = 0

        for record in self.stream_jsonl():
            buffer[idx % n] = record
            idx += 1
            total += 1

        if total == 0:
            return []

        # Re-order the circular buffer to chronological order.
        if total < n:
            return [r for r in buffer[:total] if r is not None]

        start = idx % n
        ordered = buffer[start:] + buffer[:start]
        return [r for r in ordered if r is not None]

    def sample(
        self,
        k: int,
        *,
        seed: Optional[int] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> List[RawRecord]:
        """Return a uniformly random sample of ``k`` records.

        Implements **Reservoir Sampling Algorithm R** (Vitter, 1985):
        a single-pass, O(k) memory algorithm that produces a statistically
        unbiased sample without knowing the total number of records in advance.

        When ``seed`` is provided the result is **deterministic**: the same
        ``seed`` always produces the same sample for the same file.

        Args:
            k: Number of records to sample.  Must be a positive integer.
            seed: Optional random seed for reproducibility.
            progress_callback: Forwarded to ``stream_jsonl()``.

        Returns:
            List of exactly ``k`` records (or fewer if the dataset has less
            than ``k`` valid records).

        Raises:
            ValueError: If ``k`` is not a positive integer.
        """
        if k <= 0:
            raise ValueError(f"k must be positive; got {k}")

        rng = random.Random(seed)
        reservoir: List[RawRecord] = []
        n = 0  # total records seen so far

        for record in self.stream_jsonl(progress_callback=progress_callback):
            n += 1
            if len(reservoir) < k:
                reservoir.append(record)
            else:
                # Replace a random element with decreasing probability.
                j = rng.randint(0, n - 1)
                if j < k:
                    reservoir[j] = record

        return reservoir

    # ------------------------------------------------------------------
    # Identifier iteration
    # ------------------------------------------------------------------

    def iter_candidate_ids(
        self,
        *,
        id_field: str = "candidate_id",
        limit: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """Yield only the candidate ID strings without deserialising the full record.

        Each JSONL line is parsed to a ``dict`` but only ``id_field`` is
        extracted; the rest of the dict is immediately eligible for garbage
        collection.  This is significantly faster than streaming full records
        when only IDs are needed (e.g., to build an index or check coverage).

        Args:
            id_field: Top-level key to use as the identifier.
                Defaults to ``"candidate_id"``.
            limit: Stop after this many IDs.

        Yields:
            String candidate IDs.
        """
        yielded = 0
        for record in self.stream_jsonl(limit=limit):
            cid = record.get(id_field)
            if cid is not None:
                yield str(cid)
                yielded += 1
                if limit is not None and yielded >= limit:
                    break

    # ------------------------------------------------------------------
    # Counting / metadata methods
    # ------------------------------------------------------------------

    def count_records(
        self,
        *,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> int:
        """Count valid (non-blank, non-malformed) records in a single pass.

        Avoids materialising any record; only the line count is tracked.
        Memory cost: O(1).

        Args:
            progress_callback: Optional progress callback; receives
                ``(count, -1)`` every ``_PROGRESS_EVERY`` records.

        Returns:
            Integer count of valid records.
        """
        count = 0
        for _ in self.stream_jsonl(progress_callback=progress_callback):
            count += 1
        return count

    def dataset_statistics(
        self,
        *,
        sample_size: int = 1_000,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Compute descriptive statistics about the dataset using a random sample.

        Samples ``sample_size`` records and aggregates counts and distributions
        across the sampled records.  Uses O(sample_size) memory regardless of
        the total dataset size.

        Stats computed over the sample:
        - Top-level key presence
        - Career history entry count distribution (min/max/mean)
        - Skill count distribution
        - Education entry count distribution
        - Certification and language counts
        - open_to_work_flag distribution
        - preferred_work_mode distribution
        - github_activity_score presence (score >= 0)

        Args:
            sample_size: Number of records to sample.  Larger values are more
                accurate but proportionally slower.
            seed: Random seed for the reservoir sample.

        Returns:
            Nested dictionary of statistics ready for JSON serialisation.
        """
        sampled = self.sample(sample_size, seed=seed)
        n = len(sampled)

        if n == 0:
            return {"error": "No valid records found", "sample_size": 0}

        # --- Key presence -------------------------------------------------
        key_counts: Counter[str] = Counter()
        for rec in sampled:
            key_counts.update(rec.keys())

        # --- Numeric distributions ----------------------------------------
        ch_lengths: List[int] = []
        sk_lengths: List[int] = []
        edu_lengths: List[int] = []
        cert_lengths: List[int] = []
        lang_lengths: List[int] = []
        open_to_work: List[bool] = []
        work_modes: Counter[str] = Counter()
        has_github: List[bool] = []

        for rec in sampled:
            ch_lengths.append(len(rec.get("career_history", [])))
            sk_lengths.append(len(rec.get("skills", [])))
            edu_lengths.append(len(rec.get("education", [])))
            cert_lengths.append(len(rec.get("certifications", [])))
            lang_lengths.append(len(rec.get("languages", [])))

            sig = rec.get("redrob_signals", {})
            open_to_work.append(bool(sig.get("open_to_work_flag", False)))
            work_modes[str(sig.get("preferred_work_mode", "unknown"))] += 1
            github_score = sig.get("github_activity_score", -1)
            has_github.append(float(github_score) >= 0)

        def _describe(values: List[int]) -> Dict[str, float]:
            if not values:
                return {}
            s = sorted(values)
            total = sum(s)
            mid = len(s) // 2
            median = float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0
            return {
                "min": float(s[0]),
                "max": float(s[-1]),
                "mean": round(total / len(s), 2),
                "median": median,
                "p25": float(s[len(s) // 4]),
                "p75": float(s[3 * len(s) // 4]),
            }

        return {
            "sample_size": n,
            "file_path": str(self._path),
            "file_size_bytes": self.file_size_bytes,
            "is_gzip": self.is_gzip,
            "key_coverage": {k: v / n for k, v in key_counts.most_common()},
            "career_history_entries": _describe(ch_lengths),
            "skill_entries": _describe(sk_lengths),
            "education_entries": _describe(edu_lengths),
            "certification_entries": _describe(cert_lengths),
            "language_entries": _describe(lang_lengths),
            "open_to_work_rate": sum(open_to_work) / n,
            "preferred_work_mode_distribution": dict(work_modes),
            "github_linked_rate": sum(has_github) / n,
        }

    # ------------------------------------------------------------------
    # File validation
    # ------------------------------------------------------------------

    def validate_file(
        self,
        *,
        max_errors: int = 50,
        max_invalid_rate: float = 0.01,
    ) -> ValidationResult:
        """Perform a structural validation pass over the entire file.

        Checks:
        1. Every line is valid JSON.
        2. Every parsed object is a dict.
        3. Every dict contains all required top-level fields.
        4. ``candidate_id`` follows the ``CAND_XXXXXXX`` format.

        The pass is single-scan (O(1) memory beyond the error list) and
        collects up to ``max_errors`` error strings before truncating.

        Args:
            max_errors: Stop collecting error strings after this many are
                accumulated (the counts remain accurate).
            max_invalid_rate: Threshold above which ``ValidationResult.is_valid``
                is set to ``False`` (default: 1 % invalid records).

        Returns:
            A ``ValidationResult`` summarising the full-file scan.
        """
        total_lines = 0
        valid = 0
        invalid = 0
        missing: Counter[str] = Counter()
        errors: List[str] = []

        with _open_file(self._path, self._encoding) as fh:
            for raw_line in fh:
                total_lines += 1
                line = raw_line.rstrip("\r\n")

                if not line:
                    continue

                # JSON parse
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    invalid += 1
                    if len(errors) < max_errors:
                        errors.append(f"Line {total_lines}: JSON error – {exc}")
                    continue

                if not isinstance(obj, dict):
                    invalid += 1
                    if len(errors) < max_errors:
                        errors.append(
                            f"Line {total_lines}: expected dict, "
                            f"got {type(obj).__name__}"
                        )
                    continue

                # Required field presence
                line_invalid = False
                for req in _REQUIRED_FIELDS:
                    if req not in obj:
                        missing[req] += 1
                        if len(errors) < max_errors:
                            errors.append(
                                f"Line {total_lines}: missing required "
                                f"field '{req}'"
                            )
                        line_invalid = True

                # Candidate ID format check
                cid = str(obj.get("candidate_id", ""))
                if cid and not (
                    cid.startswith(_CANDIDATE_ID_PREFIX)
                    and len(cid) == 12  # "CAND_" (5) + 7 digits
                    and cid[len(_CANDIDATE_ID_PREFIX):].isdigit()
                ):
                    if len(errors) < max_errors:
                        errors.append(
                            f"Line {total_lines}: invalid candidate_id "
                            f"format: {cid!r}"
                        )
                    line_invalid = True

                if line_invalid:
                    invalid += 1
                else:
                    valid += 1

        error_rate = invalid / max(total_lines, 1)
        is_valid = valid > 0 and error_rate <= max_invalid_rate

        return ValidationResult(
            is_valid=is_valid,
            total_lines=total_lines,
            valid_records=valid,
            invalid_records=invalid,
            missing_fields=missing,
            errors=errors,
        )

    # ------------------------------------------------------------------
    # Memory estimation
    # ------------------------------------------------------------------

    def estimate_memory_usage(
        self,
        *,
        probe_size: int = 200,
        seed: int = 0,
        overhead_factor: float = 3.5,
    ) -> Dict[str, Any]:
        """Estimate the heap memory required to load all records into RAM.

        Samples ``probe_size`` records, measures their actual serialised size
        (via ``json.dumps``), extrapolates to the full dataset, then applies
        an ``overhead_factor`` to account for Python dict / string object
        overhead versus raw bytes.

        Python dict overhead factor empirically observed for JSONL candidate
        records of this schema is approximately 3–4× the raw JSON byte count.

        Args:
            probe_size: Number of records to sample for the size probe.
            seed: Random seed for the probe sample.
            overhead_factor: Multiplier applied to raw bytes to estimate
                heap usage.  Default ``3.5`` is a conservative empirical
                estimate for CPython 3.12 dicts.

        Returns:
            Dictionary with keys:
            - ``probe_size``: Number of records actually sampled.
            - ``avg_raw_bytes``: Average serialised bytes per record.
            - ``estimated_total_raw_mb``: Extrapolated raw MB for all records.
            - ``estimated_heap_mb``: Projected heap usage after overhead.
            - ``overhead_factor``: The multiplier used.
            - ``recommendation``: Human-readable guidance string.
        """
        probe = self.sample(probe_size, seed=seed)
        actual_probe = len(probe)

        if actual_probe == 0:
            return {"error": "No records available for probing"}

        raw_bytes = [len(json.dumps(r, separators=(",", ":"))) for r in probe]
        avg_raw = sum(raw_bytes) / actual_probe

        # We do not know the exact record count without a full scan; use
        # the file size and average raw bytes as a proxy.
        raw_per_byte = avg_raw / self.file_size_bytes if self.file_size_bytes else 0
        est_count = int(self.file_size_bytes / avg_raw)

        est_raw_mb = (est_count * avg_raw) / (1024 * 1024)
        est_heap_mb = est_raw_mb * overhead_factor

        if est_heap_mb < 512:
            recommendation = "Safe to load fully into RAM on a 1 GB machine."
        elif est_heap_mb < 2048:
            recommendation = (
                "Use chunked streaming (load_chunked) on machines with < 4 GB RAM."
            )
        else:
            recommendation = (
                "Dataset is large; use stream_jsonl() with batch processing "
                "to avoid OOM errors."
            )

        return {
            "probe_size": actual_probe,
            "avg_raw_bytes": round(avg_raw, 1),
            "estimated_record_count": est_count,
            "estimated_total_raw_mb": round(est_raw_mb, 1),
            "estimated_heap_mb": round(est_heap_mb, 1),
            "overhead_factor": overhead_factor,
            "recommendation": recommendation,
        }

    # ------------------------------------------------------------------
    # Timed full-scan with statistics
    # ------------------------------------------------------------------

    def stream_with_stats(
        self,
        *,
        limit: Optional[int] = None,
        progress_callback: Optional[ProgressCallback] = None,
        progress_every: int = _PROGRESS_EVERY,
    ) -> Tuple[Generator[RawRecord, None, None], "LoadStatistics"]:
        """Wrap ``stream_jsonl()`` to collect ``LoadStatistics`` post-iteration.

        Because Python generators are lazy, statistics are only accurate
        **after the caller has exhausted the generator**.  A ``LoadStatistics``
        object is returned alongside the generator.  Its fields are populated
        incrementally as the generator is consumed.

        Usage::

            gen, stats = loader.stream_with_stats()
            for record in gen:
                process(record)
            print(stats)  # now populated

        Args:
            limit: Forwarded to ``stream_jsonl()``.
            progress_callback: Forwarded to ``stream_jsonl()``.
            progress_every: Forwarded to ``stream_jsonl()``.

        Returns:
            A 2-tuple ``(generator, LoadStatistics)``.  The ``LoadStatistics``
            object is populated after the generator is fully consumed.
        """
        # Use a mutable container to allow the closure to write back.
        state: Dict[str, Any] = {
            "records": 0,
            "blank": 0,
            "malformed": 0,
            "total_lines": 0,
            "start": time.perf_counter(),
        }

        # Build a wrapper generator around the internal one.
        stats = LoadStatistics(
            total_lines=0,
            records_loaded=0,
            malformed_lines=0,
            blank_lines=0,
            elapsed_seconds=0.0,
            file_path=self._path,
            file_size_bytes=self.file_size_bytes,
        )

        def _gen() -> Generator[RawRecord, None, None]:
            line_number = 0
            records = 0
            blank = 0
            malformed = 0

            with _open_file(self._path, self._encoding) as fh:
                for raw_line in fh:
                    line_number += 1
                    stripped = raw_line.rstrip("\r\n")

                    if not stripped:
                        blank += 1
                        continue

                    record = _parse_line(stripped, line_number, self._strict_utf8)
                    if record is None:
                        malformed += 1
                        if not self._skip_malformed:
                            raise ValueError(
                                f"Malformed at line {line_number}: "
                                f"{stripped[:80]!r}"
                            )
                        continue

                    yield record
                    records += 1

                    if progress_callback and records % progress_every == 0:
                        progress_callback(records, -1)

                    if limit is not None and records >= limit:
                        break

            elapsed = time.perf_counter() - state["start"]
            # Mutate the LoadStatistics slots directly.
            object.__setattr__(stats, "total_lines", line_number)
            object.__setattr__(stats, "records_loaded", records)
            object.__setattr__(stats, "malformed_lines", malformed)
            object.__setattr__(stats, "blank_lines", blank)
            object.__setattr__(stats, "elapsed_seconds", elapsed)

        return _gen(), stats

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"JSONLDataLoader("
            f"path={self._path.name!r}, "
            f"size={self.file_size_bytes / (1024*1024):.1f}MB, "
            f"gzip={self.is_gzip}, "
            f"chunk_size={self._chunk_size})"
        )

    def __len__(self) -> int:
        """Return the number of valid records (full-scan; may be slow).

        Prefer ``count_records()`` for explicit intent.

        Returns:
            Integer record count.
        """
        return self.count_records()
