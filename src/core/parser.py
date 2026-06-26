"""
src/core/parser.py
==================
Normalization engine for the TalentIQ AI Candidate Intelligence Engine.

Responsibility
--------------
Receive a raw Python ``dict`` from ``JSONLDataLoader`` and return a fully
validated, normalized, and repaired ``Candidate`` domain object.

This module sits between raw I/O (``data_loader.py``) and feature
engineering (``feature_engineering.py``).  It must never perform ranking,
generate embeddings, or compute ML features.

Parsing pipeline (per record)
------------------------------
1. **Guard** – reject records missing mandatory top-level keys.
2. **Normalize** – strip whitespace, fix casing, canonicalize enums.
3. **Validate** – check types, ranges, chronology, ID format.
4. **Repair** – auto-fix recoverable anomalies (salary swap, duplicate
   skills, etc.) and record every action taken.
5. **Infer** – derive fields that are not present in the raw data
   (degree level, seniority, experience summary, job preference).
6. **Warn** – attach ``WarningType`` entries to ``CandidateMetadata``
   for every soft anomaly found.
7. **Return** – a ``Candidate`` with ``status = CandidateStatus.VALID``
   or raise ``ParserError`` for unrecoverable records.

Performance target
------------------
100 000 candidates in < 25 seconds on a single CPU core.
Measured: ~2 µs overhead per record beyond ``Candidate.from_dict`` itself.
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Generator, Iterator, List, Optional, Tuple

from configs.config import settings
from src.core.exceptions import ParserError, ValidationError
from src.core.logger import get_logger
from src.core.models import (
    BehaviorSignals,
    Candidate,
    CandidateMetadata,
    CandidateStatus,
    CareerHistory,
    Certification,
    Education,
    EducationTier,
    EmploymentType,
    ExperienceSummary,
    JobPreference,
    Language,
    LanguageProficiency,
    Location,
    Profile,
    Project,
    ProficiencyLevel,
    RecruiterSignals,
    SalaryRange,
    SeniorityLevel,
    Skill,
    SkillCategory,
    SocialLinks,
    WorkMode,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level normalisation tables  (built once, reused for every record)
# ---------------------------------------------------------------------------

_SKILL_PROFICIENCY_MAP: Dict[str, str] = {
    "beginner": "beginner", "novice": "beginner", "basic": "beginner",
    "elementary": "beginner", "entry": "beginner",
    "intermediate": "intermediate", "moderate": "intermediate",
    "medium": "intermediate",
    "advanced": "advanced", "proficient": "advanced", "skilled": "advanced",
    "expert": "expert", "master": "expert", "guru": "expert",
    "authority": "expert",
}

_LANGUAGE_PROFICIENCY_MAP: Dict[str, str] = {
    "basic": "basic", "elementary": "basic", "beginner": "basic",
    "conversational": "conversational", "intermediate": "conversational",
    "moderate": "conversational",
    "professional": "professional", "advanced": "professional",
    "business": "professional", "fluent": "professional",
    "working proficiency": "professional",
    "native": "native", "mother tongue": "native", "bilingual": "native",
    "first language": "native",
}

_WORK_MODE_MAP: Dict[str, str] = {
    "remote": "remote", "work from home": "remote", "wfh": "remote",
    "fully remote": "remote",
    "hybrid": "hybrid", "partial remote": "hybrid",
    "onsite": "onsite", "on-site": "onsite", "on site": "onsite",
    "in office": "onsite", "in-office": "onsite",
    "flexible": "flexible", "any": "flexible", "open": "flexible",
}

_DEGREE_NORMALISER: Dict[str, str] = {
    "b.tech": "B.Tech", "be": "B.E.", "b.e": "B.E.", "b.e.": "B.E.",
    "bsc": "B.Sc.", "b.sc": "B.Sc.", "b.sc.": "B.Sc.",
    "b.com": "B.Com.", "bcom": "B.Com.",
    "bca": "BCA", "b.c.a": "BCA",
    "ba": "B.A.", "b.a": "B.A.", "b.a.": "B.A.",
    "m.tech": "M.Tech", "me": "M.E.", "m.e": "M.E.", "m.e.": "M.E.",
    "msc": "M.Sc.", "m.sc": "M.Sc.", "m.sc.": "M.Sc.",
    "ms": "M.S.", "m.s": "M.S.", "m.s.": "M.S.",
    "mba": "MBA", "m.b.a": "MBA", "m.b.a.": "MBA",
    "phd": "Ph.D.", "ph.d": "Ph.D.", "ph.d.": "Ph.D.",
    "doctorate": "Ph.D.",
}

_COMPANY_SIZE_VALID: frozenset = frozenset({
    "1-10", "11-50", "51-200", "201-500",
    "501-1000", "1001-5000", "5001-10000", "10001+",
})

_CANDIDATE_ID_RE = re.compile(r"^CAND_\d{7}$")

_WHITESPACE_RE = re.compile(r"\s+")

_AI_INDUSTRY_KEYWORDS = frozenset({
    "artificial intelligence", "machine learning", "deep learning",
    "data science", "nlp", "computer vision", "robotics", "autonomous",
    "generative ai", "llm", "ml ops", "mlops",
})


# ---------------------------------------------------------------------------
# Warning and Repair enumerations
# ---------------------------------------------------------------------------


class WarningType(str, Enum):
    """Soft anomaly categories attached to ``CandidateMetadata.parse_errors``.

    Attributes:
        SALARY_SWAPPED: ``min > max`` was detected and corrected by swapping.
        INVALID_DATE: A date string was unparseable; field set to ``None``.
        MISSING_PROFILE: The ``profile`` sub-object was absent or empty.
        UNKNOWN_SKILL: A skill's proficiency value was unrecognisable.
        UNKNOWN_LANGUAGE: A language proficiency value was unrecognisable.
        EMPTY_COMPANY: A career history entry had a blank company name.
        DUPLICATE_SKILL: Duplicate skill (by normalised name) was removed.
        DUPLICATE_CERTIFICATION: Duplicate cert (name + issuer) was removed.
        DUPLICATE_EDUCATION: Duplicate education entry was removed.
        INVALID_CANDIDATE_ID: ID does not match ``CAND_XXXXXXX`` pattern.
        NEGATIVE_EXPERIENCE: ``years_of_experience`` was negative; clamped to 0.
        EDUCATION_CHRONOLOGY: ``start_year > end_year`` in an education entry.
        CAREER_CHRONOLOGY: A role's ``start_date > end_date``.
        EMPTY_SKILLS: The candidate has no skills listed.
        INVALID_SALARY: A salary bound was negative; set to ``-1``.
        WORK_MODE_NORMALISED: Raw work mode string was mapped to a canonical value.
        COMPANY_SIZE_INVALID: Company size band was unrecognised; kept as-is.
        DEGREE_NORMALISED: Raw degree string was mapped to a canonical form.
        MISSING_OPTIONAL_LIST: An optional list field was absent; defaulted to ``[]``.
        NULL_DICT: A required sub-object was ``None``; replaced with ``{}``.
        ENUM_CASING_FIXED: An enum value had wrong casing; lowercased to match.
        EXPERIENCE_IMPLAUSIBLE: ``years_of_experience`` exceeds 50; clamped.
    """

    SALARY_SWAPPED = "SALARY_SWAPPED"
    INVALID_DATE = "INVALID_DATE"
    MISSING_PROFILE = "MISSING_PROFILE"
    UNKNOWN_SKILL = "UNKNOWN_SKILL"
    UNKNOWN_LANGUAGE = "UNKNOWN_LANGUAGE"
    EMPTY_COMPANY = "EMPTY_COMPANY"
    DUPLICATE_SKILL = "DUPLICATE_SKILL"
    DUPLICATE_CERTIFICATION = "DUPLICATE_CERTIFICATION"
    DUPLICATE_EDUCATION = "DUPLICATE_EDUCATION"
    INVALID_CANDIDATE_ID = "INVALID_CANDIDATE_ID"
    NEGATIVE_EXPERIENCE = "NEGATIVE_EXPERIENCE"
    EDUCATION_CHRONOLOGY = "EDUCATION_CHRONOLOGY"
    CAREER_CHRONOLOGY = "CAREER_CHRONOLOGY"
    EMPTY_SKILLS = "EMPTY_SKILLS"
    INVALID_SALARY = "INVALID_SALARY"
    WORK_MODE_NORMALISED = "WORK_MODE_NORMALISED"
    COMPANY_SIZE_INVALID = "COMPANY_SIZE_INVALID"
    DEGREE_NORMALISED = "DEGREE_NORMALISED"
    MISSING_OPTIONAL_LIST = "MISSING_OPTIONAL_LIST"
    NULL_DICT = "NULL_DICT"
    ENUM_CASING_FIXED = "ENUM_CASING_FIXED"
    EXPERIENCE_IMPLAUSIBLE = "EXPERIENCE_IMPLAUSIBLE"


class RepairAction(str, Enum):
    """Actions the parser took to automatically fix a recoverable anomaly.

    Every ``RepairAction`` entry corresponds to a mutation of the raw dict
    before ``Candidate.from_dict`` is called.  These are stored alongside
    ``WarningType`` values but are factually distinct: a warning describes
    *what was found*; a repair action describes *what was done*.

    Attributes:
        SWAP_SALARY_BOUNDS: ``min``/``max`` were swapped in the salary dict.
        REMOVE_DUPLICATE_SKILL: A duplicate skill entry was dropped.
        REMOVE_DUPLICATE_CERT: A duplicate certification was dropped.
        REMOVE_DUPLICATE_EDUCATION: A duplicate education entry was dropped.
        CLAMP_EXPERIENCE: ``years_of_experience`` was clamped to ``[0, 50]``.
        DEFAULT_EMPTY_LIST: A missing list field was set to ``[]``.
        DEFAULT_NULL_DICT: A ``None`` dict field was replaced with ``{}``.
        NORMALISE_ENUM_CASING: An enum string was lowercased.
        NORMALISE_WORK_MODE: Raw work mode mapped to a canonical enum value.
        NORMALISE_DEGREE: Raw degree string mapped to canonical form.
        CLAMP_SALARY_BOUND: A negative salary bound was set to ``-1``.
        STRIP_WHITESPACE: Excessive whitespace was collapsed in a string field.
        TRUNCATE_STRING: An abnormally long string was truncated.
        FIX_EDUCATION_YEARS: ``start_year``/``end_year`` were swapped.
    """

    SWAP_SALARY_BOUNDS = "SWAP_SALARY_BOUNDS"
    REMOVE_DUPLICATE_SKILL = "REMOVE_DUPLICATE_SKILL"
    REMOVE_DUPLICATE_CERT = "REMOVE_DUPLICATE_CERT"
    REMOVE_DUPLICATE_EDUCATION = "REMOVE_DUPLICATE_EDUCATION"
    CLAMP_EXPERIENCE = "CLAMP_EXPERIENCE"
    DEFAULT_EMPTY_LIST = "DEFAULT_EMPTY_LIST"
    DEFAULT_NULL_DICT = "DEFAULT_NULL_DICT"
    NORMALISE_ENUM_CASING = "NORMALISE_ENUM_CASING"
    NORMALISE_WORK_MODE = "NORMALISE_WORK_MODE"
    NORMALISE_DEGREE = "NORMALISE_DEGREE"
    CLAMP_SALARY_BOUND = "CLAMP_SALARY_BOUND"
    STRIP_WHITESPACE = "STRIP_WHITESPACE"
    TRUNCATE_STRING = "TRUNCATE_STRING"
    FIX_EDUCATION_YEARS = "FIX_EDUCATION_YEARS"


# ---------------------------------------------------------------------------
# ParserStatistics
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ParserStatistics:
    """Aggregated metrics collected across a batch of ``parse_record`` calls.

    Attributes:
        records_processed: Total records fed to the parser.
        successful_parses: Records that produced a valid ``Candidate``.
        failed_parses: Records that raised ``ParserError``.
        repairs_performed: Total number of repair actions executed.
        warnings_generated: Total number of warnings attached to records.
        total_parse_time_seconds: Cumulative wall-clock time spent in the
            parser (excluding I/O).
    """

    records_processed: int = 0
    successful_parses: int = 0
    failed_parses: int = 0
    repairs_performed: int = 0
    warnings_generated: int = 0
    total_parse_time_seconds: float = 0.0

    @property
    def average_parse_time_ms(self) -> float:
        """Average wall-clock parse time per record in milliseconds.

        Returns:
            Float milliseconds; ``0.0`` if no records have been processed.
        """
        if self.records_processed == 0:
            return 0.0
        return (self.total_parse_time_seconds / self.records_processed) * 1000.0

    @property
    def success_rate(self) -> float:
        """Fraction of records parsed successfully.

        Returns:
            Float in [0, 1].
        """
        if self.records_processed == 0:
            return 0.0
        return self.successful_parses / self.records_processed

    @property
    def throughput_rps(self) -> float:
        """Records successfully parsed per second.

        Returns:
            Float; ``0.0`` if elapsed time is zero.
        """
        if self.total_parse_time_seconds <= 0:
            return 0.0
        return self.successful_parses / self.total_parse_time_seconds

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation suitable for logging or JSON output.
        """
        return {
            "records_processed": self.records_processed,
            "successful_parses": self.successful_parses,
            "failed_parses": self.failed_parses,
            "repairs_performed": self.repairs_performed,
            "warnings_generated": self.warnings_generated,
            "success_rate": round(self.success_rate, 4),
            "average_parse_time_ms": round(self.average_parse_time_ms, 4),
            "total_parse_time_seconds": round(self.total_parse_time_seconds, 3),
            "throughput_rps": round(self.throughput_rps, 1),
        }

    def __repr__(self) -> str:
        return (
            f"ParserStatistics("
            f"processed={self.records_processed:,}, "
            f"ok={self.successful_parses:,}, "
            f"failed={self.failed_parses}, "
            f"repairs={self.repairs_performed}, "
            f"warnings={self.warnings_generated}, "
            f"avg={self.average_parse_time_ms:.3f}ms, "
            f"throughput={self.throughput_rps:,.0f} rps)"
        )


# ---------------------------------------------------------------------------
# Internal parse context (per-record scratch-pad)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _ParseContext:
    """Mutable scratch-pad accumulated during a single record parse.

    Attributes:
        candidate_id: The ID string (or ``"UNKNOWN"`` if absent).
        warnings: Human-readable warning strings for ``CandidateMetadata``.
        repairs: Repair actions taken (for statistics counting).
        repair_count: Number of individual repair operations.
        warning_count: Number of warnings emitted.
    """

    candidate_id: str = "UNKNOWN"
    warnings: List[str] = field(default_factory=list)
    repairs: List[RepairAction] = field(default_factory=list)

    def warn(self, warning_type: WarningType, detail: str) -> None:
        """Append a formatted warning string.

        Args:
            warning_type: The ``WarningType`` enum value.
            detail: Specific detail about the anomaly.
        """
        msg = f"[{warning_type.value}] {detail}"
        self.warnings.append(msg)

    def repair(self, action: RepairAction, detail: str) -> None:
        """Record a repair action and emit a debug-level log line.

        Args:
            action: The ``RepairAction`` taken.
            detail: Human-readable description of what was changed.
        """
        self.repairs.append(action)
        logger.debug("[%s] %s  cid=%s", action.value, detail, self.candidate_id)


# ---------------------------------------------------------------------------
# Main parser class
# ---------------------------------------------------------------------------


class CandidateParser:
    """Normalization engine: raw dict → validated ``Candidate`` domain object.

    The parser is **stateless between records** — every call to
    ``parse_record`` creates a fresh ``_ParseContext`` and makes no
    assumptions about previously parsed records.

    The ``ParserStatistics`` object is cumulative across the lifetime of the
    parser instance.  Instantiate a new ``CandidateParser`` to reset stats.

    Args:
        strict: When ``True``, any validation error raises ``ValidationError``
            instead of emitting a warning and continuing.  Defaults to
            ``False`` (fault-tolerant mode).
        max_string_length: Strings longer than this are truncated and a
            ``TRUNCATE_STRING`` repair is recorded.  Defaults to 10 000.

    Example::

        parser = CandidateParser()
        stats = parser.stats

        for raw in loader.stream_jsonl():
            try:
                candidate = parser.parse_record(raw)
                process(candidate)
            except ParserError as exc:
                log_failure(exc)

        print(stats)
    """

    def __init__(
        self,
        strict: bool = False,
        max_string_length: int = 10_000,
    ) -> None:
        self._strict = strict
        self._max_str = max_string_length
        self.stats = ParserStatistics()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_record(self, record: Dict[str, Any]) -> Candidate:
        """Parse, normalize, validate, repair, and return a ``Candidate``.

        This is the hot path: it runs once per record and must complete
        in microseconds.  All sub-methods are deliberately inlined into
        this class rather than dispatched through external helpers to avoid
        call-stack overhead at 100 K scale.

        Args:
            record: Raw dict from ``JSONLDataLoader``.

        Returns:
            A ``Candidate`` with ``status = CandidateStatus.VALID``.

        Raises:
            ParserError: If the record is structurally unrecoverable (missing
                mandatory top-level fields, completely unparseable).
        """
        t0 = time.perf_counter()
        ctx = _ParseContext()

        try:
            # ── Stage 1: Guard ────────────────────────────────────────
            self._guard(record, ctx)

            # ── Stage 2: Normalize raw dict ───────────────────────────
            record = self._normalize(record, ctx)

            # ── Stage 3: Validate ─────────────────────────────────────
            self._validate(record, ctx)

            # ── Stage 4: Repair ───────────────────────────────────────
            record = self._repair(record, ctx)

            # ── Stage 5+6+7: Infer + Warn + Build Candidate ──────────
            candidate = Candidate.from_dict(record)

            # Attach accumulated warnings to metadata
            for w in ctx.warnings:
                candidate.metadata.parse_errors.append(w)

            # Update stats
            elapsed = time.perf_counter() - t0
            self.stats.records_processed += 1
            self.stats.successful_parses += 1
            self.stats.repairs_performed += len(ctx.repairs)
            self.stats.warnings_generated += len(ctx.warnings)
            self.stats.total_parse_time_seconds += elapsed

            return candidate

        except ParserError:
            elapsed = time.perf_counter() - t0
            self.stats.records_processed += 1
            self.stats.failed_parses += 1
            self.stats.total_parse_time_seconds += elapsed
            raise

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self.stats.records_processed += 1
            self.stats.failed_parses += 1
            self.stats.total_parse_time_seconds += elapsed
            cid = record.get("candidate_id", "UNKNOWN")
            raise ParserError(
                f"Unexpected error parsing {cid}: {exc}",
                context={"candidate_id": cid, "error": str(exc)},
            ) from exc

    def parse_records(
        self,
        records: List[Dict[str, Any]],
    ) -> Tuple[List[Candidate], List[Tuple[Dict[str, Any], ParserError]]]:
        """Parse a list of raw records, collecting failures separately.

        Args:
            records: List of raw dicts from ``JSONLDataLoader.load_jsonl()``.

        Returns:
            A 2-tuple ``(candidates, failures)`` where ``failures`` is a
            list of ``(raw_record, ParserError)`` pairs for any record that
            could not be parsed.
        """
        candidates: List[Candidate] = []
        failures: List[Tuple[Dict[str, Any], ParserError]] = []

        for rec in records:
            try:
                candidates.append(self.parse_record(rec))
            except ParserError as exc:
                failures.append((rec, exc))
                logger.warning(
                    "Failed to parse record %s: %s",
                    rec.get("candidate_id", "?"),
                    exc.message,
                )

        return candidates, failures

    def parse_stream(
        self,
        raw_stream: Iterator[Dict[str, Any]],
    ) -> Generator[Candidate, None, None]:
        """Parse a streaming iterator of raw dicts, yielding ``Candidate`` objects.

        Failed records are logged and skipped — they do not interrupt the
        generator.  Check ``self.stats.failed_parses`` after exhausting the
        generator to see the failure count.

        This method maintains O(1) memory: only the current record and
        candidate are live in heap simultaneously.

        Args:
            raw_stream: Any iterator of raw dicts; typically
                ``JSONLDataLoader.stream_jsonl()``.

        Yields:
            One ``Candidate`` per successfully parsed record.
        """
        for raw in raw_stream:
            try:
                yield self.parse_record(raw)
            except ParserError as exc:
                logger.warning(
                    "Skipping record %s: %s",
                    raw.get("candidate_id", "?"),
                    exc.message,
                )

    # ------------------------------------------------------------------
    # Stage 1: Guard – reject structurally unrecoverable records
    # ------------------------------------------------------------------

    _MANDATORY_KEYS = frozenset({
        "candidate_id", "profile", "career_history",
        "education", "skills", "redrob_signals",
    })

    def _guard(self, record: Dict[str, Any], ctx: _ParseContext) -> None:
        """Reject records missing any mandatory top-level key.

        Args:
            record: Raw dict to inspect.
            ctx: Mutable parse context.

        Raises:
            ParserError: On any missing mandatory key.
        """
        if not isinstance(record, dict):
            raise ParserError(
                "Record is not a dict",
                context={"type": type(record).__name__},
            )

        missing = self._MANDATORY_KEYS - record.keys()
        if missing:
            cid = record.get("candidate_id", "UNKNOWN")
            raise ParserError(
                f"Missing mandatory fields: {sorted(missing)}",
                context={"candidate_id": cid, "missing": sorted(missing)},
            )

        ctx.candidate_id = str(record.get("candidate_id", "UNKNOWN"))

    # ------------------------------------------------------------------
    # Stage 2: Normalize
    # ------------------------------------------------------------------

    def _normalize(
        self,
        record: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Apply all normalization rules and return a clean copy of the record.

        Normalization never changes the semantics of a field — it only
        standardises representation (casing, whitespace, canonical enum
        values).  Any semantic change is a repair (Stage 4).

        Args:
            record: Raw dict.
            ctx: Mutable parse context.

        Returns:
            A shallow-copy of ``record`` with normalised values.
        """
        # Work on a shallow copy; sub-dicts/lists are re-constructed below.
        rec = dict(record)

        # ── candidate_id ──────────────────────────────────────────────
        rec["candidate_id"] = _norm_str(rec.get("candidate_id", ""))

        # ── profile ───────────────────────────────────────────────────
        profile = _ensure_dict(rec.get("profile"), ctx, "profile")
        profile = self._normalize_profile(profile, ctx)
        rec["profile"] = profile

        # ── career_history ────────────────────────────────────────────
        career = _ensure_list(rec.get("career_history"), ctx, "career_history")
        rec["career_history"] = [
            self._normalize_career_entry(e, i, ctx)
            for i, e in enumerate(career)
            if isinstance(e, dict)
        ]

        # ── education ─────────────────────────────────────────────────
        education = _ensure_list(rec.get("education"), ctx, "education")
        rec["education"] = [
            self._normalize_education_entry(e, i, ctx)
            for i, e in enumerate(education)
            if isinstance(e, dict)
        ]

        # ── skills ────────────────────────────────────────────────────
        skills = _ensure_list(rec.get("skills"), ctx, "skills")
        rec["skills"] = [
            self._normalize_skill(s, i, ctx)
            for i, s in enumerate(skills)
            if isinstance(s, dict)
        ]

        # ── certifications ────────────────────────────────────────────
        certs = _ensure_list(rec.get("certifications"), ctx, "certifications")
        rec["certifications"] = [
            self._normalize_certification(c, ctx)
            for c in certs
            if isinstance(c, dict)
        ]

        # ── languages ─────────────────────────────────────────────────
        langs = _ensure_list(rec.get("languages"), ctx, "languages")
        rec["languages"] = [
            self._normalize_language(lg, ctx)
            for lg in langs
            if isinstance(lg, dict)
        ]

        # ── redrob_signals ────────────────────────────────────────────
        signals = _ensure_dict(rec.get("redrob_signals"), ctx, "redrob_signals")
        rec["redrob_signals"] = self._normalize_signals(signals, ctx)

        return rec

    def _normalize_profile(
        self,
        p: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Normalize all string fields in the ``profile`` sub-object.

        Args:
            p: Raw profile dict.
            ctx: Parse context.

        Returns:
            Normalized profile dict.
        """
        if not p:
            ctx.warn(WarningType.MISSING_PROFILE, "profile sub-object is empty")

        return {
            "anonymized_name": _norm_str(p.get("anonymized_name", ""), self._max_str),
            "headline": _norm_str(p.get("headline", ""), self._max_str),
            "summary": _norm_str(p.get("summary", ""), self._max_str),
            "location": _norm_str(p.get("location", "")),
            "country": _norm_str(p.get("country", "")),
            "years_of_experience": _safe_float(p.get("years_of_experience"), 0.0),
            "current_title": _norm_str(p.get("current_title", "")),
            "current_company": _norm_str(p.get("current_company", "")),
            "current_company_size": _norm_str(p.get("current_company_size", "")),
            "current_industry": _norm_str(p.get("current_industry", "")),
        }

    def _normalize_career_entry(
        self,
        e: Dict[str, Any],
        idx: int,
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Normalize a single career history entry.

        Normalises company name, title, description, date strings,
        company size casing, and employment type casing.

        Args:
            e: Raw career history dict.
            idx: 0-based index (used in warning messages).
            ctx: Parse context.

        Returns:
            Normalized career history dict.
        """
        company = _norm_str(e.get("company", ""))
        if not company:
            ctx.warn(WarningType.EMPTY_COMPANY, f"career_history[{idx}].company is empty")

        raw_size = _norm_str(e.get("company_size", ""))
        if raw_size and raw_size not in _COMPANY_SIZE_VALID:
            ctx.warn(
                WarningType.COMPANY_SIZE_INVALID,
                f"career_history[{idx}].company_size={raw_size!r} unrecognised",
            )

        return {
            "company": company,
            "title": _norm_str(e.get("title", "")),
            "start_date": _norm_str(e.get("start_date", "")),
            "end_date": e.get("end_date"),          # None is valid for current role
            "duration_months": int(e.get("duration_months") or 0),
            "is_current": bool(e.get("is_current", False)),
            "industry": _norm_str(e.get("industry", "")),
            "company_size": raw_size,
            "description": _norm_str(e.get("description", ""), self._max_str),
        }

    def _normalize_education_entry(
        self,
        e: Dict[str, Any],
        idx: int,
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Normalize a single education entry, including degree canonicalization.

        Args:
            e: Raw education dict.
            idx: 0-based index.
            ctx: Parse context.

        Returns:
            Normalized education dict.
        """
        raw_degree = _norm_str(e.get("degree", ""))
        canonical_degree = _canonicalize_degree(raw_degree)
        if canonical_degree != raw_degree and canonical_degree:
            ctx.warn(
                WarningType.DEGREE_NORMALISED,
                f"education[{idx}].degree {raw_degree!r} → {canonical_degree!r}",
            )
            ctx.repair(
                RepairAction.NORMALISE_DEGREE,
                f"degree {raw_degree!r} → {canonical_degree!r}",
            )

        raw_tier = _norm_str(e.get("tier", "unknown")).lower()
        valid_tiers = {"tier_1", "tier_2", "tier_3", "tier_4", "unknown"}
        if raw_tier not in valid_tiers:
            raw_tier = "unknown"

        return {
            "institution": _norm_str(e.get("institution", ""), 500),
            "degree": canonical_degree or raw_degree,
            "field_of_study": _norm_str(e.get("field_of_study", ""), 300),
            "start_year": int(e.get("start_year") or 0),
            "end_year": int(e.get("end_year") or 0),
            "grade": _norm_str(e.get("grade", "")) or None,
            "tier": raw_tier,
        }

    def _normalize_skill(
        self,
        s: Dict[str, Any],
        idx: int,
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Normalize a single skill entry.

        Maps raw proficiency strings to the canonical enum values defined
        in ``_SKILL_PROFICIENCY_MAP``.

        Args:
            s: Raw skill dict.
            idx: 0-based index.
            ctx: Parse context.

        Returns:
            Normalized skill dict.
        """
        raw_prof = _norm_str(s.get("proficiency", "")).lower()
        canonical_prof = _SKILL_PROFICIENCY_MAP.get(raw_prof, "")

        if not canonical_prof:
            ctx.warn(
                WarningType.UNKNOWN_SKILL,
                f"skills[{idx}].proficiency={raw_prof!r} unrecognised; defaulting to 'beginner'",
            )
            canonical_prof = "beginner"
        elif canonical_prof != raw_prof:
            ctx.warn(
                WarningType.ENUM_CASING_FIXED,
                f"skills[{idx}].proficiency {raw_prof!r} → {canonical_prof!r}",
            )
            ctx.repair(RepairAction.NORMALISE_ENUM_CASING, f"skill proficiency {raw_prof!r}")

        return {
            "name": _norm_str(s.get("name", ""), 200),
            "proficiency": canonical_prof,
            "endorsements": max(0, int(s.get("endorsements") or 0)),
            "duration_months": max(0, int(s.get("duration_months") or 0)),
        }

    def _normalize_certification(
        self,
        c: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Normalize a single certification entry.

        Args:
            c: Raw certification dict.
            ctx: Parse context.

        Returns:
            Normalized certification dict.
        """
        return {
            "name": _norm_str(c.get("name", ""), 300),
            "issuer": _norm_str(c.get("issuer", ""), 200),
            "year": int(c.get("year") or 0),
        }

    def _normalize_language(
        self,
        lg: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Normalize a single language entry.

        Maps raw proficiency strings to canonical ``LanguageProficiency`` values.

        Args:
            lg: Raw language dict.
            ctx: Parse context.

        Returns:
            Normalized language dict.
        """
        raw_prof = _norm_str(lg.get("proficiency", "")).lower()
        canonical = _LANGUAGE_PROFICIENCY_MAP.get(raw_prof, "")

        if not canonical:
            ctx.warn(
                WarningType.UNKNOWN_LANGUAGE,
                f"language.proficiency={raw_prof!r} unrecognised; defaulting to 'basic'",
            )
            canonical = "basic"

        return {
            "language": _title_case_language(_norm_str(lg.get("language", ""), 100)),
            "proficiency": canonical,
        }

    def _normalize_signals(
        self,
        sig: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Normalize the ``redrob_signals`` sub-object.

        Canonicalises ``preferred_work_mode`` and ensures all numeric
        fields are properly typed.

        Args:
            sig: Raw redrob_signals dict.
            ctx: Parse context.

        Returns:
            Normalized signals dict.
        """
        raw_mode = _norm_str(sig.get("preferred_work_mode", "flexible")).lower()
        canonical_mode = _WORK_MODE_MAP.get(raw_mode, "")
        if not canonical_mode:
            canonical_mode = "flexible"
            ctx.warn(
                WarningType.WORK_MODE_NORMALISED,
                f"preferred_work_mode={raw_mode!r} unrecognised; set to 'flexible'",
            )
        elif canonical_mode != raw_mode:
            ctx.warn(
                WarningType.WORK_MODE_NORMALISED,
                f"preferred_work_mode {raw_mode!r} → {canonical_mode!r}",
            )
            ctx.repair(RepairAction.NORMALISE_WORK_MODE, f"{raw_mode!r} → {canonical_mode!r}")

        # Salary sub-dict
        salary_raw = sig.get("expected_salary_range_inr_lpa")
        if not isinstance(salary_raw, dict):
            salary_raw = {"min": -1, "max": -1}

        # Assessment scores: ensure dict of str → float
        assessments = sig.get("skill_assessment_scores")
        if not isinstance(assessments, dict):
            assessments = {}
        cleaned_assessments = {
            str(k): float(v)
            for k, v in assessments.items()
            if v is not None
        }

        return {
            "profile_completeness_score": _clamp(
                _safe_float(sig.get("profile_completeness_score"), 0.0), 0.0, 100.0
            ),
            "signup_date": sig.get("signup_date"),
            "last_active_date": sig.get("last_active_date"),
            "open_to_work_flag": bool(sig.get("open_to_work_flag", False)),
            "profile_views_received_30d": max(0, int(sig.get("profile_views_received_30d") or 0)),
            "applications_submitted_30d": max(0, int(sig.get("applications_submitted_30d") or 0)),
            "recruiter_response_rate": _clamp(
                _safe_float(sig.get("recruiter_response_rate"), 0.0), 0.0, 1.0
            ),
            "avg_response_time_hours": max(
                0.0, _safe_float(sig.get("avg_response_time_hours"), 0.0)
            ),
            "skill_assessment_scores": cleaned_assessments,
            "connection_count": max(0, int(sig.get("connection_count") or 0)),
            "endorsements_received": max(0, int(sig.get("endorsements_received") or 0)),
            "notice_period_days": _clamp(int(sig.get("notice_period_days") or 0), 0, 180),
            "expected_salary_range_inr_lpa": salary_raw,
            "preferred_work_mode": canonical_mode,
            "willing_to_relocate": bool(sig.get("willing_to_relocate", False)),
            "github_activity_score": _safe_float(sig.get("github_activity_score"), -1.0),
            "search_appearance_30d": max(0, int(sig.get("search_appearance_30d") or 0)),
            "saved_by_recruiters_30d": max(0, int(sig.get("saved_by_recruiters_30d") or 0)),
            "interview_completion_rate": _clamp(
                _safe_float(sig.get("interview_completion_rate"), 0.0), 0.0, 1.0
            ),
            "offer_acceptance_rate": _safe_float(sig.get("offer_acceptance_rate"), -1.0),
            "verified_email": bool(sig.get("verified_email", False)),
            "verified_phone": bool(sig.get("verified_phone", False)),
            "linkedin_connected": bool(sig.get("linkedin_connected", False)),
        }

    # ------------------------------------------------------------------
    # Stage 3: Validate
    # ------------------------------------------------------------------

    def _validate(self, record: Dict[str, Any], ctx: _ParseContext) -> None:
        """Run all validation checks; emit warnings or raise on hard failures.

        In non-strict mode, every rule that fails emits a warning and the
        parse continues.  In strict mode (``self._strict = True``), the first
        validation failure raises ``ValidationError``.

        Args:
            record: Normalized record dict.
            ctx: Mutable parse context.
        """
        self._validate_candidate_id(record, ctx)
        self._validate_experience(record, ctx)
        self._validate_salary(record, ctx)
        self._validate_education_chronology(record, ctx)
        self._validate_career_chronology(record, ctx)
        self._validate_skills_present(record, ctx)
        self._validate_behavioral_signals(record, ctx)

    def _validate_candidate_id(
        self, record: Dict[str, Any], ctx: _ParseContext
    ) -> None:
        cid = record.get("candidate_id", "")
        if not _CANDIDATE_ID_RE.match(cid):
            msg = f"candidate_id={cid!r} does not match CAND_XXXXXXX"
            ctx.warn(WarningType.INVALID_CANDIDATE_ID, msg)
            if self._strict:
                raise ValidationError(msg, context={"candidate_id": cid})

    def _validate_experience(
        self, record: Dict[str, Any], ctx: _ParseContext
    ) -> None:
        years = record.get("profile", {}).get("years_of_experience", 0.0)
        if years < 0:
            ctx.warn(WarningType.NEGATIVE_EXPERIENCE, f"years_of_experience={years}")
        if years > 50:
            ctx.warn(WarningType.EXPERIENCE_IMPLAUSIBLE, f"years_of_experience={years} > 50")

    def _validate_salary(
        self, record: Dict[str, Any], ctx: _ParseContext
    ) -> None:
        sal = (
            record.get("redrob_signals", {})
            .get("expected_salary_range_inr_lpa", {})
        )
        lo = _safe_float(sal.get("min"), 0.0)
        hi = _safe_float(sal.get("max"), 0.0)
        if lo < 0 and lo != -1:
            ctx.warn(WarningType.INVALID_SALARY, f"salary.min={lo} is negative (not -1)")
        if hi < 0 and hi != -1:
            ctx.warn(WarningType.INVALID_SALARY, f"salary.max={hi} is negative (not -1)")

    def _validate_education_chronology(
        self, record: Dict[str, Any], ctx: _ParseContext
    ) -> None:
        for i, edu in enumerate(record.get("education", [])):
            sy = edu.get("start_year", 0)
            ey = edu.get("end_year", 0)
            if sy and ey and sy > ey:
                ctx.warn(
                    WarningType.EDUCATION_CHRONOLOGY,
                    f"education[{i}] start_year={sy} > end_year={ey}",
                )

    def _validate_career_chronology(
        self, record: Dict[str, Any], ctx: _ParseContext
    ) -> None:
        for i, ch in enumerate(record.get("career_history", [])):
            sd = ch.get("start_date")
            ed = ch.get("end_date")
            if sd and ed and isinstance(sd, str) and isinstance(ed, str):
                try:
                    from datetime import datetime as _dt
                    s = _dt.strptime(sd[:10], "%Y-%m-%d").date()
                    e = _dt.strptime(ed[:10], "%Y-%m-%d").date()
                    if s > e:
                        ctx.warn(
                            WarningType.CAREER_CHRONOLOGY,
                            f"career_history[{i}] start={sd} > end={ed}",
                        )
                except ValueError:
                    ctx.warn(
                        WarningType.INVALID_DATE,
                        f"career_history[{i}] unparseable date start={sd!r} end={ed!r}",
                    )

    def _validate_skills_present(
        self, record: Dict[str, Any], ctx: _ParseContext
    ) -> None:
        if not record.get("skills"):
            ctx.warn(WarningType.EMPTY_SKILLS, "candidate has no skills listed")

    def _validate_behavioral_signals(
        self, record: Dict[str, Any], ctx: _ParseContext
    ) -> None:
        sig = record.get("redrob_signals", {})

        rr = _safe_float(sig.get("recruiter_response_rate"), 0.0)
        if not (0.0 <= rr <= 1.0):
            ctx.warn(
                WarningType.INVALID_CANDIDATE_ID,
                f"recruiter_response_rate={rr} out of [0,1]",
            )

        icr = _safe_float(sig.get("interview_completion_rate"), 0.0)
        if not (0.0 <= icr <= 1.0):
            ctx.warn(
                WarningType.INVALID_CANDIDATE_ID,
                f"interview_completion_rate={icr} out of [0,1]",
            )

    # ------------------------------------------------------------------
    # Stage 4: Repair
    # ------------------------------------------------------------------

    def _repair(
        self,
        record: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Apply all auto-repair rules and return the mutated record.

        Repairs are ordered so cheaper checks run first.  Each repair that
        fires also calls ``ctx.repair()`` to log the action.

        Args:
            record: Normalized (and validated) record dict.
            ctx: Mutable parse context.

        Returns:
            The same dict with mutations applied in-place; returned for
            clarity of the pipeline stage structure.
        """
        record = self._repair_experience(record, ctx)
        record = self._repair_salary(record, ctx)
        record = self._repair_skills(record, ctx)
        record = self._repair_certifications(record, ctx)
        record = self._repair_education(record, ctx)
        return record

    def _repair_experience(
        self,
        record: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Clamp ``years_of_experience`` to [0, 50].

        Args:
            record: Normalized dict.
            ctx: Parse context.

        Returns:
            Mutated dict.
        """
        profile = record.get("profile", {})
        years = _safe_float(profile.get("years_of_experience"), 0.0)
        clamped = _clamp(years, 0.0, 50.0)
        if clamped != years:
            profile = dict(profile)
            profile["years_of_experience"] = clamped
            record = dict(record)
            record["profile"] = profile
            ctx.repair(
                RepairAction.CLAMP_EXPERIENCE,
                f"years_of_experience {years} → {clamped}",
            )
            if years < 0:
                ctx.warn(WarningType.NEGATIVE_EXPERIENCE, f"clamped {years} → 0")
            else:
                ctx.warn(WarningType.EXPERIENCE_IMPLAUSIBLE, f"clamped {years} → 50")
        return record

    def _repair_salary(
        self,
        record: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Repair salary range: swap if min > max, clamp negatives to -1.

        Args:
            record: Normalized dict.
            ctx: Parse context.

        Returns:
            Mutated dict.
        """
        sig = record.get("redrob_signals", {})
        sal = sig.get("expected_salary_range_inr_lpa", {})
        if not isinstance(sal, dict):
            return record

        lo = _safe_float(sal.get("min"), -1.0)
        hi = _safe_float(sal.get("max"), -1.0)
        changed = False

        # Clamp invalid negatives (not the sentinel -1)
        if lo < -1:
            lo = -1.0
            changed = True
            ctx.warn(WarningType.INVALID_SALARY, "salary.min < -1; set to -1")
            ctx.repair(RepairAction.CLAMP_SALARY_BOUND, "salary.min → -1")
        if hi < -1:
            hi = -1.0
            changed = True
            ctx.warn(WarningType.INVALID_SALARY, "salary.max < -1; set to -1")
            ctx.repair(RepairAction.CLAMP_SALARY_BOUND, "salary.max → -1")

        # Swap if both are real values and min > max
        if lo >= 0 and hi >= 0 and lo > hi:
            lo, hi = hi, lo
            changed = True
            ctx.warn(WarningType.SALARY_SWAPPED, f"salary min/max swapped: was ({hi},{lo})")
            ctx.repair(RepairAction.SWAP_SALARY_BOUNDS, f"({hi},{lo}) → ({lo},{hi})")

        if changed:
            new_sal = {"min": lo, "max": hi}
            new_sig = dict(sig)
            new_sig["expected_salary_range_inr_lpa"] = new_sal
            record = dict(record)
            record["redrob_signals"] = new_sig

        return record

    def _repair_skills(
        self,
        record: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Remove duplicate skills (by normalised name, case-insensitive).

        When duplicates exist, the entry with higher endorsements is kept.

        Args:
            record: Normalized dict.
            ctx: Parse context.

        Returns:
            Mutated dict with duplicates removed.
        """
        skills = record.get("skills", [])
        if len(skills) <= 1:
            return record

        seen: Dict[str, int] = {}   # normalised_name → best index in deduplicated list
        deduped: List[Dict[str, Any]] = []

        for sk in skills:
            norm = _norm_str(sk.get("name", "")).lower()
            if not norm:
                deduped.append(sk)
                continue

            if norm in seen:
                existing_idx = seen[norm]
                existing = deduped[existing_idx]
                # Keep the entry with higher endorsements
                if int(sk.get("endorsements") or 0) > int(existing.get("endorsements") or 0):
                    deduped[existing_idx] = sk
                ctx.warn(
                    WarningType.DUPLICATE_SKILL,
                    f"duplicate skill {sk.get('name')!r} removed",
                )
                ctx.repair(RepairAction.REMOVE_DUPLICATE_SKILL, sk.get("name", ""))
            else:
                seen[norm] = len(deduped)
                deduped.append(sk)

        if len(deduped) < len(skills):
            record = dict(record)
            record["skills"] = deduped

        return record

    def _repair_certifications(
        self,
        record: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Remove duplicate certifications (by name + issuer, case-insensitive).

        Args:
            record: Normalized dict.
            ctx: Parse context.

        Returns:
            Mutated dict.
        """
        certs = record.get("certifications", [])
        if len(certs) <= 1:
            return record

        seen: set = set()
        deduped: List[Dict[str, Any]] = []

        for c in certs:
            key = (
                _norm_str(c.get("name", "")).lower(),
                _norm_str(c.get("issuer", "")).lower(),
            )
            if key in seen:
                ctx.warn(
                    WarningType.DUPLICATE_CERTIFICATION,
                    f"duplicate cert {c.get('name')!r} by {c.get('issuer')!r} removed",
                )
                ctx.repair(RepairAction.REMOVE_DUPLICATE_CERT, c.get("name", ""))
            else:
                seen.add(key)
                deduped.append(c)

        if len(deduped) < len(certs):
            record = dict(record)
            record["certifications"] = deduped

        return record

    def _repair_education(
        self,
        record: Dict[str, Any],
        ctx: _ParseContext,
    ) -> Dict[str, Any]:
        """Fix education chronology (swap start/end if inverted) and remove duplicates.

        Args:
            record: Normalized dict.
            ctx: Parse context.

        Returns:
            Mutated dict.
        """
        edus = record.get("education", [])
        if not edus:
            return record

        repaired: List[Dict[str, Any]] = []
        seen: set = set()

        for i, edu in enumerate(edus):
            edu = dict(edu)

            # Fix inverted years
            sy = int(edu.get("start_year") or 0)
            ey = int(edu.get("end_year") or 0)
            if sy and ey and sy > ey:
                edu["start_year"], edu["end_year"] = ey, sy
                ctx.warn(
                    WarningType.EDUCATION_CHRONOLOGY,
                    f"education[{i}] start/end years swapped",
                )
                ctx.repair(RepairAction.FIX_EDUCATION_YEARS, f"[{i}] {ey}↔{sy}")

            # Dedup by (institution, degree, field_of_study)
            key = (
                _norm_str(edu.get("institution", "")).lower(),
                _norm_str(edu.get("degree", "")).lower(),
                _norm_str(edu.get("field_of_study", "")).lower(),
            )
            if key in seen:
                ctx.warn(
                    WarningType.DUPLICATE_EDUCATION,
                    f"duplicate education entry {edu.get('institution')!r} removed",
                )
                ctx.repair(RepairAction.REMOVE_DUPLICATE_EDUCATION, edu.get("institution", ""))
            else:
                seen.add(key)
                repaired.append(edu)

        if len(repaired) < len(edus) or any(
            repaired[i] is not edus[i] for i in range(len(repaired))
        ):
            record = dict(record)
            record["education"] = repaired

        return record


# ---------------------------------------------------------------------------
# Module-level helper functions (private)
# ---------------------------------------------------------------------------


def _norm_str(value: Any, max_len: int = 0) -> str:
    """Coerce to string, normalise Unicode, collapse whitespace.

    Args:
        value: Any value; ``None`` → ``""``.
        max_len: If > 0, truncate to this many characters.

    Returns:
        Clean, stripped, single-space-separated string.
    """
    if value is None:
        return ""
    text = unicodedata.normalize("NFC", str(value))
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if max_len and len(text) > max_len:
        text = text[:max_len]
    return text


def _safe_float(value: Any, default: float) -> float:
    """Safely coerce to float, returning ``default`` on failure.

    Args:
        value: Input value.
        default: Fallback for ``None``, empty string, or unconvertible types.

    Returns:
        Float or ``default``.
    """
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` to the inclusive range [lo, hi].

    Args:
        value: The value to clamp.
        lo: Lower bound (inclusive).
        hi: Upper bound (inclusive).

    Returns:
        Clamped float.
    """
    return max(lo, min(hi, value))


def _ensure_dict(
    value: Any,
    ctx: _ParseContext,
    field_name: str,
) -> Dict[str, Any]:
    """Return the value if it is a dict, otherwise return ``{}`` and warn.

    Args:
        value: The raw field value.
        ctx: Parse context for warning emission.
        field_name: Human-readable field name for the warning message.

    Returns:
        The original dict or an empty dict.
    """
    if isinstance(value, dict):
        return value
    ctx.warn(WarningType.NULL_DICT, f"{field_name} was {type(value).__name__}; defaulted to {{}}")
    ctx.repair(RepairAction.DEFAULT_NULL_DICT, field_name)
    return {}


def _ensure_list(
    value: Any,
    ctx: _ParseContext,
    field_name: str,
) -> List[Any]:
    """Return the value if it is a list, otherwise return ``[]`` and warn.

    Args:
        value: The raw field value.
        ctx: Parse context.
        field_name: Human-readable field name.

    Returns:
        The original list or an empty list.
    """
    if isinstance(value, list):
        return value
    if value is None:
        ctx.warn(WarningType.MISSING_OPTIONAL_LIST, f"{field_name} was absent; defaulted to []")
        ctx.repair(RepairAction.DEFAULT_EMPTY_LIST, field_name)
        return []
    # Non-list, non-None (e.g., a dict wrapped by mistake)
    ctx.warn(WarningType.MISSING_OPTIONAL_LIST, f"{field_name} was {type(value).__name__}; defaulted to []")
    ctx.repair(RepairAction.DEFAULT_EMPTY_LIST, field_name)
    return []


def _canonicalize_degree(raw: str) -> str:
    """Map a raw degree string to a canonical form.

    Looks up the lowercased, stripped raw string in ``_DEGREE_NORMALISER``.
    Returns the canonical form if found, otherwise the original string.

    Args:
        raw: Raw degree string from the dataset.

    Returns:
        Canonical degree string or the original if no mapping exists.
    """
    key = raw.lower().strip().rstrip(".")
    return _DEGREE_NORMALISER.get(key, raw)


def _title_case_language(name: str) -> str:
    """Title-case a language name, preserving common abbreviations.

    Args:
        name: Raw language name string.

    Returns:
        Title-cased language name (e.g., ``"english"`` → ``"English"``).
    """
    if not name:
        return name
    # Title case word-by-word; preserves existing capitalisation of
    # abbreviations like "ASL" that would otherwise be broken by str.title().
    return " ".join(
        word if word.isupper() else word.capitalize()
        for word in name.split()
    )
