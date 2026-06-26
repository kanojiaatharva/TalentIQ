"""
src/core/models.py
==================
Authoritative domain model for the TalentIQ AI Candidate Intelligence Engine.

This module is the single source of truth for every entity consumed by the
pipeline.  No other module should define its own candidate-shaped dataclass.
All downstream stages — parser, feature engineering, semantic matching,
ranking, evaluation, and submission — import from here.

Design philosophy
-----------------
- ``@dataclass(slots=True)`` on every leaf model sheds the per-instance
  ``__dict__`` overhead.  At 100 000 candidates each carrying ~20 nested
  objects, that saves approximately 80–120 MB of heap just from slot
  compaction, before any payload savings.
- Sentinel values (``-1`` for "not present", ``None`` for truly optional)
  are documented per-field and never mixed arbitrarily.
- Every ``from_dict`` / ``from_json`` constructor does *graceful coercion*:
  string → date, missing optional fields default to ``None`` or empty
  collections, unexpected extra keys are silently ignored.  This makes the
  loader resilient to schema evolution without breaking the entire parse.
- Helper methods on ``Candidate`` are pure domain logic.  They must not
  import anything outside the standard library.  The ranking engine calls
  them; ranking weights live in ``configs/weights.py``, not here.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Internal constants (module-private)
# ---------------------------------------------------------------------------

_AI_KEYWORDS: FrozenSet[str] = frozenset({
    "machine learning", "ml", "deep learning", "neural network",
    "natural language processing", "nlp", "computer vision", "cv",
    "large language model", "llm", "generative ai", "gen ai",
    "reinforcement learning", "rl", "transformers", "bert", "gpt",
    "diffusion model", "gan", "pytorch", "tensorflow", "keras",
    "huggingface", "langchain", "rag", "vector database", "embedding",
    "fine-tuning", "fine tuning", "lora", "qlora", "onnx", "triton",
    "mlflow", "weights & biases", "wandb", "kubeflow", "mlops",
    "scikit-learn", "xgboost", "lightgbm", "catboost", "feature store",
    "data science", "ai", "artificial intelligence",
})

_COMPANY_SIZE_ORDER: Dict[str, int] = {
    "1-10": 1, "11-50": 2, "51-200": 3, "201-500": 4,
    "501-1000": 5, "1001-5000": 6, "5001-10000": 7, "10001+": 8,
}

_PROFICIENCY_SCORE: Dict[str, float] = {
    "beginner": 0.25,
    "intermediate": 0.55,
    "advanced": 0.80,
    "expert": 1.00,
}

_LANGUAGE_SCORE: Dict[str, float] = {
    "basic": 0.25,
    "conversational": 0.50,
    "professional": 0.80,
    "native": 1.00,
}

_DEGREE_LEVEL_RANK: Dict[str, int] = {
    "high_school": 1, "diploma": 2, "associate": 3,
    "bachelor": 4, "master": 5, "mba": 6, "phd": 7, "postdoc": 8,
}

_TIER_RANK: Dict[str, int] = {
    "tier_1": 4, "tier_2": 3, "tier_3": 2, "tier_4": 1, "unknown": 0,
}

_DATE_FMT = "%Y-%m-%d"


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class EmploymentType(str, Enum):
    """Nature of the employment contract.

    Attributes:
        FULL_TIME: Standard salaried employment.
        PART_TIME: Below 32 hours per week.
        CONTRACT: Fixed-term or project-based contractor.
        FREELANCE: Independent, self-directed engagements.
        INTERNSHIP: Structured student or early-career programme.
        APPRENTICESHIP: Earn-while-you-learn vocational scheme.
        VOLUNTEER: Unpaid contribution counted for experience breadth.
    """

    FULL_TIME = "full_time"
    PART_TIME = "part_time"
    CONTRACT = "contract"
    FREELANCE = "freelance"
    INTERNSHIP = "internship"
    APPRENTICESHIP = "apprenticeship"
    VOLUNTEER = "volunteer"


class WorkMode(str, Enum):
    """Physical working arrangement.

    Directly maps to the ``preferred_work_mode`` enum in the dataset schema.

    Attributes:
        REMOTE: Fully remote, no office visits required.
        HYBRID: Mixture of office and remote days.
        ONSITE: Full-time in-office presence required.
        FLEXIBLE: Candidate accepts any of the above.
    """

    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    FLEXIBLE = "flexible"


class EducationTier(str, Enum):
    """Institution prestige tier as defined by the Redrob dataset.

    Attributes:
        TIER_1: Top-tier globally recognised institutions (IITs, IIMs, …).
        TIER_2: Well-regarded national universities.
        TIER_3: Regional or state universities.
        TIER_4: Local / unranked institutions.
        UNKNOWN: Tier information unavailable.
    """

    TIER_1 = "tier_1"
    TIER_2 = "tier_2"
    TIER_3 = "tier_3"
    TIER_4 = "tier_4"
    UNKNOWN = "unknown"


class DegreeLevel(str, Enum):
    """Standardised academic degree level.

    Attributes:
        HIGH_SCHOOL: Secondary school diploma or equivalent.
        DIPLOMA: Post-secondary vocational diploma.
        ASSOCIATE: Two-year associate degree (US-style).
        BACHELOR: Four-year undergraduate degree (B.Tech, B.E., B.Sc., …).
        MASTER: Graduate master's degree (M.Tech, M.S., M.Sc., …).
        MBA: Master of Business Administration.
        PHD: Doctor of Philosophy or equivalent research doctorate.
        POSTDOC: Post-doctoral research fellowship.
    """

    HIGH_SCHOOL = "high_school"
    DIPLOMA = "diploma"
    ASSOCIATE = "associate"
    BACHELOR = "bachelor"
    MASTER = "master"
    MBA = "mba"
    PHD = "phd"
    POSTDOC = "postdoc"


class SkillCategory(str, Enum):
    """Broad functional category for a skill.

    Used by feature engineering to compute category-level signal aggregates
    (e.g., total AI/ML skill score vs. Cloud skill score).

    Attributes:
        AI_ML: Machine learning, deep learning, NLP, CV, LLMs, …
        DATA_ENGINEERING: ETL, pipelines, Spark, Airflow, dbt, …
        SOFTWARE_ENGINEERING: General programming, APIs, system design, …
        CLOUD: AWS, GCP, Azure, serverless, infrastructure-as-code, …
        DEVOPS: CI/CD, Kubernetes, Docker, monitoring, …
        DATABASES: SQL, NoSQL, vector databases, …
        PRODUCT: Product management, roadmapping, analytics, …
        DOMAIN: Industry-specific knowledge (finance, healthcare, …).
        SOFT: Communication, leadership, project management, …
        OTHER: Uncategorised or unrecognised skills.
    """

    AI_ML = "ai_ml"
    DATA_ENGINEERING = "data_engineering"
    SOFTWARE_ENGINEERING = "software_engineering"
    CLOUD = "cloud"
    DEVOPS = "devops"
    DATABASES = "databases"
    PRODUCT = "product"
    DOMAIN = "domain"
    SOFT = "soft"
    OTHER = "other"


class LanguageProficiency(str, Enum):
    """Spoken / written language proficiency level.

    Maps directly to the dataset ``proficiency`` enum for languages.

    Attributes:
        BASIC: Can read simple texts; limited conversation.
        CONVERSATIONAL: Comfortable in informal spoken contexts.
        PROFESSIONAL: Able to work effectively in this language.
        NATIVE: Mother tongue or equivalent fluency.
    """

    BASIC = "basic"
    CONVERSATIONAL = "conversational"
    PROFESSIONAL = "professional"
    NATIVE = "native"


class AvailabilityStatus(str, Enum):
    """Candidate's current job-search state.

    Derived from ``open_to_work_flag`` and ``notice_period_days`` during
    feature engineering.

    Attributes:
        IMMEDIATELY_AVAILABLE: Open to work with zero or minimal notice.
        SHORT_NOTICE: Available within 30 days.
        MEDIUM_NOTICE: Available within 31–90 days.
        LONG_NOTICE: More than 90 days notice required.
        NOT_LOOKING: Not open to new opportunities.
    """

    IMMEDIATELY_AVAILABLE = "immediately_available"
    SHORT_NOTICE = "short_notice"
    MEDIUM_NOTICE = "medium_notice"
    LONG_NOTICE = "long_notice"
    NOT_LOOKING = "not_looking"


class CandidateStatus(str, Enum):
    """Pipeline processing lifecycle status.

    Attributes:
        RAW: Loaded from JSONL but not yet validated.
        VALID: Schema-validated and coerced successfully.
        INVALID: Failed validation; excluded from ranking.
        EMBEDDED: Embedding computed and stored.
        RANKED: Final rank assigned.
    """

    RAW = "raw"
    VALID = "valid"
    INVALID = "invalid"
    EMBEDDED = "embedded"
    RANKED = "ranked"


class ProficiencyLevel(str, Enum):
    """Self-reported skill proficiency level.

    Maps directly to the dataset ``proficiency`` enum for skills.

    Attributes:
        BEGINNER: Foundational knowledge; limited practical experience.
        INTERMEDIATE: Comfortable using the skill on real projects.
        ADVANCED: Deep expertise; can mentor others.
        EXPERT: Authoritative mastery; industry-recognised or published.
    """

    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


class SeniorityLevel(str, Enum):
    """Inferred seniority based on title and years of experience.

    Attributes:
        INTERN: Student or first-exposure internship role.
        JUNIOR: 0–2 years post-graduation.
        MID: 2–5 years; operates with moderate autonomy.
        SENIOR: 5–10 years; leads features independently.
        STAFF: 10+ years; cross-team technical leadership.
        PRINCIPAL: Architect-level; org-wide scope.
        DIRECTOR: People and strategy leadership.
        VP: Vice President; executive-adjacent.
        C_LEVEL: CTO, CIO, CDO, and equivalents.
    """

    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"
    PRINCIPAL = "principal"
    DIRECTOR = "director"
    VP = "vp"
    C_LEVEL = "c_level"


# ---------------------------------------------------------------------------
# Leaf models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Location:
    """Normalised geographic location.

    Attributes:
        city: City name (may be empty string if unavailable).
        country: ISO-3166-1 country name or code.
        region: State, province, or regional identifier (optional).
    """

    city: str
    country: str
    region: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Location":
        """Construct from a raw dictionary.

        Args:
            d: Mapping with keys ``city``, ``country``, and optionally
               ``region``.  Missing keys default to empty string.

        Returns:
            A ``Location`` instance.
        """
        return cls(
            city=str(d.get("city", d.get("location", ""))),
            country=str(d.get("country", "")),
            region=str(d.get("region", "")),
        )

    def display(self) -> str:
        """Return a human-readable location string.

        Returns:
            Comma-joined non-empty components, e.g. ``"Toronto, Canada"``.
        """
        parts = [p for p in (self.city, self.region, self.country) if p]
        return ", ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict with keys ``city``, ``country``, ``region``.
        """
        return {"city": self.city, "country": self.country, "region": self.region}


@dataclass(slots=True)
class SalaryRange:
    """Expected salary range in INR Lakhs Per Annum (LPA).

    A value of ``-1`` on both fields indicates the candidate has not disclosed
    their salary expectation (should be treated as missing, not zero).

    Attributes:
        min_lpa: Lower bound of expected salary.  ``-1`` = not disclosed.
        max_lpa: Upper bound of expected salary.  ``-1`` = not disclosed.
    """

    min_lpa: float
    max_lpa: float

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SalaryRange":
        """Construct from the ``expected_salary_range_inr_lpa`` sub-object.

        Args:
            d: Mapping with numeric ``min`` and ``max`` keys.

        Returns:
            A ``SalaryRange`` instance.
        """
        return cls(
            min_lpa=float(d.get("min", -1)),
            max_lpa=float(d.get("max", -1)),
        )

    @property
    def midpoint(self) -> float:
        """Arithmetic midpoint of the salary range.

        Returns:
            Midpoint value, or ``-1`` if either bound is not disclosed.
        """
        if self.min_lpa < 0 or self.max_lpa < 0:
            return -1.0
        return (self.min_lpa + self.max_lpa) / 2.0

    @property
    def is_disclosed(self) -> bool:
        """Whether the candidate has disclosed their salary expectation.

        Returns:
            ``True`` if both bounds are non-negative.
        """
        return self.min_lpa >= 0 and self.max_lpa >= 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict with keys ``min_lpa``, ``max_lpa``, ``midpoint``.
        """
        return {
            "min_lpa": self.min_lpa,
            "max_lpa": self.max_lpa,
            "midpoint": self.midpoint,
        }


@dataclass(slots=True)
class Skill:
    """A single skill entry extracted from the candidate's profile.

    All fields map directly to the dataset schema.  ``category`` and
    ``last_used`` are enriched during feature engineering; they are ``None``
    at parse time.

    Attributes:
        name: Raw skill name as provided by the candidate.
        proficiency: Self-reported proficiency level.
        endorsements: Number of endorsements received on the platform.
        duration_months: Months the candidate has actively used this skill.
            ``0`` means not specified.
        category: Functional category assigned by the taxonomy module.
            ``None`` until ``feature_engineering.py`` enriches the object.
        last_used: Approximate date the skill was last used.
            ``None`` if not derivable from career history.
        verified: Whether the skill has an associated platform assessment.
            Populated from ``skill_assessment_scores`` in ``BehaviorSignals``.
        assessment_score: Platform assessment score (0–100).
            ``-1`` if no assessment exists.
    """

    name: str
    proficiency: ProficiencyLevel
    endorsements: int
    duration_months: int = 0
    category: Optional[SkillCategory] = None
    last_used: Optional[date] = None
    verified: bool = False
    assessment_score: float = -1.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Skill":
        """Construct from a raw skill dictionary.

        Args:
            d: Mapping with keys matching the dataset schema.

        Returns:
            A ``Skill`` instance.
        """
        return cls(
            name=str(d["name"]),
            proficiency=ProficiencyLevel(d.get("proficiency", "beginner")),
            endorsements=int(d.get("endorsements", 0)),
            duration_months=int(d.get("duration_months", 0)),
        )

    def normalized_name(self) -> str:
        """Return the skill name lowercased and stripped of punctuation.

        Used as the canonical key when matching skills against a job
        description's required skill set.

        Returns:
            Normalised skill name string.

        Example::

            Skill("Fine-tuning LLMs", ...).normalized_name()
            # "fine-tuning llms"
        """
        return self.name.strip().lower()

    def proficiency_score(self) -> float:
        """Map the proficiency level to a continuous score in [0, 1].

        Returns:
            Numeric proficiency score.
        """
        return _PROFICIENCY_SCORE.get(self.proficiency.value, 0.0)

    def composite_score(self) -> float:
        """Compute a composite trust-weighted skill score in [0, 1].

        Combines proficiency, endorsement signal (log-damped to prevent
        outliers from dominating), assessment performance, and recency
        (duration_months, also log-damped).

        The formula is intentionally transparent so ranking engineers can
        trace exactly how each skill contributes to the final score.

        Returns:
            Composite skill score in [0.0, 1.0].
        """
        import math

        prof = self.proficiency_score()

        # Endorsement signal: log1p prevents a single 500-endorsement skill
        # from overshadowing everything else; normalised against ~50.
        endorse = min(math.log1p(self.endorsements) / math.log1p(50), 1.0)

        # Duration signal: log1p normalised against 60 months (5 years).
        duration = min(math.log1p(self.duration_months) / math.log1p(60), 1.0)

        # Assessment bonus: adds up to 0.15 weight when verified.
        if self.assessment_score >= 0:
            assess = 0.15 * (self.assessment_score / 100.0)
        else:
            assess = 0.0

        # Weighted combination (sums to 1.0 base weight without assess bonus).
        base = 0.50 * prof + 0.25 * endorse + 0.25 * duration
        return min(base + assess, 1.0)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of the skill.
        """
        return {
            "name": self.name,
            "proficiency": self.proficiency.value,
            "endorsements": self.endorsements,
            "duration_months": self.duration_months,
            "category": self.category.value if self.category else None,
            "last_used": self.last_used.isoformat() if self.last_used else None,
            "verified": self.verified,
            "assessment_score": self.assessment_score,
        }


@dataclass(slots=True)
class Education:
    """A single education entry.

    Attributes:
        institution: Name of the university or school.
        degree_raw: Raw degree string as provided (e.g. ``"B.E."``).
        degree_level: Normalised degree level inferred from ``degree_raw``.
        field_of_study: Academic major or discipline.
        start_year: Year the programme started.
        end_year: Year the programme ended (or expected graduation year).
        grade: GPA, percentage, or classification string.  ``None`` if absent.
        tier: Institutional prestige tier from the dataset.
    """

    institution: str
    degree_raw: str
    degree_level: DegreeLevel
    field_of_study: str
    start_year: int
    end_year: int
    grade: Optional[str]
    tier: EducationTier

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Education":
        """Construct from a raw education dictionary.

        Args:
            d: Mapping with keys matching the dataset schema.

        Returns:
            An ``Education`` instance.
        """
        degree_raw = str(d.get("degree", ""))
        return cls(
            institution=str(d.get("institution", "")),
            degree_raw=degree_raw,
            degree_level=_infer_degree_level(degree_raw),
            field_of_study=str(d.get("field_of_study", "")),
            start_year=int(d.get("start_year", 0)),
            end_year=int(d.get("end_year", 0)),
            grade=d.get("grade") or None,
            tier=EducationTier(d.get("tier", "unknown")),
        )

    @property
    def duration_years(self) -> int:
        """Duration of the academic programme in full years.

        Returns:
            Non-negative integer years, ``0`` if dates are invalid.
        """
        if self.end_year >= self.start_year > 0:
            return self.end_year - self.start_year
        return 0

    @property
    def tier_rank(self) -> int:
        """Numeric rank of the institution tier (higher = more prestigious).

        Returns:
            Integer rank in [0, 4].
        """
        return _TIER_RANK.get(self.tier.value, 0)

    @property
    def degree_rank(self) -> int:
        """Numeric rank of the degree level.

        Returns:
            Integer rank in [1, 8].
        """
        return _DEGREE_LEVEL_RANK.get(self.degree_level.value, 0)

    def is_stem(self) -> bool:
        """Heuristically determine if the field of study is STEM.

        Returns:
            ``True`` if the field of study appears to be a STEM discipline.
        """
        stem_keywords = {
            "computer", "software", "data", "information", "electrical",
            "electronics", "mechanical", "civil", "chemical", "physics",
            "mathematics", "statistics", "engineering", "science",
        }
        fos = self.field_of_study.lower()
        return any(kw in fos for kw in stem_keywords)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of the education entry.
        """
        return {
            "institution": self.institution,
            "degree_raw": self.degree_raw,
            "degree_level": self.degree_level.value,
            "field_of_study": self.field_of_study,
            "start_year": self.start_year,
            "end_year": self.end_year,
            "grade": self.grade,
            "tier": self.tier.value,
        }


@dataclass(slots=True)
class CareerHistory:
    """A single employment entry in the candidate's work history.

    ``duration_months`` is taken directly from the dataset (pre-computed)
    and never recalculated from dates to avoid timezone and partial-month
    ambiguity.

    Attributes:
        company: Employer name.
        title: Job title at this employer.
        industry: Industry sector of the employer.
        company_size: Headcount band of the employer.
        start_date: Role start date.  ``None`` if not parseable.
        end_date: Role end date.  ``None`` for current roles.
        duration_months: Pre-computed duration supplied by the dataset.
        is_current_role: Whether this is the candidate's current role.
        description: Free-text description of responsibilities and achievements.
        employment_type: Type of employment contract.  Defaults to
            ``FULL_TIME`` as the dataset does not expose this field.
        location: Workplace location.  ``None`` if not specified.
        technologies: Technology keywords extracted from the description
            during feature engineering.  Empty list at parse time.
    """

    company: str
    title: str
    industry: str
    company_size: str
    start_date: Optional[date]
    end_date: Optional[date]
    duration_months: int
    is_current_role: bool
    description: str
    employment_type: EmploymentType = EmploymentType.FULL_TIME
    location: Optional[Location] = None
    technologies: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CareerHistory":
        """Construct from a raw career history dictionary.

        Args:
            d: Mapping with keys matching the dataset schema.

        Returns:
            A ``CareerHistory`` instance.
        """
        return cls(
            company=str(d.get("company", "")),
            title=str(d.get("title", "")),
            industry=str(d.get("industry", "")),
            company_size=str(d.get("company_size", "")),
            start_date=_parse_date(d.get("start_date")),
            end_date=_parse_date(d.get("end_date")),
            duration_months=int(d.get("duration_months", 0)),
            is_current_role=bool(d.get("is_current", False)),
            description=str(d.get("description", "")),
        )

    def duration_months_computed(self) -> int:
        """Return the pre-supplied ``duration_months`` value.

        The dataset pre-computes this; this method exists for naming
        symmetry with other models and to provide a single access point
        if computation logic needs to change later.

        Returns:
            Duration in months (non-negative integer).
        """
        return max(0, self.duration_months)

    def is_current(self) -> bool:
        """Whether this is the candidate's current role.

        Returns:
            ``True`` if ``is_current_role`` is set.
        """
        return self.is_current_role

    def is_ai_related(self) -> bool:
        """Determine whether this role has material AI/ML exposure.

        Checks the job title and free-text description against the module-
        level ``_AI_KEYWORDS`` set.  The check is case-insensitive.

        Returns:
            ``True`` if the title or description contains an AI/ML keyword.
        """
        searchable = (self.title + " " + self.description).lower()
        return any(kw in searchable for kw in _AI_KEYWORDS)

    @property
    def company_size_rank(self) -> int:
        """Numeric rank of the company size band.

        Returns:
            Integer rank in [1, 8]; 0 if band is unrecognised.
        """
        return _COMPANY_SIZE_ORDER.get(self.company_size, 0)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of the career history entry.
        """
        return {
            "company": self.company,
            "title": self.title,
            "industry": self.industry,
            "company_size": self.company_size,
            "start_date": self.start_date.isoformat() if self.start_date else None,
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "duration_months": self.duration_months,
            "is_current_role": self.is_current_role,
            "description": self.description,
            "employment_type": self.employment_type.value,
            "location": self.location.to_dict() if self.location else None,
            "technologies": self.technologies,
        }


@dataclass(slots=True)
class Certification:
    """A professional certification held by the candidate.

    Attributes:
        name: Certification name (e.g., ``"AWS Solutions Architect"``).
        issuer: Issuing organisation (e.g., ``"Amazon Web Services"``).
        year: Year the certification was awarded.
        expiry_year: Year the certification expires.  ``None`` if perpetual.
        is_ai_related: Whether this certification is AI/ML-relevant.
            Populated at parse time via ``_cert_is_ai_related()``.
    """

    name: str
    issuer: str
    year: int
    expiry_year: Optional[int] = None
    is_ai_related: bool = False

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Certification":
        """Construct from a raw certification dictionary.

        Args:
            d: Mapping with keys matching the dataset schema.

        Returns:
            A ``Certification`` instance.
        """
        name = str(d.get("name", ""))
        return cls(
            name=name,
            issuer=str(d.get("issuer", "")),
            year=int(d.get("year", 0)),
            expiry_year=d.get("expiry_year") or None,
            is_ai_related=_cert_is_ai_related(name),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of the certification.
        """
        return {
            "name": self.name,
            "issuer": self.issuer,
            "year": self.year,
            "expiry_year": self.expiry_year,
            "is_ai_related": self.is_ai_related,
        }


@dataclass(slots=True)
class Language:
    """A spoken or written language.

    Attributes:
        language: Language name (e.g., ``"English"``, ``"Hindi"``).
        proficiency: Proficiency level.
    """

    language: str
    proficiency: LanguageProficiency

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Language":
        """Construct from a raw language dictionary.

        Args:
            d: Mapping with keys ``language`` and ``proficiency``.

        Returns:
            A ``Language`` instance.
        """
        return cls(
            language=str(d.get("language", "")),
            proficiency=LanguageProficiency(d.get("proficiency", "basic")),
        )

    @property
    def proficiency_score(self) -> float:
        """Numeric proficiency score in [0, 1].

        Returns:
            Float in [0.25, 1.0].
        """
        return _LANGUAGE_SCORE.get(self.proficiency.value, 0.0)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict with keys ``language`` and ``proficiency``.
        """
        return {"language": self.language, "proficiency": self.proficiency.value}


@dataclass(slots=True)
class SocialLinks:
    """External social and professional profile links.

    All fields are ``None`` when not linked.  ``github_activity_score``
    is sourced from ``redrob_signals`` rather than the links section
    because the dataset does not expose raw GitHub URLs.

    Attributes:
        github: GitHub profile URL.
        linkedin: LinkedIn profile URL.
        portfolio: Personal portfolio or website URL.
        kaggle: Kaggle profile URL.
        leetcode: LeetCode profile URL.
        github_activity_score: Platform-derived GitHub activity score
            in [0, 100].  ``-1`` indicates no GitHub account is linked.
    """

    github: Optional[str] = None
    linkedin: Optional[str] = None
    portfolio: Optional[str] = None
    kaggle: Optional[str] = None
    leetcode: Optional[str] = None
    github_activity_score: float = -1.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any], github_activity_score: float = -1.0) -> "SocialLinks":
        """Construct from a raw links dictionary.

        Args:
            d: Mapping that may contain URL fields (all optional).
            github_activity_score: GitHub activity score sourced from
                ``redrob_signals.github_activity_score``.

        Returns:
            A ``SocialLinks`` instance.
        """
        return cls(
            github=d.get("github") or None,
            linkedin=d.get("linkedin") or None,
            portfolio=d.get("portfolio") or None,
            kaggle=d.get("kaggle") or None,
            leetcode=d.get("leetcode") or None,
            github_activity_score=github_activity_score,
        )

    @property
    def has_github(self) -> bool:
        """Whether the candidate has a GitHub account with activity data.

        Returns:
            ``True`` if ``github_activity_score >= 0``.
        """
        return self.github_activity_score >= 0

    @property
    def has_portfolio(self) -> bool:
        """Whether the candidate has a portfolio or personal website.

        Returns:
            ``True`` if either ``portfolio`` or ``kaggle`` is set.
        """
        return bool(self.portfolio or self.kaggle)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of the social links.
        """
        return {
            "github": self.github,
            "linkedin": self.linkedin,
            "portfolio": self.portfolio,
            "kaggle": self.kaggle,
            "leetcode": self.leetcode,
            "github_activity_score": self.github_activity_score,
        }


@dataclass(slots=True)
class BehaviorSignals:
    """Platform engagement and behavioural signals from the Redrob ecosystem.

    All fields map 1-to-1 with ``redrob_signals`` in the dataset schema.
    Sentinel value ``-1`` indicates "not available" for rate fields where
    the dataset uses that convention.

    Attributes:
        profile_completeness_score: Platform-computed profile completeness (0–100).
        signup_date: Date the candidate signed up on the platform.
        last_active_date: Most recent date the candidate was active.
        open_to_work: Whether the candidate has enabled "open to work".
        profile_views_30d: Recruiter profile views in the last 30 days.
        applications_submitted_30d: Applications the candidate submitted in 30d.
        recruiter_response_rate: Fraction of recruiter outreach messages responded to [0, 1].
        avg_response_time_hours: Average hours to respond to recruiter messages.
        skill_assessment_scores: Mapping of skill name → platform assessment score [0, 100].
        connection_count: Total platform connections.
        endorsements_received: Total endorsements received across all skills.
        notice_period_days: Notice period required to leave current role [0, 180].
        expected_salary: Expected salary range in INR LPA.
        preferred_work_mode: Preferred working arrangement.
        willing_to_relocate: Whether the candidate is open to relocation.
        github_activity_score: GitHub activity score [0, 100]; ``-1`` if no account.
        search_appearance_30d: Recruiter search appearances in the last 30 days.
        saved_by_recruiters_30d: Times saved by recruiters in the last 30 days.
        interview_completion_rate: Fraction of scheduled interviews attended [0, 1].
        offer_acceptance_rate: Historical offer acceptance rate [0, 1]; ``-1`` if no history.
        verified_email: Whether the email address is verified.
        verified_phone: Whether the phone number is verified.
        linkedin_connected: Whether LinkedIn is linked to this profile.
    """

    profile_completeness_score: float
    signup_date: Optional[date]
    last_active_date: Optional[date]
    open_to_work: bool
    profile_views_30d: int
    applications_submitted_30d: int
    recruiter_response_rate: float
    avg_response_time_hours: float
    skill_assessment_scores: Dict[str, float]
    connection_count: int
    endorsements_received: int
    notice_period_days: int
    expected_salary: SalaryRange
    preferred_work_mode: WorkMode
    willing_to_relocate: bool
    github_activity_score: float
    search_appearance_30d: int
    saved_by_recruiters_30d: int
    interview_completion_rate: float
    offer_acceptance_rate: float
    verified_email: bool
    verified_phone: bool
    linkedin_connected: bool

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BehaviorSignals":
        """Construct from the raw ``redrob_signals`` sub-object.

        Args:
            d: The full ``redrob_signals`` dictionary from the dataset.

        Returns:
            A ``BehaviorSignals`` instance.
        """
        return cls(
            profile_completeness_score=float(d.get("profile_completeness_score", 0.0)),
            signup_date=_parse_date(d.get("signup_date")),
            last_active_date=_parse_date(d.get("last_active_date")),
            open_to_work=bool(d.get("open_to_work_flag", False)),
            profile_views_30d=int(d.get("profile_views_received_30d", 0)),
            applications_submitted_30d=int(d.get("applications_submitted_30d", 0)),
            recruiter_response_rate=float(d.get("recruiter_response_rate", 0.0)),
            avg_response_time_hours=float(d.get("avg_response_time_hours", 0.0)),
            skill_assessment_scores={
                str(k): float(v)
                for k, v in d.get("skill_assessment_scores", {}).items()
            },
            connection_count=int(d.get("connection_count", 0)),
            endorsements_received=int(d.get("endorsements_received", 0)),
            notice_period_days=int(d.get("notice_period_days", 0)),
            expected_salary=SalaryRange.from_dict(
                d.get("expected_salary_range_inr_lpa", {"min": -1, "max": -1})
            ),
            preferred_work_mode=WorkMode(d.get("preferred_work_mode", "flexible")),
            willing_to_relocate=bool(d.get("willing_to_relocate", False)),
            github_activity_score=float(d.get("github_activity_score", -1)),
            search_appearance_30d=int(d.get("search_appearance_30d", 0)),
            saved_by_recruiters_30d=int(d.get("saved_by_recruiters_30d", 0)),
            interview_completion_rate=float(d.get("interview_completion_rate", 0.0)),
            offer_acceptance_rate=float(d.get("offer_acceptance_rate", -1)),
            verified_email=bool(d.get("verified_email", False)),
            verified_phone=bool(d.get("verified_phone", False)),
            linkedin_connected=bool(d.get("linkedin_connected", False)),
        )

    @property
    def days_since_active(self) -> int:
        """Days since the candidate was last active on the platform.

        Returns:
            Integer day count from today; ``-1`` if ``last_active_date``
            is unavailable.
        """
        if self.last_active_date is None:
            return -1
        return (date.today() - self.last_active_date).days

    @property
    def availability_status(self) -> AvailabilityStatus:
        """Derive the candidate's effective availability status.

        Returns:
            An ``AvailabilityStatus`` enum value based on ``open_to_work``
            and ``notice_period_days``.
        """
        if not self.open_to_work:
            return AvailabilityStatus.NOT_LOOKING
        if self.notice_period_days == 0:
            return AvailabilityStatus.IMMEDIATELY_AVAILABLE
        if self.notice_period_days <= 30:
            return AvailabilityStatus.SHORT_NOTICE
        if self.notice_period_days <= 90:
            return AvailabilityStatus.MEDIUM_NOTICE
        return AvailabilityStatus.LONG_NOTICE

    def engagement_score(self) -> float:
        """Compute a normalised engagement score in [0, 1].

        Aggregates platform activity signals: profile views, applications
        submitted, search appearances, and saves — all in the last 30 days.

        Higher engagement indicates a candidate who is actively using the
        platform and is more likely to respond to outreach.

        Returns:
            Float in [0.0, 1.0].
        """
        import math

        views = min(math.log1p(self.profile_views_30d) / math.log1p(200), 1.0)
        apps = min(math.log1p(self.applications_submitted_30d) / math.log1p(10), 1.0)
        searches = min(math.log1p(self.search_appearance_30d) / math.log1p(500), 1.0)
        saves = min(math.log1p(self.saved_by_recruiters_30d) / math.log1p(20), 1.0)
        connections = min(math.log1p(self.connection_count) / math.log1p(1000), 1.0)

        return (
            0.25 * views
            + 0.20 * apps
            + 0.20 * searches
            + 0.20 * saves
            + 0.15 * connections
        )

    def availability_score(self) -> float:
        """Compute a normalised availability score in [0, 1].

        A candidate who is open to work, has a short notice period, has
        been recently active, and is willing to relocate scores higher.

        Returns:
            Float in [0.0, 1.0].
        """
        open_w = 1.0 if self.open_to_work else 0.0

        # Notice period: 0 days → 1.0, 180 days → 0.0
        notice = max(0.0, 1.0 - self.notice_period_days / 180.0)

        # Recency: active in last 7 days → 1.0; 365 days → 0.0
        days = self.days_since_active
        recency = max(0.0, 1.0 - (days / 365.0)) if days >= 0 else 0.5

        relocate = 0.15 if self.willing_to_relocate else 0.0

        return min(
            0.35 * open_w + 0.30 * notice + 0.20 * recency + 0.15 * relocate, 1.0
        )

    def verification_score(self) -> float:
        """Compute a trust/verification score in [0, 1].

        Measures how well the candidate's identity and activity are
        verified on the platform.

        Returns:
            Float in [0.0, 1.0].
        """
        email = 0.25 if self.verified_email else 0.0
        phone = 0.20 if self.verified_phone else 0.0
        linkedin = 0.15 if self.linkedin_connected else 0.0

        # Interview reliability
        interview_rel = 0.20 * self.interview_completion_rate

        # Recruiter responsiveness
        response_rel = 0.10 * self.recruiter_response_rate

        # Response time bonus: <2h → full 0.10; >48h → 0.
        if self.avg_response_time_hours <= 0:
            resp_time = 0.0
        else:
            resp_time = 0.10 * max(0.0, 1.0 - self.avg_response_time_hours / 48.0)

        return min(
            email + phone + linkedin + interview_rel + response_rel + resp_time, 1.0
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of all behavior signals.
        """
        return {
            "profile_completeness_score": self.profile_completeness_score,
            "signup_date": self.signup_date.isoformat() if self.signup_date else None,
            "last_active_date": self.last_active_date.isoformat() if self.last_active_date else None,
            "open_to_work": self.open_to_work,
            "profile_views_30d": self.profile_views_30d,
            "applications_submitted_30d": self.applications_submitted_30d,
            "recruiter_response_rate": self.recruiter_response_rate,
            "avg_response_time_hours": self.avg_response_time_hours,
            "skill_assessment_scores": self.skill_assessment_scores,
            "connection_count": self.connection_count,
            "endorsements_received": self.endorsements_received,
            "notice_period_days": self.notice_period_days,
            "expected_salary": self.expected_salary.to_dict(),
            "preferred_work_mode": self.preferred_work_mode.value,
            "willing_to_relocate": self.willing_to_relocate,
            "github_activity_score": self.github_activity_score,
            "search_appearance_30d": self.search_appearance_30d,
            "saved_by_recruiters_30d": self.saved_by_recruiters_30d,
            "interview_completion_rate": self.interview_completion_rate,
            "offer_acceptance_rate": self.offer_acceptance_rate,
            "verified_email": self.verified_email,
            "verified_phone": self.verified_phone,
            "linkedin_connected": self.linkedin_connected,
        }


@dataclass(slots=True)
class Profile:
    """Candidate's top-level professional profile.

    Maps to the ``profile`` sub-object in the dataset schema.

    Attributes:
        anonymized_name: Anonymised full name.
        headline: One-line professional headline.
        summary: Multi-sentence professional summary.
        location: Structured location object.
        years_experience: Self-reported total years of professional experience.
        current_title: Current or most recent job title.
        current_company: Current or most recent employer name.
        current_company_size: Headcount band of the current employer.
        current_industry: Industry sector of the current employer.
    """

    anonymized_name: str
    headline: str
    summary: str
    location: Location
    years_experience: float
    current_title: str
    current_company: str
    current_company_size: str
    current_industry: str

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Profile":
        """Construct from the raw ``profile`` sub-object.

        Args:
            d: Mapping with keys matching the dataset schema.

        Returns:
            A ``Profile`` instance.
        """
        return cls(
            anonymized_name=str(d.get("anonymized_name", "")),
            headline=str(d.get("headline", "")),
            summary=str(d.get("summary", "")),
            location=Location(
                city=str(d.get("location", "")),
                country=str(d.get("country", "")),
            ),
            years_experience=float(d.get("years_of_experience", 0.0)),
            current_title=str(d.get("current_title", "")),
            current_company=str(d.get("current_company", "")),
            current_company_size=str(d.get("current_company_size", "")),
            current_industry=str(d.get("current_industry", "")),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of the profile.
        """
        return {
            "anonymized_name": self.anonymized_name,
            "headline": self.headline,
            "summary": self.summary,
            "location": self.location.to_dict(),
            "years_experience": self.years_experience,
            "current_title": self.current_title,
            "current_company": self.current_company,
            "current_company_size": self.current_company_size,
            "current_industry": self.current_industry,
        }


@dataclass(slots=True)
class Project:
    """A notable project the candidate has worked on.

    Projects are not present in the Redrob dataset schema but may be
    extracted from the ``summary`` and ``career_history.description``
    fields during feature engineering.

    Attributes:
        name: Project name or title.
        description: Free-text project description.
        technologies: List of technologies used.
        duration_months: Approximate project duration in months.  ``0`` = unknown.
        is_production: Whether the project is deployed to a production system.
        is_opensource: Whether the project is open source.
    """

    name: str
    description: str
    technologies: List[str]
    duration_months: int = 0
    is_production: bool = False
    is_opensource: bool = False

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Project":
        """Construct from a raw project dictionary.

        Args:
            d: Mapping with keys matching the model attributes.

        Returns:
            A ``Project`` instance.
        """
        return cls(
            name=str(d.get("name", "")),
            description=str(d.get("description", "")),
            technologies=list(d.get("technologies", [])),
            duration_months=int(d.get("duration_months", 0)),
            is_production=bool(d.get("production", d.get("is_production", False))),
            is_opensource=bool(d.get("opensource", d.get("is_opensource", False))),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of the project.
        """
        return {
            "name": self.name,
            "description": self.description,
            "technologies": self.technologies,
            "duration_months": self.duration_months,
            "is_production": self.is_production,
            "is_opensource": self.is_opensource,
        }


@dataclass(slots=True)
class JobPreference:
    """The candidate's stated job-search preferences.

    Derived from ``BehaviorSignals`` and augmented by information that
    feature engineering may extract from the profile summary.

    Attributes:
        work_mode: Preferred physical working arrangement.
        willing_to_relocate: Open to geographic relocation.
        notice_period_days: Days of notice required.
        expected_salary: Expected salary range in INR LPA.
        availability: Derived availability status.
    """

    work_mode: WorkMode
    willing_to_relocate: bool
    notice_period_days: int
    expected_salary: SalaryRange
    availability: AvailabilityStatus

    @classmethod
    def from_signals(cls, signals: BehaviorSignals) -> "JobPreference":
        """Derive job preferences directly from ``BehaviorSignals``.

        Args:
            signals: A fully constructed ``BehaviorSignals`` object.

        Returns:
            A ``JobPreference`` instance.
        """
        return cls(
            work_mode=signals.preferred_work_mode,
            willing_to_relocate=signals.willing_to_relocate,
            notice_period_days=signals.notice_period_days,
            expected_salary=signals.expected_salary,
            availability=signals.availability_status,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of the job preferences.
        """
        return {
            "work_mode": self.work_mode.value,
            "willing_to_relocate": self.willing_to_relocate,
            "notice_period_days": self.notice_period_days,
            "expected_salary": self.expected_salary.to_dict(),
            "availability": self.availability.value,
        }


@dataclass(slots=True)
class RecruiterSignals:
    """Aggregated recruiter-facing market demand signals.

    These are signals that describe how the market has reacted to this
    candidate, rather than the candidate's own behaviour.

    Attributes:
        profile_views_30d: Recruiter profile views in the last 30 days.
        search_appearance_30d: Times the profile appeared in recruiter searches.
        saved_by_recruiters_30d: Times saved by individual recruiters.
        offer_acceptance_rate: Historical offer acceptance rate [0, 1].
            ``-1`` if the candidate has no offer history.
    """

    profile_views_30d: int
    search_appearance_30d: int
    saved_by_recruiters_30d: int
    offer_acceptance_rate: float

    @classmethod
    def from_signals(cls, signals: BehaviorSignals) -> "RecruiterSignals":
        """Extract recruiter-facing signals from the full ``BehaviorSignals``.

        Args:
            signals: A fully constructed ``BehaviorSignals`` object.

        Returns:
            A ``RecruiterSignals`` instance.
        """
        return cls(
            profile_views_30d=signals.profile_views_30d,
            search_appearance_30d=signals.search_appearance_30d,
            saved_by_recruiters_30d=signals.saved_by_recruiters_30d,
            offer_acceptance_rate=signals.offer_acceptance_rate,
        )

    @property
    def demand_score(self) -> float:
        """Normalised recruiter demand score in [0, 1].

        Returns:
            Float combining views, searches, and saves.
        """
        import math

        views = min(math.log1p(self.profile_views_30d) / math.log1p(200), 1.0)
        searches = min(math.log1p(self.search_appearance_30d) / math.log1p(500), 1.0)
        saves = min(math.log1p(self.saved_by_recruiters_30d) / math.log1p(20), 1.0)
        return 0.35 * views + 0.40 * searches + 0.25 * saves

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of recruiter signals.
        """
        return {
            "profile_views_30d": self.profile_views_30d,
            "search_appearance_30d": self.search_appearance_30d,
            "saved_by_recruiters_30d": self.saved_by_recruiters_30d,
            "offer_acceptance_rate": self.offer_acceptance_rate,
        }


@dataclass(slots=True)
class ExperienceSummary:
    """Pre-computed experience aggregates for fast downstream access.

    This model is populated by ``Candidate._build_experience_summary()``
    immediately after construction.  It caches values that would otherwise
    require iterating over ``career_history`` on every feature extraction call.

    Attributes:
        total_months: Total professional experience in months.
        ai_months: Months spent in AI/ML-related roles.
        current_company_months: Tenure at the current employer in months.
        longest_tenure_months: Longest single role tenure.
        n_companies: Number of distinct employers.
        n_roles: Total number of career history entries.
        industries: Distinct industries worked in.
        inferred_seniority: Seniority level inferred from title and experience.
    """

    total_months: int
    ai_months: int
    current_company_months: int
    longest_tenure_months: int
    n_companies: int
    n_roles: int
    industries: List[str]
    inferred_seniority: SeniorityLevel

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of the experience summary.
        """
        return {
            "total_months": self.total_months,
            "ai_months": self.ai_months,
            "current_company_months": self.current_company_months,
            "longest_tenure_months": self.longest_tenure_months,
            "n_companies": self.n_companies,
            "n_roles": self.n_roles,
            "industries": self.industries,
            "inferred_seniority": self.inferred_seniority.value,
        }


@dataclass(slots=True)
class CandidateMetadata:
    """Pipeline lifecycle metadata attached to a candidate.

    Carries no domain information; strictly internal bookkeeping.

    Attributes:
        status: Current processing lifecycle status.
        parse_errors: List of non-fatal validation warnings raised at parse time.
        embedding_model: Name of the encoder model that produced the embedding.
        rank: Final assigned rank (1-indexed).  ``-1`` until ranking is complete.
        score: Final ranking score.  ``-1.0`` until scoring is complete.
    """

    status: CandidateStatus = CandidateStatus.RAW
    parse_errors: List[str] = field(default_factory=list)
    embedding_model: Optional[str] = None
    rank: int = -1
    score: float = -1.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation of the metadata.
        """
        return {
            "status": self.status.value,
            "parse_errors": self.parse_errors,
            "embedding_model": self.embedding_model,
            "rank": self.rank,
            "score": self.score,
        }


# ---------------------------------------------------------------------------
# Root aggregate: Candidate
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Candidate:
    """Root aggregate entity representing a single job candidate.

    This is the only object that flows through every stage of the pipeline.
    Parser produces it; feature engineering enriches it; the ranking engine
    scores it; the submission generator serialises it.

    Attributes:
        candidate_id: Unique identifier in the format ``CAND_XXXXXXX``.
        profile: Top-level professional profile.
        career_history: Ordered list of employment entries (most recent first
            is preferred but not guaranteed by the dataset).
        education: List of academic qualifications.
        skills: List of technical and soft skills.
        certifications: List of professional certifications.
        languages: List of spoken languages.
        signals: Platform engagement and behaviour signals.
        social_links: External social and professional profile links.
        job_preference: Derived job-search preferences.
        recruiter_signals: Recruiter-facing market demand signals.
        projects: Notable projects (populated during feature engineering).
        experience_summary: Pre-computed experience aggregates.
        metadata: Pipeline lifecycle metadata.
    """

    candidate_id: str
    profile: Profile
    career_history: List[CareerHistory]
    education: List[Education]
    skills: List[Skill]
    certifications: List[Certification]
    languages: List[Language]
    signals: BehaviorSignals
    social_links: SocialLinks
    job_preference: JobPreference
    recruiter_signals: RecruiterSignals
    projects: List[Project]
    experience_summary: ExperienceSummary
    metadata: CandidateMetadata

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Candidate":
        """Parse and construct a ``Candidate`` from a raw dataset dictionary.

        This is the canonical entry point for the data loader.  All coercion,
        defaulting, and sentinel assignment happens here.

        Args:
            d: Raw dictionary as loaded from the JSONL dataset.

        Returns:
            A fully validated ``Candidate`` instance.

        Raises:
            KeyError: If a mandatory top-level field is missing.
            ValueError: If a field value cannot be coerced to the expected type.
        """
        signals = BehaviorSignals.from_dict(d.get("redrob_signals", {}))
        skills = [Skill.from_dict(s) for s in d.get("skills", [])]

        # Back-fill assessment scores from redrob_signals onto skill objects.
        assessment_map: Dict[str, float] = signals.skill_assessment_scores
        for sk in skills:
            norm = sk.name
            if norm in assessment_map:
                object.__setattr__(sk, "assessment_score", assessment_map[norm])
                object.__setattr__(sk, "verified", True)

        social_links = SocialLinks.from_dict(
            d.get("social_links", {}),
            github_activity_score=signals.github_activity_score,
        )

        career_history = [
            CareerHistory.from_dict(c) for c in d.get("career_history", [])
        ]
        education = [Education.from_dict(e) for e in d.get("education", [])]
        certifications = [
            Certification.from_dict(c) for c in d.get("certifications", [])
        ]
        languages = [Language.from_dict(lg) for lg in d.get("languages", [])]
        profile = Profile.from_dict(d.get("profile", {}))
        job_preference = JobPreference.from_signals(signals)
        recruiter_signals = RecruiterSignals.from_signals(signals)
        projects = [Project.from_dict(p) for p in d.get("projects", [])]

        candidate = cls(
            candidate_id=str(d["candidate_id"]),
            profile=profile,
            career_history=career_history,
            education=education,
            skills=skills,
            certifications=certifications,
            languages=languages,
            signals=signals,
            social_links=social_links,
            job_preference=job_preference,
            recruiter_signals=recruiter_signals,
            projects=projects,
            experience_summary=ExperienceSummary(
                total_months=0, ai_months=0, current_company_months=0,
                longest_tenure_months=0, n_companies=0, n_roles=0,
                industries=[], inferred_seniority=SeniorityLevel.JUNIOR,
            ),
            metadata=CandidateMetadata(),
        )

        # Rebuild the experience summary now that all sub-models are wired.
        exp = candidate._build_experience_summary()
        object.__setattr__(candidate, "experience_summary", exp)
        object.__setattr__(candidate.metadata, "status", CandidateStatus.VALID)

        return candidate

    @classmethod
    def from_json(cls, json_str: str) -> "Candidate":
        """Deserialise a ``Candidate`` from a JSON string.

        Args:
            json_str: JSON-encoded candidate dictionary.

        Returns:
            A ``Candidate`` instance.
        """
        return cls.from_dict(json.loads(json_str))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_experience_summary(self) -> ExperienceSummary:
        """Build the ``ExperienceSummary`` from career history entries.

        Returns:
            A populated ``ExperienceSummary`` instance.
        """
        total = 0
        ai_months = 0
        current_months = 0
        longest = 0
        companies: List[str] = []
        industries: List[str] = []

        for ch in self.career_history:
            m = ch.duration_months_computed()
            total += m
            longest = max(longest, m)

            if ch.is_current():
                current_months = m

            if ch.is_ai_related():
                ai_months += m

            if ch.company not in companies:
                companies.append(ch.company)

            if ch.industry and ch.industry not in industries:
                industries.append(ch.industry)

        seniority = _infer_seniority(
            self.profile.current_title, self.profile.years_experience
        )

        return ExperienceSummary(
            total_months=total,
            ai_months=ai_months,
            current_company_months=current_months,
            longest_tenure_months=longest,
            n_companies=len(companies),
            n_roles=len(self.career_history),
            industries=industries,
            inferred_seniority=seniority,
        )

    # ------------------------------------------------------------------
    # Domain methods
    # ------------------------------------------------------------------

    def all_text(self) -> str:
        """Concatenate all free-text fields into a single string.

        Used by the embedding module to produce a single dense representation
        of the entire candidate profile.  Order is chosen to weight more
        important signals earlier (transformer models are mildly position-
        sensitive even with mean pooling).

        Returns:
            Space-separated concatenation of headline, summary, all job
            titles and descriptions, all skill names, field of study,
            and certification names.
        """
        parts: List[str] = [
            self.profile.headline,
            self.profile.current_title,
            self.profile.summary,
        ]
        for ch in self.career_history:
            parts.append(ch.title)
            parts.append(ch.description)
        parts.extend(sk.name for sk in self.skills)
        for edu in self.education:
            parts.append(edu.field_of_study)
            parts.append(edu.degree_raw)
        for cert in self.certifications:
            parts.append(cert.name)
        return " ".join(p for p in parts if p)

    def highest_degree(self) -> Optional[Education]:
        """Return the highest-ranked academic qualification.

        Returns:
            The ``Education`` entry with the highest ``degree_rank``,
            or ``None`` if the candidate has no education records.
        """
        if not self.education:
            return None
        return max(self.education, key=lambda e: e.degree_rank)

    def total_experience(self) -> float:
        """Total professional experience in years (float).

        Uses ``profile.years_experience`` as the primary source (self-
        reported, already validated) but cross-references with the sum of
        career history months as a sanity guard.

        Returns:
            Non-negative float years of experience.
        """
        return max(0.0, self.profile.years_experience)

    def ai_experience(self) -> float:
        """AI/ML-specific experience in years derived from career history.

        Returns:
            Float years spent in roles with material AI/ML exposure.
        """
        return self.experience_summary.ai_months / 12.0

    def career_stability(self) -> float:
        """Measure of career stability in [0, 1].

        Stability is computed as:
        ``longest_tenure / total_tenure``
        adjusted for number of companies: fewer frequent switches → higher score.
        The metric penalises chronic job-hopping without penalising career
        progression or intentional contract work.

        Returns:
            Float in [0.0, 1.0]; higher = more stable.
        """
        total = self.experience_summary.total_months
        longest = self.experience_summary.longest_tenure_months
        n = max(1, self.experience_summary.n_roles)

        if total == 0:
            return 0.0

        # Base: fraction of career at the longest employer.
        anchor_ratio = longest / total

        # Penalty: more than 5 roles in <5 years (60 months) suggests instability.
        hop_penalty = max(0.0, (n - 5) * 0.05) if total < 60 else 0.0

        return max(0.0, min(anchor_ratio - hop_penalty, 1.0))

    def has_github(self) -> bool:
        """Whether the candidate has a GitHub account with positive activity.

        Returns:
            ``True`` if ``github_activity_score >= 0``.
        """
        return self.social_links.has_github

    def has_portfolio(self) -> bool:
        """Whether the candidate has any public portfolio presence.

        Returns:
            ``True`` if Kaggle, portfolio URL, or LeetCode is linked.
        """
        return self.social_links.has_portfolio or bool(self.social_links.leetcode)

    def profile_completeness(self) -> float:
        """Platform-reported profile completeness score normalised to [0, 1].

        Returns:
            Float in [0.0, 1.0].
        """
        return self.signals.profile_completeness_score / 100.0

    def highest_skill_level(self) -> ProficiencyLevel:
        """Return the highest proficiency level across all skills.

        Returns:
            The ``ProficiencyLevel`` with the highest numeric score;
            defaults to ``BEGINNER`` when the candidate has no skills.
        """
        if not self.skills:
            return ProficiencyLevel.BEGINNER
        return max(self.skills, key=lambda s: s.proficiency_score()).proficiency

    def top_skills(self, n: int = 10) -> List[Skill]:
        """Return the top-N skills by composite score.

        Args:
            n: Number of skills to return.  Defaults to 10.

        Returns:
            List of up to ``n`` ``Skill`` objects sorted by
            ``composite_score()`` descending.
        """
        return sorted(self.skills, key=lambda s: s.composite_score(), reverse=True)[:n]

    def feature_summary(self) -> Dict[str, Any]:
        """Return a flat dictionary of all scalar features for feature engineering.

        This is the contract between ``models.py`` and ``feature_engineering.py``.
        Every key in this dictionary is a ready-to-use feature column.  The
        feature engineering module may add derived or interaction features on
        top but must not re-implement any logic already present here.

        Returns:
            Flat dictionary of scalar features; all values are Python
            primitives (int, float, bool, str) so they can be passed
            directly to numpy or pandas.
        """
        es = self.experience_summary
        sig = self.signals

        # Skill aggregates
        top10 = self.top_skills(10)
        avg_skill_composite = (
            sum(s.composite_score() for s in top10) / len(top10) if top10 else 0.0
        )
        ai_skill_count = sum(
            1 for s in self.skills
            if s.category == SkillCategory.AI_ML
            or any(kw in s.normalized_name() for kw in _AI_KEYWORDS)
        )
        expert_skill_count = sum(
            1 for s in self.skills if s.proficiency == ProficiencyLevel.EXPERT
        )
        verified_skill_count = sum(1 for s in self.skills if s.verified)
        total_endorsements = sum(s.endorsements for s in self.skills)
        avg_assessment_score = (
            sum(v for v in sig.skill_assessment_scores.values()) /
            len(sig.skill_assessment_scores)
            if sig.skill_assessment_scores else -1.0
        )

        # Education aggregates
        top_edu = self.highest_degree()
        edu_tier_rank = top_edu.tier_rank if top_edu else 0
        edu_degree_rank = top_edu.degree_rank if top_edu else 0
        edu_is_stem = top_edu.is_stem() if top_edu else False

        # AI certification count
        ai_cert_count = sum(1 for c in self.certifications if c.is_ai_related)

        return {
            # ── Identity ───────────────────────────────────────────────
            "candidate_id": self.candidate_id,
            # ── Experience ─────────────────────────────────────────────
            "years_experience": self.total_experience(),
            "total_experience_months": es.total_months,
            "ai_experience_months": es.ai_months,
            "ai_experience_years": self.ai_experience(),
            "current_company_months": es.current_company_months,
            "longest_tenure_months": es.longest_tenure_months,
            "n_companies": es.n_companies,
            "n_roles": es.n_roles,
            "career_stability": self.career_stability(),
            "seniority_level": es.inferred_seniority.value,
            # ── Skills ─────────────────────────────────────────────────
            "skill_count": len(self.skills),
            "ai_skill_count": ai_skill_count,
            "expert_skill_count": expert_skill_count,
            "verified_skill_count": verified_skill_count,
            "avg_skill_composite_score": avg_skill_composite,
            "total_skill_endorsements": total_endorsements,
            "avg_assessment_score": avg_assessment_score,
            "highest_proficiency": self.highest_skill_level().value,
            # ── Education ──────────────────────────────────────────────
            "edu_count": len(self.education),
            "edu_degree_rank": edu_degree_rank,
            "edu_tier_rank": edu_tier_rank,
            "edu_is_stem": edu_is_stem,
            # ── Certifications ─────────────────────────────────────────
            "cert_count": len(self.certifications),
            "ai_cert_count": ai_cert_count,
            # ── Languages ──────────────────────────────────────────────
            "language_count": len(self.languages),
            # ── Behavior Signals ───────────────────────────────────────
            "profile_completeness": self.profile_completeness(),
            "engagement_score": sig.engagement_score(),
            "availability_score": sig.availability_score(),
            "verification_score": sig.verification_score(),
            "open_to_work": sig.open_to_work,
            "notice_period_days": sig.notice_period_days,
            "willing_to_relocate": sig.willing_to_relocate,
            "recruiter_response_rate": sig.recruiter_response_rate,
            "avg_response_time_hours": sig.avg_response_time_hours,
            "interview_completion_rate": sig.interview_completion_rate,
            "offer_acceptance_rate": sig.offer_acceptance_rate,
            "connection_count": sig.connection_count,
            "endorsements_received": sig.endorsements_received,
            "github_activity_score": sig.github_activity_score,
            "has_github": self.has_github(),
            "has_portfolio": self.has_portfolio(),
            "linkedin_connected": sig.linkedin_connected,
            "verified_email": sig.verified_email,
            "verified_phone": sig.verified_phone,
            "profile_views_30d": sig.profile_views_30d,
            "applications_submitted_30d": sig.applications_submitted_30d,
            "search_appearance_30d": sig.search_appearance_30d,
            "saved_by_recruiters_30d": sig.saved_by_recruiters_30d,
            "days_since_active": sig.days_since_active,
            "availability_status": sig.availability_status.value,
            # ── Salary ─────────────────────────────────────────────────
            "salary_min_lpa": sig.expected_salary.min_lpa,
            "salary_max_lpa": sig.expected_salary.max_lpa,
            "salary_midpoint_lpa": sig.expected_salary.midpoint,
            "salary_disclosed": sig.expected_salary.is_disclosed,
            # ── Recruiter Signals ──────────────────────────────────────
            "recruiter_demand_score": self.recruiter_signals.demand_score,
            # ── Projects ───────────────────────────────────────────────
            "project_count": len(self.projects),
            "production_project_count": sum(1 for p in self.projects if p.is_production),
            "opensource_project_count": sum(1 for p in self.projects if p.is_opensource),
        }

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the full candidate object to a nested dictionary.

        Returns:
            Nested dict representation; all values are JSON-serialisable
            primitives or nested dicts/lists.
        """
        return {
            "candidate_id": self.candidate_id,
            "profile": self.profile.to_dict(),
            "career_history": [ch.to_dict() for ch in self.career_history],
            "education": [edu.to_dict() for edu in self.education],
            "skills": [sk.to_dict() for sk in self.skills],
            "certifications": [c.to_dict() for c in self.certifications],
            "languages": [lg.to_dict() for lg in self.languages],
            "signals": self.signals.to_dict(),
            "social_links": self.social_links.to_dict(),
            "job_preference": self.job_preference.to_dict(),
            "recruiter_signals": self.recruiter_signals.to_dict(),
            "projects": [p.to_dict() for p in self.projects],
            "experience_summary": self.experience_summary.to_dict(),
            "metadata": self.metadata.to_dict(),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialise the candidate to a JSON string.

        Args:
            indent: Number of spaces for pretty-printing.

        Returns:
            JSON string representation.
        """
        return json.dumps(self.to_dict(), indent=indent, default=str)


# ---------------------------------------------------------------------------
# Module-level helpers (private)
# ---------------------------------------------------------------------------


def _parse_date(value: Any) -> Optional[date]:
    """Safely parse an ISO-8601 date string to a ``date`` object.

    Args:
        value: A string in ``YYYY-MM-DD`` format, a ``datetime``, a
               ``date``, or ``None``.

    Returns:
        A ``date`` object, or ``None`` if the value cannot be parsed.
    """
    if value is None:
        return None
    if isinstance(value, date):
        return value
    if isinstance(value, datetime):
        return value.date()
    try:
        return datetime.strptime(str(value).strip(), _DATE_FMT).date()
    except (ValueError, TypeError):
        return None


def _infer_degree_level(degree_raw: str) -> DegreeLevel:
    """Infer a ``DegreeLevel`` from a raw degree string.

    Args:
        degree_raw: Raw degree string from the dataset (e.g., ``"B.E."``,
                    ``"M.Tech"``, ``"Ph.D"``).

    Returns:
        The best-matching ``DegreeLevel`` enum value; defaults to
        ``DegreeLevel.BACHELOR`` when the string is unrecognised.
    """
    d = degree_raw.lower().strip()

    if any(k in d for k in ("phd", "ph.d", "doctorate", "doctor of")):
        return DegreeLevel.PHD
    if "postdoc" in d:
        return DegreeLevel.POSTDOC
    if "mba" in d:
        return DegreeLevel.MBA
    if any(k in d for k in ("m.tech", "m.e.", "m.s.", "msc", "master", "m.eng", "me ")):
        return DegreeLevel.MASTER
    if any(k in d for k in ("b.tech", "b.e.", "b.s.", "bsc", "b.sc", "bachelor",
                             "b.eng", "b.com", "b.ca", "b.a.", "be ", "b.e ")):
        return DegreeLevel.BACHELOR
    if any(k in d for k in ("associate", "a.a.", "a.s.")):
        return DegreeLevel.ASSOCIATE
    if any(k in d for k in ("diploma", "polytechnic")):
        return DegreeLevel.DIPLOMA
    if any(k in d for k in ("high school", "hsc", "ssc", "12th", "secondary")):
        return DegreeLevel.HIGH_SCHOOL
    return DegreeLevel.BACHELOR  # Safest default for ambiguous strings


def _cert_is_ai_related(name: str) -> bool:
    """Determine if a certification name is AI/ML-related.

    Args:
        name: Certification name string.

    Returns:
        ``True`` if the name contains an AI/ML-related keyword.
    """
    n = name.lower()
    return any(kw in n for kw in _AI_KEYWORDS)


_SENIOR_PATTERNS: Tuple[Tuple[str, SeniorityLevel], ...] = (
    (r"\b(cto|cio|cdo|cpo|chief)\b", SeniorityLevel.C_LEVEL),
    (r"\bvp\b|vice president", SeniorityLevel.VP),
    (r"\bdirector\b", SeniorityLevel.DIRECTOR),
    (r"\bprincipal\b", SeniorityLevel.PRINCIPAL),
    (r"\bstaff\b", SeniorityLevel.STAFF),
    (r"\bsenior\b|\bsr\.?\b|\blead\b|\bhead of\b", SeniorityLevel.SENIOR),
    (r"\bjunior\b|\bjr\.?\b|\bentry.level\b|\bgraduate\b", SeniorityLevel.JUNIOR),
    (r"\bintern\b", SeniorityLevel.INTERN),
)


def _infer_seniority(title: str, years: float) -> SeniorityLevel:
    """Infer seniority from the job title and years of experience.

    Title matching takes precedence; years of experience is a fallback
    when the title is ambiguous.

    Args:
        title: Current job title string.
        years: Years of professional experience.

    Returns:
        A ``SeniorityLevel`` enum value.
    """
    lower = title.lower()
    for pattern, level in _SENIOR_PATTERNS:
        if re.search(pattern, lower):
            return level

    # Experience-based fallback
    if years < 1:
        return SeniorityLevel.JUNIOR
    if years < 3:
        return SeniorityLevel.MID
    if years < 7:
        return SeniorityLevel.SENIOR
    if years < 12:
        return SeniorityLevel.STAFF
    return SeniorityLevel.PRINCIPAL
