"""
src/preprocessing/feature_engineering.py
=========================================
Feature extraction layer for the TalentIQ AI Candidate Ranking Engine.

Responsibility
--------------
Transform fully parsed ``Candidate`` domain objects into a flat, numeric
feature vector ready for the ranking engine.

This module is the **only** feature extraction layer in the pipeline.
Every downstream ranking model (gradient-boosted trees, neural rankers,
hybrid scorers) **must** consume features produced here and **only** here.

Design contract
---------------
``Candidate.feature_summary()`` already computes 59 scalar domain features.
This module's job is to:

1. **Delegate to domain** — call ``candidate.feature_summary()`` once per
   candidate.  Zero recomputation of any logic already inside ``models.py``.
2. **Augment** — compute the 30+ engineered features that require iteration
   over nested collections (career history, skills, education), cross-field
   arithmetic, or category-level aggregations that are too ranking-specific
   for the domain layer.
3. **Group** — tag every feature with a ``FeatureGroup`` so the ranking
   engine can selectively weight or ablate groups during experimentation.
4. **Expose** — four public methods:

   * ``extract(candidate)``          → single Dict[str, Any]   (streaming)
   * ``extract_batch(candidates)``   → List[Dict[str, Any]]    (batch)
   * ``extract_dataframe(cands)``    → pd.DataFrame            (ML-ready)
   * ``feature_importance_summary()``→ pd.DataFrame            (catalogue)

Performance targets
-------------------
* 100 000 candidates in < 25 s on a single modern CPU core.
* Streaming-compatible: ``extract()`` uses O(1) memory per candidate.
* No repeated computations: ``feature_summary()`` is called once per
  candidate, and its result is forwarded to every group extractor.
* Batch path short-circuits failed records and never raises; check
  ``FeatureEngineer.stats.failed_extractions`` for post-run diagnostics.

What this module does NOT do
-----------------------------
- Rank candidates (that is ``ranking_engine.py``'s responsibility)
- Generate embeddings (that is the semantic matching stage)
- Parse job descriptions (that is ``job_parser.py``'s responsibility)
- Load files or call any external API
- Reimplement logic already in ``Candidate.feature_summary()``

Feature groups
--------------
1. PROFILE  — years_experience, current_role, career_length, career_stability,
              promotion_count, seniority, employment_diversity,
              company_diversity, industry_diversity
2. SKILL    — total_skills, ai/backend/frontend/cloud/devops/leadership counts,
              average_skill_score, max_skill_score, skill_diversity,
              skill_entropy, verified_skill_count
3. EDUCATION— highest_degree, education_tier, stem_degree, ai_certifications,
              certification_count
4. BEHAVIORAL— engagement_score, availability_score, verification_score,
               github_score, response_rate, notice_period, profile_completeness,
               open_to_work
5. CAREER   — average_tenure, longest_tenure, number_of_jobs, ai_roles,
              management_roles, career_growth_score
6. SOCIAL   — github, linkedin, portfolio, leetcode, kaggle
7. INTERACTION— experience_x_skill, experience_x_behavior,
                education_x_skill, github_x_ai
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Path bootstrap
# Ensures the project root (TalentIQ/) is on sys.path before any `src.*`
# import fires.  This makes the file runnable in three ways without change:
#   python src/preprocessing/feature_engineering.py  ← direct execution
#   python -m src.preprocessing.feature_engineering  ← module invocation
#   from src.preprocessing.feature_engineering import …  ← normal import
# Uses private names to avoid polluting the module's public namespace.
# ---------------------------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import math
import time
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Generator, Iterator, List, Optional, Set, Tuple

import pandas as pd

from src.core.logger import get_logger
from src.core.models import (
    Candidate,
    CareerHistory,
    EmploymentType,
    ProficiencyLevel,
    Skill,
    SkillCategory,
    SeniorityLevel,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level keyword sets — allocated once, reused for every extraction call.
# Using frozensets gives O(1) membership tests and avoids accidental mutation.
# ---------------------------------------------------------------------------

_BACKEND_KEYWORDS: frozenset = frozenset({
    "python", "java", "golang", "go", "rust", "c++", "c#", "scala",
    "node.js", "nodejs", "express", "fastapi", "django", "flask",
    "spring", "spring boot", "grpc", "rest", "graphql", "microservices",
    "api", "kafka", "rabbitmq", "redis", "celery", "sqlalchemy",
    "postgresql", "mysql", "mongodb", "elasticsearch", "cassandra",
    "sqlite", "dynamodb", "prisma", "sequelize", "hibernate",
})

_FRONTEND_KEYWORDS: frozenset = frozenset({
    "javascript", "typescript", "react", "vue", "angular", "next.js",
    "nextjs", "svelte", "html", "css", "sass", "tailwind", "webpack",
    "vite", "redux", "zustand", "graphql", "figma", "ux", "ui",
    "responsive design", "pwa", "webgl", "storybook", "cypress",
    "jest", "react native", "flutter",
})

_CLOUD_KEYWORDS: frozenset = frozenset({
    "aws", "gcp", "azure", "google cloud", "s3", "ec2", "lambda",
    "cloud functions", "cloud run", "kubernetes", "k8s", "helm",
    "terraform", "pulumi", "cloudformation", "cloud computing",
    "serverless", "fargate", "ecs", "eks", "gke", "aks",
    "cloud storage", "bigquery", "cloud sql", "rds", "aurora",
    "sagemaker", "vertex ai", "databricks",
})

_DEVOPS_KEYWORDS: frozenset = frozenset({
    "docker", "kubernetes", "k8s", "ci/cd", "jenkins", "github actions",
    "gitlab ci", "circleci", "terraform", "ansible", "puppet", "chef",
    "prometheus", "grafana", "datadog", "newrelic", "argocd", "istio",
    "observability", "monitoring", "sre", "devops", "platform engineering",
    "infrastructure as code", "iac", "vault", "consul", "nginx",
    "traefik", "fluentd", "elk stack", "loki",
})

_AI_ML_KEYWORDS: frozenset = frozenset({
    "machine learning", "ml", "deep learning", "neural network",
    "natural language processing", "nlp", "computer vision", "cv",
    "llm", "large language model", "gpt", "bert", "transformers",
    "pytorch", "tensorflow", "keras", "huggingface", "scikit-learn",
    "xgboost", "lightgbm", "catboost", "reinforcement learning",
    "generative ai", "diffusion", "rag", "langchain", "embeddings",
    "fine-tuning", "qlora", "lora", "mlops", "mlflow", "wandb",
    "feature engineering", "data science", "statistics", "bayesian",
    "onnx", "triton", "vllm", "tts", "speech recognition", "gans",
    "image classification", "object detection", "milvus", "bentoml",
    "weights & biases", "statistical modeling", "ai", "artificial intelligence",
})

_LEADERSHIP_KEYWORDS: frozenset = frozenset({
    "leadership", "management", "people management", "team lead",
    "engineering manager", "tech lead", "director", "vp", "principal",
    "staff engineer", "mentoring", "coaching", "hiring", "roadmap",
    "stakeholder", "cross-functional", "strategy", "org design",
    "executive", "head of",
})

_MANAGEMENT_TITLE_KEYWORDS: frozenset = frozenset({
    "manager", "director", "vp", "head", "lead", "principal",
    "chief", "president", "executive", "cto", "cio", "cdo",
})

_AI_ROLE_KEYWORDS: frozenset = frozenset({
    "machine learning", "ml", "ai", "artificial intelligence",
    "data science", "nlp", "computer vision", "deep learning",
    "llm", "research scientist", "applied scientist",
    "research engineer", "mlops", "data scientist",
})

# ---------------------------------------------------------------------------
# Seniority numeric map — higher value = more senior.
# Mirrors the SeniorityLevel enum ordering for ordinal encoding.
# ---------------------------------------------------------------------------

_SENIORITY_RANK: Dict[str, int] = {
    "intern": 0,
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "staff": 4,
    "principal": 5,
    "director": 6,
    "vp": 7,
    "c_level": 8,
}

# ---------------------------------------------------------------------------
# Degree level numeric map — higher value = higher academic credential.
# Mirrors _DEGREE_LEVEL_RANK in models.py for consistency.
# ---------------------------------------------------------------------------

_DEGREE_RANK: Dict[str, int] = {
    "high_school": 1,
    "diploma": 2,
    "associate": 3,
    "bachelor": 4,
    "master": 5,
    "mba": 6,
    "phd": 7,
    "postdoc": 8,
}

# ---------------------------------------------------------------------------
# FeatureGroup enum
# ---------------------------------------------------------------------------


class FeatureGroup(str, Enum):
    """Semantic grouping of all extracted features.

    The ranking engine uses this grouping to:
    - Apply group-level weights during scoring.
    - Ablate entire groups in controlled experiments.
    - Build group-specific sub-models (e.g., a skill-only ranker).

    Attributes:
        PROFILE:     Career trajectory, seniority, role breadth, and stability.
        SKILL:       Skill counts by category, diversity, quality, and entropy.
        EDUCATION:   Academic background, institutional tier, and certifications.
        BEHAVIORAL:  Platform engagement, availability, trust, and responsiveness.
        CAREER:      Tenure patterns, job-hopping index, and role transitions.
        SOCIAL:      External portfolio and professional network presence.
        INTERACTION: Cross-group product interaction terms (non-linear signals).
    """

    PROFILE = "profile"
    SKILL = "skill"
    EDUCATION = "education"
    BEHAVIORAL = "behavioral"
    CAREER = "career"
    SOCIAL = "social"
    INTERACTION = "interaction"


# ---------------------------------------------------------------------------
# Global feature registry
# ---------------------------------------------------------------------------

#: Authoritative map of every output feature name → its FeatureGroup.
#: The ranking engine reads this at startup to build its feature schema.
#: The ``FeatureEngineer.feature_importance_summary()`` method renders it
#: as a sorted DataFrame.
FEATURE_REGISTRY: Dict[str, FeatureGroup] = {

    # ── PROFILE ──────────────────────────────────────────────────────────
    # Self-reported or computed career trajectory signals.
    "years_experience":             FeatureGroup.PROFILE,
    "total_experience_months":      FeatureGroup.PROFILE,
    "current_role":                 FeatureGroup.PROFILE,   # seniority rank of current title
    "career_length_years":          FeatureGroup.PROFILE,
    "career_stability":             FeatureGroup.PROFILE,
    "promotion_count":              FeatureGroup.PROFILE,   # proxy promotion score (ordinal)
    "seniority":                    FeatureGroup.PROFILE,   # ordinal seniority rank [0–8]
    "employment_diversity":         FeatureGroup.PROFILE,
    "company_diversity":            FeatureGroup.PROFILE,   # distinct company size bands
    "industry_diversity":           FeatureGroup.PROFILE,

    # ── SKILL ─────────────────────────────────────────────────────────────
    # Skill breadth, depth, and quality aggregates.
    "total_skills":                 FeatureGroup.SKILL,
    "ai_skill_count":               FeatureGroup.SKILL,
    "backend_skill_count":          FeatureGroup.SKILL,
    "frontend_skill_count":         FeatureGroup.SKILL,
    "cloud_skill_count":            FeatureGroup.SKILL,
    "devops_skill_count":           FeatureGroup.SKILL,
    "leadership_skill_count":       FeatureGroup.SKILL,
    "average_skill_score":          FeatureGroup.SKILL,
    "max_skill_score":              FeatureGroup.SKILL,
    "skill_diversity":              FeatureGroup.SKILL,     # distinct SkillCategory count
    "skill_entropy":                FeatureGroup.SKILL,     # Shannon entropy of proficiency dist.
    "verified_skill_count":         FeatureGroup.SKILL,
    "expert_skill_count":           FeatureGroup.SKILL,
    "total_skill_endorsements":     FeatureGroup.SKILL,
    "avg_assessment_score":         FeatureGroup.SKILL,

    # ── EDUCATION ─────────────────────────────────────────────────────────
    # Academic qualification and certification signals.
    "highest_degree":               FeatureGroup.EDUCATION,  # ordinal degree rank [1–8]
    "education_tier":               FeatureGroup.EDUCATION,  # ordinal tier rank [0–4]
    "stem_degree":                  FeatureGroup.EDUCATION,  # 0 or 1
    "ai_certifications":            FeatureGroup.EDUCATION,  # count of AI/ML certs
    "certification_count":          FeatureGroup.EDUCATION,
    "education_count":              FeatureGroup.EDUCATION,  # number of education entries

    # ── BEHAVIORAL ────────────────────────────────────────────────────────
    # Platform engagement, trust, and job-search intent signals.
    "engagement_score":             FeatureGroup.BEHAVIORAL,
    "availability_score":           FeatureGroup.BEHAVIORAL,
    "verification_score":           FeatureGroup.BEHAVIORAL,
    "github_score":                 FeatureGroup.BEHAVIORAL,  # normalised [0, 1]
    "response_rate":                FeatureGroup.BEHAVIORAL,
    "notice_period":                FeatureGroup.BEHAVIORAL,  # days
    "profile_completeness":         FeatureGroup.BEHAVIORAL,
    "open_to_work":                 FeatureGroup.BEHAVIORAL,  # 0 or 1
    "interview_completion_rate":    FeatureGroup.BEHAVIORAL,
    "offer_acceptance_rate":        FeatureGroup.BEHAVIORAL,
    "days_since_active":            FeatureGroup.BEHAVIORAL,
    "recruiter_demand_score":       FeatureGroup.BEHAVIORAL,
    "profile_views_30d":            FeatureGroup.BEHAVIORAL,
    "saved_by_recruiters_30d":      FeatureGroup.BEHAVIORAL,

    # ── CAREER ────────────────────────────────────────────────────────────
    # Role tenure patterns, specialisation, and growth trajectory.
    "average_tenure":               FeatureGroup.CAREER,     # avg months per role
    "longest_tenure":               FeatureGroup.CAREER,     # months
    "number_of_jobs":               FeatureGroup.CAREER,     # total role count
    "ai_roles":                     FeatureGroup.CAREER,     # count of AI/ML roles
    "management_roles":             FeatureGroup.CAREER,     # count of mgmt roles
    "career_growth_score":          FeatureGroup.CAREER,
    "current_company_months":       FeatureGroup.CAREER,
    "ai_experience_months":         FeatureGroup.CAREER,
    "ai_experience_years":          FeatureGroup.CAREER,
    "current_role_is_ai":           FeatureGroup.CAREER,     # 0 or 1

    # ── SOCIAL ────────────────────────────────────────────────────────────
    # External professional presence (binary presence indicators).
    "github":                       FeatureGroup.SOCIAL,     # 0 or 1 (has active GitHub)
    "linkedin":                     FeatureGroup.SOCIAL,     # 0 or 1 (LinkedIn connected)
    "portfolio":                    FeatureGroup.SOCIAL,     # 0 or 1 (portfolio/Kaggle)
    "leetcode":                     FeatureGroup.SOCIAL,     # 0 or 1
    "kaggle":                       FeatureGroup.SOCIAL,     # 0 or 1

    # ── INTERACTION ───────────────────────────────────────────────────────
    # Non-linear cross-group product terms for boosted-tree and neural models.
    "experience_x_skill":           FeatureGroup.INTERACTION,
    "experience_x_behavior":        FeatureGroup.INTERACTION,
    "education_x_skill":            FeatureGroup.INTERACTION,
    "github_x_ai":                  FeatureGroup.INTERACTION,
}


# ---------------------------------------------------------------------------
# FeatureStatistics
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FeatureStatistics:
    """Aggregated run-time metrics from a feature extraction session.

    A single ``FeatureStatistics`` instance is held by ``FeatureEngineer``
    and accumulates across all ``extract()`` / ``extract_batch()`` calls made
    on that instance.  Instantiate a new ``FeatureEngineer`` to reset counters.

    Attributes:
        candidates_processed:   Total candidates submitted for extraction
                                (successes + failures).
        features_extracted:     Candidates that returned a complete feature dict.
        failed_extractions:     Candidates that raised an unhandled exception.
        total_elapsed_seconds:  Cumulative wall-clock extraction time.
    """

    candidates_processed: int = 0
    features_extracted: int = 0
    failed_extractions: int = 0
    total_elapsed_seconds: float = 0.0

    # ------------------------------------------------------------------
    # Derived metrics
    # ------------------------------------------------------------------

    @property
    def avg_extract_time_ms(self) -> float:
        """Average extraction time per candidate in milliseconds.

        Returns:
            Float milliseconds; ``0.0`` if no candidates have been processed.
        """
        if self.candidates_processed == 0:
            return 0.0
        return (self.total_elapsed_seconds / self.candidates_processed) * 1_000

    @property
    def throughput_rps(self) -> float:
        """Candidates processed per second (records-per-second).

        Returns:
            Float; ``0.0`` if no elapsed time has been recorded.
        """
        if self.total_elapsed_seconds <= 0:
            return 0.0
        return self.candidates_processed / self.total_elapsed_seconds

    @property
    def success_rate(self) -> float:
        """Fraction of candidates that extracted successfully.

        Returns:
            Float in [0.0, 1.0]; ``1.0`` if nothing has failed.
        """
        if self.candidates_processed == 0:
            return 1.0
        return self.features_extracted / self.candidates_processed

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary suitable for logging or JSON.

        Returns:
            Dict with all raw and derived metric fields.
        """
        return {
            "candidates_processed": self.candidates_processed,
            "features_extracted": self.features_extracted,
            "failed_extractions": self.failed_extractions,
            "total_elapsed_seconds": round(self.total_elapsed_seconds, 3),
            "avg_extract_time_ms": round(self.avg_extract_time_ms, 4),
            "throughput_rps": round(self.throughput_rps, 1),
            "success_rate": round(self.success_rate, 4),
        }

    def __repr__(self) -> str:
        return (
            f"FeatureStatistics("
            f"processed={self.candidates_processed:,}, "
            f"ok={self.features_extracted:,}, "
            f"failed={self.failed_extractions}, "
            f"avg={self.avg_extract_time_ms:.3f} ms, "
            f"throughput={self.throughput_rps:,.0f} rps, "
            f"success={self.success_rate:.1%})"
        )


# ---------------------------------------------------------------------------
# FeatureEngineer — main class
# ---------------------------------------------------------------------------


class FeatureEngineer:
    """Transform ``Candidate`` domain objects into numeric feature vectors.

    The extractor follows a strict two-phase pattern per candidate:

    **Phase 1 — Domain delegation**:
        Call ``candidate.feature_summary()`` exactly once.  This method lives
        in ``models.py`` and owns all domain-computed scalars (59 features).
        ``FeatureEngineer`` must not re-implement any logic already there.

    **Phase 2 — Augmentation**:
        Compute the ~30 engineered features that require iteration over nested
        collections (skills, career history, education) or cross-field
        arithmetic that is too ranking-specific for the domain layer.

    This class is **stateless between individual ``extract()`` calls**.
    The ``FeatureStatistics`` object accumulates across the lifetime of the
    instance; create a new ``FeatureEngineer`` to reset statistics.

    Args:
        groups: Optional ``frozenset`` of ``FeatureGroup`` values to include
            in the output.  ``None`` (default) includes all seven groups.
            Pass a subset to restrict output during ablation experiments:

            .. code-block:: python

                eng = FeatureEngineer(
                    groups=frozenset({FeatureGroup.SKILL, FeatureGroup.CAREER})
                )

    Examples:
        Streaming — O(1) heap per candidate::

            engineer = FeatureEngineer()
            for cand in parser.parse_stream(loader.stream_jsonl()):
                feature_dict = engineer.extract(cand)
                # write to downstream model or disk

        Batch — full DataFrame in one call::

            candidates = parser.parse_records(raw_records)[0]
            df = engineer.extract_dataframe(candidates)
            # df is ready for sklearn / LightGBM / XGBoost

        Stats after a run::

            print(engineer.stats)
            # FeatureStatistics(processed=100,000, ok=99,997, failed=3,
            #                   avg=0.185 ms, throughput=5,405 rps, success=100.0%)
    """

    def __init__(
        self,
        groups: Optional[frozenset] = None,
    ) -> None:
        self._groups: Optional[frozenset] = groups
        self.stats = FeatureStatistics()

    # ------------------------------------------------------------------
    # Public API — the four methods consumed by downstream stages
    # ------------------------------------------------------------------

    def extract(self, candidate: Candidate) -> Dict[str, Any]:
        """Extract the complete feature vector for a single candidate.

        This is the primary, streaming-compatible entry point.  It is safe
        to call from a generator loop without accumulating candidates in memory.

        Args:
            candidate: A fully parsed ``Candidate`` object.  The ``status``
                field should be ``CandidateStatus.VALID``; however, this is
                not enforced here — invalid candidates will produce degraded
                but structurally correct feature dicts.

        Returns:
            Flat dictionary mapping feature name → scalar value.  All values
            are Python primitives (``int``, ``float``, ``bool``) so they pass
            directly to NumPy, pandas, and scikit-learn without conversion.

        Raises:
            ValueError: If ``candidate`` is ``None``.
            Any exception raised inside ``_extract_all()`` is re-raised after
            being logged and counted in ``self.stats.failed_extractions``.
        """
        if candidate is None:
            raise ValueError("candidate must not be None")

        t0 = time.perf_counter()

        try:
            features = self._extract_all(candidate)
            elapsed = time.perf_counter() - t0
            self.stats.candidates_processed += 1
            self.stats.features_extracted += 1
            self.stats.total_elapsed_seconds += elapsed
            return features

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self.stats.candidates_processed += 1
            self.stats.failed_extractions += 1
            self.stats.total_elapsed_seconds += elapsed
            logger.warning(
                "Feature extraction failed for candidate %s: %s",
                getattr(candidate, "candidate_id", "<unknown>"),
                exc,
                exc_info=True,
            )
            raise

    def extract_batch(
        self,
        candidates: List[Candidate],
    ) -> List[Dict[str, Any]]:
        """Extract features for a batch of candidates.

        Failed extractions are **logged and skipped** — they do not interrupt
        the batch.  Inspect ``self.stats.failed_extractions`` afterwards to
        identify data-quality issues.

        Args:
            candidates: List of parsed ``Candidate`` objects.  The list may
                be arbitrarily large; the method iterates lazily.

        Returns:
            List of feature dicts in the same order as the input, excluding
            any candidates that failed extraction.
        """
        results: List[Dict[str, Any]] = []
        for cand in candidates:
            try:
                results.append(self.extract(cand))
            except Exception:
                pass  # Already logged and counted inside extract()
        return results

    def extract_stream(
        self,
        candidates: Iterator[Candidate],
    ) -> Generator[Dict[str, Any], None, None]:
        """Yield feature dicts one at a time from an iterator of candidates.

        Maintains **O(1) memory** — only one feature dict is live in heap
        at any time.  Designed for large-scale pipelines where all candidates
        cannot fit in RAM simultaneously.

        Args:
            candidates: Any iterator of ``Candidate`` objects; typically the
                output of ``CandidateParser.parse_stream(loader.stream_jsonl())``.

        Yields:
            One feature ``dict`` per successfully processed candidate.
            Failed extractions are skipped silently (already logged).

        Example::

            engineer = FeatureEngineer()
            for feat in engineer.extract_stream(parser.parse_stream(loader)):
                write_to_store(feat)
        """
        for cand in candidates:
            try:
                yield self.extract(cand)
            except Exception:
                pass  # Already logged and counted inside extract()

    def extract_dataframe(
        self,
        candidates: List[Candidate],
        *,
        drop_id: bool = False,
    ) -> pd.DataFrame:
        """Extract features for all candidates and return a pandas DataFrame.

        Internally calls ``extract_batch()`` and constructs the DataFrame in
        a single ``pd.DataFrame(rows)`` call to avoid repeated concatenation.
        Boolean columns are kept as Python ``int`` (0/1) for compatibility with
        gradient-boosted tree frameworks.

        Args:
            candidates: List of parsed ``Candidate`` objects.
            drop_id:    If ``True``, exclude ``candidate_id`` from the output.
                        Use this when the ID is set as the DataFrame index
                        by the caller.

        Returns:
            A ``pandas.DataFrame`` with one row per successfully extracted
            candidate and one column per feature.  ``candidate_id`` is
            included by default for downstream join operations.  Returns an
            empty DataFrame if all extractions fail.
        """
        rows = self.extract_batch(candidates)
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)

        if drop_id and "candidate_id" in df.columns:
            df = df.drop(columns=["candidate_id"])

        return df

    def feature_importance_summary(self) -> pd.DataFrame:
        """Return a catalogue of every registered feature with its group.

        Useful for:
        - Documentation generation.
        - Feature-selection tooling that needs the full feature schema.
        - Ablation experiment configuration.

        Returns:
            A ``pd.DataFrame`` with columns ``["feature", "group"]``,
            sorted by group then feature name alphabetically.
            When ``self._groups`` is set, only features belonging to the
            requested groups are included.
        """
        rows = [
            {"feature": name, "group": grp.value}
            for name, grp in FEATURE_REGISTRY.items()
            if self._groups is None or grp in self._groups
        ]
        return (
            pd.DataFrame(rows)
            .sort_values(["group", "feature"])
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # Core extraction orchestrator (private)
    # ------------------------------------------------------------------

    def _extract_all(self, c: Candidate) -> Dict[str, Any]:
        """Orchestrate all feature group extractors for one candidate.

        Called by ``extract()`` with timing and error accounting already
        handled by the caller.

        Phase 1: Calls ``c.feature_summary()`` once and stores the result.
        Phase 2: Passes the ``base`` dict to each group extractor in order.
                 Group extractors read from ``base`` and from ``c`` directly;
                 they never re-call any method already called in Phase 1.

        The INTERACTION group is always computed last because it consumes
        features computed by the five preceding groups.

        Args:
            c: A fully parsed ``Candidate`` object.

        Returns:
            Complete flat feature dictionary (all active groups merged).
        """
        # ── Phase 1: domain delegation — exactly one call per candidate ──
        base: Dict[str, Any] = c.feature_summary()

        # ── Phase 2: engineered feature augmentation ───────────────────
        features: Dict[str, Any] = {"candidate_id": base["candidate_id"]}

        if self._groups is None or FeatureGroup.PROFILE in self._groups:
            features.update(self._profile_features(c, base))

        if self._groups is None or FeatureGroup.SKILL in self._groups:
            features.update(self._skill_features(c, base))

        if self._groups is None or FeatureGroup.EDUCATION in self._groups:
            features.update(self._education_features(c, base))

        if self._groups is None or FeatureGroup.BEHAVIORAL in self._groups:
            features.update(self._behavioral_features(c, base))

        if self._groups is None or FeatureGroup.CAREER in self._groups:
            features.update(self._career_features(c, base))

        if self._groups is None or FeatureGroup.SOCIAL in self._groups:
            features.update(self._social_features(c, base))

        # INTERACTION must come last: it reads from all other groups.
        if self._groups is None or FeatureGroup.INTERACTION in self._groups:
            features.update(self._interaction_features(features))

        return features

    # ------------------------------------------------------------------
    # Feature group: PROFILE
    # ------------------------------------------------------------------

    def _profile_features(
        self,
        c: Candidate,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Extract profile-level career trajectory features.

        Reads the following from ``base`` (already computed by ``feature_summary()``):
        - ``years_experience``, ``total_experience_months``, ``career_stability``,
          ``seniority_level``, ``n_companies``.

        Computes additionally:
        - ``current_role``         — ordinal seniority rank of the current title [0–8].
        - ``career_length_years``  — career span in fractional years from months.
        - ``promotion_count``      — heuristic upward title-progression count.
        - ``seniority``            — ordinal seniority rank (numeric, not string).
        - ``employment_diversity`` — number of distinct EmploymentType values seen.
        - ``company_diversity``    — number of distinct company size bands seen.
        - ``industry_diversity``   — number of distinct industries seen.

        Args:
            c:    Fully parsed Candidate.
            base: Dict from ``candidate.feature_summary()``.

        Returns:
            Dict of PROFILE-group features.
        """
        seniority_rank: int = _SENIORITY_RANK.get(
            base.get("seniority_level", "junior"), 1
        )

        # career_length_years: total months → fractional years (float, 1 dp)
        career_length_years: float = round(base["total_experience_months"] / 12.0, 1)

        # Employment type diversity: count distinct EmploymentType values
        emp_types: Set[str] = {ch.employment_type.value for ch in c.career_history}
        employment_diversity: int = len(emp_types)

        # Company size diversity: count distinct headcount bands
        company_sizes: Set[str] = {
            ch.company_size for ch in c.career_history if ch.company_size
        }
        company_diversity: int = len(company_sizes)

        # Industry diversity: distinct industries (sourced from experience_summary
        # in base; experience_summary.industries is already deduplicated)
        # We cannot access es.industries directly from base, so we derive it from
        # career_history here, which is the same set computed in _build_experience_summary.
        industry_diversity: int = len({
            ch.industry for ch in c.career_history if ch.industry
        })

        # promotion_count: heuristic upward title-level transitions count
        promotion_count: int = _count_promotions(c.career_history)

        return {
            # From feature_summary() — forwarded with spec-conforming names.
            "years_experience":         base["years_experience"],
            "total_experience_months":  base["total_experience_months"],
            "career_stability":         round(base["career_stability"], 4),
            # Engineered
            "current_role":             seniority_rank,
            "career_length_years":      career_length_years,
            "promotion_count":          promotion_count,
            "seniority":                seniority_rank,
            "employment_diversity":     employment_diversity,
            "company_diversity":        company_diversity,
            "industry_diversity":       industry_diversity,
        }

    # ------------------------------------------------------------------
    # Feature group: SKILL
    # ------------------------------------------------------------------

    def _skill_features(
        self,
        c: Candidate,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Extract skill breadth, depth, and quality features.

        Iterates over ``c.skills`` exactly once to compute all per-skill
        aggregations, avoiding repeated list traversal.

        Reads from ``base``:
        - ``skill_count``, ``ai_skill_count``, ``verified_skill_count``,
          ``avg_skill_composite_score``, ``avg_assessment_score``,
          ``expert_skill_count``, ``total_skill_endorsements``.

        Computes additionally:
        - ``backend_skill_count``   — skills matching backend keyword set.
        - ``frontend_skill_count``  — skills matching frontend keyword set.
        - ``cloud_skill_count``     — skills matching cloud keyword set.
        - ``devops_skill_count``    — skills matching devops keyword set.
        - ``leadership_skill_count``— skills matching leadership keyword set.
        - ``max_skill_score``       — highest composite_score() across skills.
        - ``skill_diversity``       — number of distinct SkillCategory values.
        - ``skill_entropy``         — Shannon entropy of proficiency distribution.

        Args:
            c:    Fully parsed Candidate.
            base: Dict from ``candidate.feature_summary()``.

        Returns:
            Dict of SKILL-group features.
        """
        skills = c.skills

        # Counters accumulated in a single pass over skills.
        backend = 0
        frontend = 0
        cloud = 0
        devops = 0
        leadership = 0
        max_composite = 0.0
        categories_seen: Set[str] = set()
        prof_counter: Counter = Counter()

        for sk in skills:
            norm: str = sk.normalized_name()
            composite: float = sk.composite_score()
            if composite > max_composite:
                max_composite = composite

            # Category diversity — prefer the explicit category tag; fall back
            # to keyword-based inference when the taxonomy hasn't been applied.
            if sk.category is not None:
                categories_seen.add(sk.category.value)
            else:
                inferred = _infer_skill_category(norm)
                if inferred:
                    categories_seen.add(inferred)

            # Category-specific counts via keyword overlap.
            if _overlaps(norm, _BACKEND_KEYWORDS):
                backend += 1
            if _overlaps(norm, _FRONTEND_KEYWORDS):
                frontend += 1
            if _overlaps(norm, _CLOUD_KEYWORDS):
                cloud += 1
            if _overlaps(norm, _DEVOPS_KEYWORDS):
                devops += 1
            if _overlaps(norm, _LEADERSHIP_KEYWORDS):
                leadership += 1

            prof_counter[sk.proficiency.value] += 1

        # Skill entropy: Shannon entropy of the proficiency-level distribution.
        # High entropy → balanced beginner/intermediate/advanced/expert mix.
        # Low entropy → concentrated at one level (usually intermediate).
        skill_entropy: float = _shannon_entropy(list(prof_counter.values()))

        # Skill diversity: how many distinct skill categories the candidate covers.
        skill_diversity: int = len(categories_seen)

        # average_skill_score: delegate to feature_summary() (top-10 composite avg)
        # max_skill_score: computed from single pass above.
        avg_assess = base["avg_assessment_score"]
        if avg_assess < 0:
            avg_assess = 0.0  # sentinel -1 → 0.0 (no assessments taken)

        return {
            # Forwarded from domain (zero recomputation)
            "total_skills":             base["skill_count"],
            "ai_skill_count":           base["ai_skill_count"],
            "verified_skill_count":     base["verified_skill_count"],
            "average_skill_score":      round(base["avg_skill_composite_score"], 4),
            "avg_assessment_score":     round(avg_assess, 4),
            "expert_skill_count":       base["expert_skill_count"],
            "total_skill_endorsements": base["total_skill_endorsements"],
            # Engineered
            "backend_skill_count":      backend,
            "frontend_skill_count":     frontend,
            "cloud_skill_count":        cloud,
            "devops_skill_count":       devops,
            "leadership_skill_count":   leadership,
            "max_skill_score":          round(max_composite, 4),
            "skill_diversity":          skill_diversity,
            "skill_entropy":            round(skill_entropy, 4),
        }

    # ------------------------------------------------------------------
    # Feature group: EDUCATION
    # ------------------------------------------------------------------

    def _education_features(
        self,
        c: Candidate,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Extract academic background and certification features.

        All core values are sourced from ``base`` (domain-computed).
        This group simply renames fields to the spec-required names and
        casts booleans to int for numeric model compatibility.

        Reads from ``base``:
        - ``edu_degree_rank``, ``edu_tier_rank``, ``edu_is_stem``,
          ``cert_count``, ``ai_cert_count``, ``edu_count``.

        Args:
            c:    Fully parsed Candidate.
            base: Dict from ``candidate.feature_summary()``.

        Returns:
            Dict of EDUCATION-group features.
        """
        return {
            "highest_degree":       base["edu_degree_rank"],          # ordinal [1–8]
            "education_tier":       base["edu_tier_rank"],             # ordinal [0–4]
            "stem_degree":          int(base["edu_is_stem"]),          # bool → 0/1
            "ai_certifications":    base["ai_cert_count"],
            "certification_count":  base["cert_count"],
            "education_count":      base["edu_count"],
        }

    # ------------------------------------------------------------------
    # Feature group: BEHAVIORAL
    # ------------------------------------------------------------------

    def _behavioral_features(
        self,
        c: Candidate,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Extract platform engagement, trust, and availability features.

        Sentinel normalisation applied here:
        - ``days_since_active = -1`` → ``365`` (treat as maximally stale).
        - ``offer_acceptance_rate = -1`` → ``0.0`` (no offer history).
        - ``github_activity_score = -1`` → ``0.0`` (no GitHub account).

        All features are sourced from ``base``; no iteration over nested
        collections is required.

        Args:
            c:    Fully parsed Candidate.
            base: Dict from ``candidate.feature_summary()``.

        Returns:
            Dict of BEHAVIORAL-group features.
        """
        days_active: int = base["days_since_active"]
        if days_active < 0:
            days_active = 365   # sentinel -1 → treat as stale (1 year)

        oar: float = base["offer_acceptance_rate"]
        if oar < 0:
            oar = 0.0           # sentinel -1 → no history, assume 0

        github_raw: float = base["github_activity_score"]
        github_score: float = max(0.0, github_raw) / 100.0  # normalise [0, 1]

        return {
            "engagement_score":             round(base["engagement_score"], 4),
            "availability_score":           round(base["availability_score"], 4),
            "verification_score":           round(base["verification_score"], 4),
            "github_score":                 round(github_score, 4),
            "response_rate":                base["recruiter_response_rate"],
            "notice_period":                base["notice_period_days"],
            "profile_completeness":         round(base["profile_completeness"], 4),
            "open_to_work":                 int(base["open_to_work"]),
            "interview_completion_rate":    base["interview_completion_rate"],
            "offer_acceptance_rate":        round(oar, 4),
            "days_since_active":            days_active,
            "recruiter_demand_score":       round(base["recruiter_demand_score"], 4),
            "profile_views_30d":            base["profile_views_30d"],
            "saved_by_recruiters_30d":      base["saved_by_recruiters_30d"],
        }

    # ------------------------------------------------------------------
    # Feature group: CAREER
    # ------------------------------------------------------------------

    def _career_features(
        self,
        c: Candidate,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Extract role tenure patterns and career trajectory features.

        Iterates over ``c.career_history`` once to compute AI-role and
        management-role counts.  All other values are sourced from ``base``
        or derived with O(1) arithmetic.

        Reads from ``base``:
        - ``n_roles``, ``total_experience_months``, ``longest_tenure_months``,
          ``ai_experience_months``, ``ai_experience_years``,
          ``current_company_months``, ``seniority_level``.

        Computes additionally:
        - ``average_tenure``         — mean months per role.
        - ``ai_roles``               — count of career entries with AI/ML exposure.
        - ``management_roles``       — count of entries with management title keywords.
        - ``career_growth_score``    — composite heuristic [0, 1].
        - ``current_role_is_ai``     — whether the current/most-recent role is AI-related.

        Args:
            c:    Fully parsed Candidate.
            base: Dict from ``candidate.feature_summary()``.

        Returns:
            Dict of CAREER-group features.
        """
        n_roles: int = base["n_roles"]
        total_months: int = base["total_experience_months"]
        average_tenure: float = round(total_months / max(1, n_roles), 1)

        # Single pass over career history for role classification.
        ai_roles = 0
        management_roles = 0
        current_role_is_ai = 0

        for ch in c.career_history:
            if ch.is_ai_related():
                ai_roles += 1
            if any(kw in ch.title.lower() for kw in _MANAGEMENT_TITLE_KEYWORDS):
                management_roles += 1
            if ch.is_current_role and ch.is_ai_related():
                current_role_is_ai = 1

        # career_growth_score: composite of seniority, AI specialisation,
        # and industry breadth.  Seniority is weighted highest (45%) because
        # title progression is the strongest signal of career growth in the
        # tech labour market.
        seniority_rank: int = _SENIORITY_RANK.get(
            base.get("seniority_level", "junior"), 1
        )
        ai_fraction: float = ai_roles / max(1, n_roles)
        industry_breadth: float = min(
            len({ch.industry for ch in c.career_history if ch.industry}), 5
        ) / 5.0

        career_growth_score: float = round(
            0.45 * (seniority_rank / 8.0)
            + 0.35 * ai_fraction
            + 0.20 * industry_breadth,
            4,
        )

        return {
            # Forwarded from domain
            "longest_tenure":           base["longest_tenure_months"],
            "number_of_jobs":           n_roles,
            "ai_experience_months":     base["ai_experience_months"],
            "ai_experience_years":      round(base["ai_experience_years"], 2),
            "current_company_months":   base["current_company_months"],
            # Engineered
            "average_tenure":           average_tenure,
            "ai_roles":                 ai_roles,
            "management_roles":         management_roles,
            "career_growth_score":      career_growth_score,
            "current_role_is_ai":       current_role_is_ai,
        }

    # ------------------------------------------------------------------
    # Feature group: SOCIAL
    # ------------------------------------------------------------------

    def _social_features(
        self,
        c: Candidate,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Extract external professional presence indicators.

        All features are binary (0 or 1) representing the presence of
        a social/portfolio link or active account.

        Reads from ``base``:
        - ``has_github``, ``has_portfolio``, ``linkedin_connected``.

        Reads from ``c.social_links`` directly:
        - ``leetcode``, ``kaggle``.

        Args:
            c:    Fully parsed Candidate.
            base: Dict from ``candidate.feature_summary()``.

        Returns:
            Dict of SOCIAL-group features (all values are 0 or 1).
        """
        return {
            "github":    int(base["has_github"]),
            "linkedin":  int(base["linkedin_connected"]),
            "portfolio": int(base["has_portfolio"]),
            "leetcode":  int(bool(c.social_links.leetcode)),
            "kaggle":    int(bool(c.social_links.kaggle)),
        }

    # ------------------------------------------------------------------
    # Feature group: INTERACTION
    # ------------------------------------------------------------------

    def _interaction_features(
        self,
        f: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Compute cross-group non-linear interaction terms.

        Interaction terms are product combinations of features from
        different groups.  They allow gradient-boosted tree models and
        shallow neural rankers to capture multiplicative signal without
        requiring deep architecture.

        Must be called **after** all other groups are already in ``f``.

        Terms:
        - ``experience_x_skill``   — years_experience × average_skill_score
        - ``experience_x_behavior``— years_experience × engagement_score
        - ``education_x_skill``    — (highest_degree × education_tier) × average_skill_score
        - ``github_x_ai``          — github_score × ai_experience_years

        Args:
            f: Merged dict of all features computed so far (all groups
               except INTERACTION).  Uses ``.get()`` with sensible
               defaults so partial extractions don't raise KeyError.

        Returns:
            Dict of INTERACTION-group features (all float).
        """
        yrs: float = f.get("years_experience", 0.0)
        avg_skill: float = f.get("average_skill_score", 0.0)
        engagement: float = f.get("engagement_score", 0.0)
        highest_deg: int = f.get("highest_degree", 0)
        edu_tier: int = f.get("education_tier", 0)
        github_score: float = f.get("github_score", 0.0)   # already normalised [0, 1]
        ai_yrs: float = f.get("ai_experience_years", 0.0)

        return {
            "experience_x_skill":    round(yrs * avg_skill, 4),
            "experience_x_behavior": round(yrs * engagement, 4),
            "education_x_skill":     round((highest_deg * edu_tier) * avg_skill, 4),
            "github_x_ai":           round(github_score * ai_yrs, 4),
        }


# ---------------------------------------------------------------------------
# Module-level helper functions (private)
# ---------------------------------------------------------------------------


def _shannon_entropy(counts: List[int]) -> float:
    """Compute the Shannon entropy (base 2) of a count distribution.

    Used to measure how evenly distributed a candidate's skills are across
    proficiency levels.  High entropy means a balanced mix; low entropy
    means concentration at one level.

    Args:
        counts: List of non-negative integer category counts.

    Returns:
        Non-negative float entropy value in bits; ``0.0`` for a degenerate
        distribution (all mass on one category) or an empty list.
    """
    total = sum(counts)
    if total == 0:
        return 0.0
    entropy = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            entropy -= p * math.log2(p)
    return entropy


def _overlaps(normalized_name: str, keyword_set: frozenset) -> bool:
    """Test whether any keyword in a frozenset appears in a normalised name.

    Uses substring matching (``kw in normalized_name``) which handles
    multi-word skills like ``"machine learning"`` without tokenisation.

    Args:
        normalized_name: Lowercased, stripped skill name from
            ``Skill.normalized_name()``.
        keyword_set:     A module-level ``frozenset`` of keyword strings.

    Returns:
        ``True`` if at least one keyword matches.
    """
    return any(kw in normalized_name for kw in keyword_set)


def _infer_skill_category(normalized_name: str) -> Optional[str]:
    """Heuristically classify a skill into a SkillCategory value.

    Called only when ``skill.category`` is ``None``, i.e., the taxonomy
    enrichment step has not yet run.  Returns a ``SkillCategory.value``
    string (not the enum itself) for direct insertion into a set.

    Priority order mirrors the importance hierarchy in the ranking engine:
    AI_ML > CLOUD > DEVOPS > SOFTWARE_ENGINEERING.

    Args:
        normalized_name: Lowercased, stripped skill name.

    Returns:
        A ``SkillCategory`` value string, or ``None`` if unclassified.
    """
    if _overlaps(normalized_name, _AI_ML_KEYWORDS):
        return SkillCategory.AI_ML.value
    if _overlaps(normalized_name, _CLOUD_KEYWORDS):
        return SkillCategory.CLOUD.value
    if _overlaps(normalized_name, _DEVOPS_KEYWORDS):
        return SkillCategory.DEVOPS.value
    if _overlaps(normalized_name, _BACKEND_KEYWORDS):
        return SkillCategory.SOFTWARE_ENGINEERING.value
    if _overlaps(normalized_name, _FRONTEND_KEYWORDS):
        return SkillCategory.SOFTWARE_ENGINEERING.value
    return None


def _count_promotions(career_history: List[CareerHistory]) -> int:
    """Count the number of upward title-level transitions in career history.

    Iterates over career history from oldest to newest (dataset is stored
    most-recent-first, so we reverse it) and counts transitions where the
    title seniority rank increased.

    A promotion count of ``0`` does not mean no career growth — it may
    indicate lateral moves across companies rather than internal promotions.

    Args:
        career_history: List of ``CareerHistory`` entries (most-recent-first).

    Returns:
        Non-negative integer count of upward title transitions.
        Returns ``0`` if fewer than 2 roles exist.
    """
    if len(career_history) < 2:
        return 0

    def _title_rank(title: str) -> int:
        t = title.lower()
        for kw, rank in (
            ("chief", 8), ("vp", 7), ("director", 6), ("principal", 5),
            ("staff", 4), ("senior", 3), ("lead", 3),
            ("mid", 2), ("junior", 1), ("intern", 0),
        ):
            if kw in t:
                return rank
        return 2  # Default: assume mid-level when title is ambiguous

    # Reverse so we go from oldest to newest role.
    ranks = [_title_rank(ch.title) for ch in reversed(career_history)]
    return sum(1 for i in range(1, len(ranks)) if ranks[i] > ranks[i - 1])


def _promotion_proxy_score(career_history: List[CareerHistory]) -> float:
    """Estimate the fraction of career role transitions that were upward.

    This is the normalised version of ``_count_promotions``, suitable for
    use as a continuous feature.  ``1.0`` means every transition was a
    promotion; ``0.0`` means entirely lateral or declining.

    Args:
        career_history: List of ``CareerHistory`` entries (most-recent-first).

    Returns:
        Float in [0.0, 1.0]; ``0.0`` if fewer than 2 roles.
    """
    if len(career_history) < 2:
        return 0.0
    promotions = _count_promotions(career_history)
    transitions = len(career_history) - 1
    return round(promotions / transitions, 4) if transitions > 0 else 0.0


# ---------------------------------------------------------------------------
# Self-test entry point
# Run directly:  python src/preprocessing/feature_engineering.py
#                python -m src.preprocessing.feature_engineering
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.core.models import Candidate

    _RAW = {
        "candidate_id": "CAND_SELFTEST_001",
        "profile": {
            "anonymized_name": "Demo Candidate",
            "headline": "Senior ML Engineer",
            "summary": "8 years of ML engineering across LLMs and MLOps.",
            "location": "Bengaluru",
            "country": "India",
            "years_of_experience": 8.0,
            "current_title": "Senior ML Engineer",
            "current_company": "TalentIQ Demo",
            "current_company_size": "1001-5000",
            "current_industry": "Technology",
        },
        "career_history": [
            {
                "company": "TalentIQ Demo", "title": "Senior ML Engineer",
                "industry": "Technology", "company_size": "1001-5000",
                "start_date": "2020-01-01", "end_date": None,
                "duration_months": 60, "is_current": True,
                "description": "LLM fine-tuning, PyTorch, MLflow, RAG",
            },
            {
                "company": "StartupAI", "title": "ML Engineer",
                "industry": "Fintech", "company_size": "51-200",
                "start_date": "2017-06-01", "end_date": "2019-12-31",
                "duration_months": 30, "is_current": False,
                "description": "NLP classifiers, data pipelines",
            },
        ],
        "skills": [
            {"name": "PyTorch", "proficiency": "expert", "endorsements": 45, "duration_months": 36},
            {"name": "Machine Learning", "proficiency": "expert", "endorsements": 60, "duration_months": 60},
            {"name": "Python", "proficiency": "advanced", "endorsements": 80, "duration_months": 96},
            {"name": "AWS", "proficiency": "intermediate", "endorsements": 10, "duration_months": 24},
            {"name": "Docker", "proficiency": "intermediate", "endorsements": 8, "duration_months": 18},
            {"name": "React", "proficiency": "beginner", "endorsements": 2, "duration_months": 6},
        ],
        "education": [
            {
                "institution": "IIT Bombay", "degree": "M.Tech",
                "field_of_study": "Computer Science", "start_year": 2013,
                "end_year": 2015, "grade": "9.0 CGPA", "tier": "tier_1",
            }
        ],
        "certifications": [
            {"name": "AWS Machine Learning Specialty", "issuer": "Amazon", "year": 2022},
        ],
        "languages": [{"language": "English", "proficiency": "professional"}],
        "redrob_signals": {
            "profile_completeness_score": 92.0,
            "signup_date": "2020-01-15",
            "last_active_date": "2026-06-24",
            "open_to_work_flag": True,
            "profile_views_received_30d": 85,
            "applications_submitted_30d": 3,
            "recruiter_response_rate": 0.85,
            "avg_response_time_hours": 4.0,
            "skill_assessment_scores": {"PyTorch": 88.0, "Machine Learning": 92.0},
            "connection_count": 450,
            "endorsements_received": 210,
            "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 40, "max": 55},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": 76.0,
            "search_appearance_30d": 320,
            "saved_by_recruiters_30d": 12,
            "interview_completion_rate": 0.95,
            "offer_acceptance_rate": 0.80,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
        "social_links": {
            "github": "https://github.com/demo",
            "linkedin": "https://linkedin.com/in/demo",
            "portfolio": None,
            "kaggle": "https://kaggle.com/demo",
            "leetcode": "https://leetcode.com/demo",
        },
        "projects": [],
    }

    _cand = Candidate.from_dict(_RAW)
    _eng  = FeatureEngineer()
    _feat = _eng.extract(_cand)

    print("=" * 60)
    print("  TalentIQ \u2014 FeatureEngineer Self-Test")
    print("=" * 60)
    print(f"  Candidate ID     : {_feat['candidate_id']}")
    print(f"  Features total   : {len(_feat)}")
    print()
    _groups = {g: [] for g in FeatureGroup}
    for _k, _v in _feat.items():
        if _k == "candidate_id":
            continue
        _grp = FEATURE_REGISTRY.get(_k)
        if _grp:
            _groups[_grp].append((_k, _v))

    for _grp, _items in _groups.items():
        print(f"  [{_grp.value.upper()}]")
        for _k, _v in sorted(_items):
            print(f"    {_k:<35s}: {_v}")
        print()

    print(f"  Statistics: {_eng.stats}")
    print("=" * 60)

