"""
src/ranking/job_parser.py
==========================
Deep-understanding job description parser for the TalentIQ ranking pipeline.

Responsibility
--------------
Transform an unstructured job description (from a .docx, .md, or .txt file,
or a raw string) into a rich, structured ``JobProfile`` that encodes what a
recruiter is *actually* looking for — beyond surface-level keyword extraction.

This module is the **exclusive** source of structured job context for:
- ``semantic_matching.py``  — consumes ``JobProfile.embedding_text``
- ``hybrid_scoring.py``     — consumes required/preferred skills, experience
                               bounds, and importance weights
- ``ranking_engine.py``     — consumes must_have, nice_to_have, and
                               penalty_signals for score adjustment

Parsing pipeline (10 steps)
-----------------------------
1. Document reading     — .docx / .md / .txt → clean Unicode text
2. Section detection    — heuristic heading pattern → labeled text buckets
3. Skill extraction     — keyword matching against layered taxonomy
4. Taxonomy expansion   — parent → child skill inference
5. Requirement parsing  — experience bounds, degree, industry, company type
6. Responsibility normalization — paragraph → verb-anchored action phrases
7. Soft skill detection — communication, leadership, ownership, …
8. Recruiter signal inference — must_have / nice_to_have / bonus / penalty
9. Embedding text assembly — signal-dense, marketing-free canonical text
10. Validation & deduplication — deterministic sort, sentinel checks

Design rules
------------
- Every taxonomy, keyword set, and section pattern lives in a module-level
  constant.  No hardcoded strings inside parsing methods.
- All classes use ``@dataclass(slots=True)`` for memory efficiency.
- ``JobParser`` is stateless between ``parse_*`` calls; the ``statistics``
  attribute accumulates across the lifetime of the instance.
- The public API is stable: downstream modules import ``JobProfile`` and
  call ``JobParser.parse_text()`` / ``parse_docx()`` / ``parse_markdown()``.
- Parsing a normal JD (2 000–5 000 words) takes well under 300 ms.
- ``python-docx`` and ``markdown`` are soft dependencies; ``ImportError``
  produces a descriptive message rather than a hard crash.

Performance targets
-------------------
- <300 ms per job description on a single CPU core.
- No external API calls; all extraction is local regex + dict lookup.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Path bootstrap
# Ensures the project root (TalentIQ/) is on sys.path before any `src.*`
# import fires.  This makes the file runnable in three ways without change:
#   python src/ranking/job_parser.py          ← direct script execution
#   python -m src.ranking.job_parser          ← module invocation
#   from src.ranking.job_parser import …      ← library import (normal case)
# Uses private names to avoid polluting the module's public namespace.
# ---------------------------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from src.core.exceptions import ParserError
from src.core.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class ImportanceLevel(str, Enum):
    """Importance level of a requirement or skill inside a JD.

    Attributes:
        CRITICAL:  Candidate disqualified if absent ("must have X years").
        REQUIRED:  Explicitly required; strong signal against absent candidates.
        PREFERRED: "Nice to have" or "plus" — boosts score if present.
        BONUS:     Differentiator that materially lifts score.
        OPTIONAL:  Mentioned but not weighted in scoring.
    """

    CRITICAL = "critical"
    REQUIRED = "required"
    PREFERRED = "preferred"
    BONUS = "bonus"
    OPTIONAL = "optional"


class RequirementType(str, Enum):
    """Semantic type of a structured requirement.

    Attributes:
        EXPERIENCE:   Years or months of professional experience.
        EDUCATION:    Academic degree or equivalent.
        CERTIFICATION:Professional certification.
        DOMAIN:       Industry or domain knowledge.
        COMPANY_TYPE: Type of previous employer (startup, enterprise, …).
        WORK_MODE:    Remote / hybrid / onsite preference.
        LANGUAGE:     Human language requirement.
        SKILL:        Specific technical or soft skill.
    """

    EXPERIENCE = "experience"
    EDUCATION = "education"
    CERTIFICATION = "certification"
    DOMAIN = "domain"
    COMPANY_TYPE = "company_type"
    WORK_MODE = "work_mode"
    LANGUAGE = "language"
    SKILL = "skill"


class SkillImportance(str, Enum):
    """How prominently a skill is featured in the JD.

    Attributes:
        MUST_HAVE:   Appears in a "Required" / "Must Have" section.
        NICE_TO_HAVE:Appears in a "Preferred" / "Nice to Have" section.
        BONUS:       Explicitly labelled as a differentiator or bonus.
        INFERRED:    Inferred from context or taxonomy expansion.
    """

    MUST_HAVE = "must_have"
    NICE_TO_HAVE = "nice_to_have"
    BONUS = "bonus"
    INFERRED = "inferred"


class EmploymentTypeJP(str, Enum):
    """Employment type as described in a job description.

    Attributes:
        FULL_TIME:     Standard full-time position.
        PART_TIME:     Part-time arrangement.
        CONTRACT:      Fixed-term or project-based contract.
        FREELANCE:     Independent / self-directed engagement.
        INTERNSHIP:    Student or early-career internship.
    """

    FULL_TIME = "full_time"
    PART_TIME = "part_time"
    CONTRACT = "contract"
    FREELANCE = "freelance"
    INTERNSHIP = "internship"


class EducationLevel(str, Enum):
    """Minimum or preferred academic qualification level.

    Attributes:
        HIGH_SCHOOL:  Secondary school diploma.
        DIPLOMA:      Post-secondary vocational diploma.
        ASSOCIATE:    Two-year associate degree.
        BACHELOR:     Four-year undergraduate (B.Tech, B.E., B.Sc., …).
        MASTER:       Graduate master's degree (M.Tech, M.S., …).
        MBA:          Master of Business Administration.
        PHD:          Doctor of Philosophy or equivalent.
        ANY:          No specific degree requirement stated.
    """

    HIGH_SCHOOL = "high_school"
    DIPLOMA = "diploma"
    ASSOCIATE = "associate"
    BACHELOR = "bachelor"
    MASTER = "master"
    MBA = "mba"
    PHD = "phd"
    ANY = "any"


# ---------------------------------------------------------------------------
# Module-level taxonomy constants
# All taxonomy is data, never logic.  Adding new skills = adding a new entry.
# ---------------------------------------------------------------------------

#: Programming language → related frameworks, libraries, patterns.
_LANG_TAXONOMY: Dict[str, List[str]] = {
    "python": [
        "fastapi", "flask", "django", "rest", "microservices", "celery",
        "pydantic", "sqlalchemy", "pytest", "asyncio", "uvicorn",
    ],
    "java": [
        "spring", "spring boot", "hibernate", "maven", "gradle",
        "junit", "microservices", "rest",
    ],
    "javascript": [
        "node.js", "express", "react", "vue", "angular", "next.js",
        "typescript", "webpack", "jest", "graphql",
    ],
    "typescript": ["react", "next.js", "angular", "node.js", "jest"],
    "golang": ["grpc", "rest", "microservices", "kubernetes"],
    "rust": ["webassembly", "tokio", "actix"],
    "scala": ["spark", "akka", "kafka"],
    "c++": ["cuda", "onnx runtime", "embedded systems"],
    "r": ["tidyverse", "ggplot2", "shiny", "caret"],
    "sql": ["postgresql", "mysql", "sqlite", "dbt", "snowflake"],
}

#: Machine learning → sub-frameworks, techniques, tooling.
_ML_TAXONOMY: Dict[str, List[str]] = {
    "machine learning": [
        "pytorch", "tensorflow", "keras", "scikit-learn", "xgboost",
        "lightgbm", "catboost", "mlflow", "wandb", "weights & biases",
        "feature engineering", "model evaluation", "cross-validation",
    ],
    "deep learning": [
        "pytorch", "tensorflow", "keras", "cnn", "rnn", "lstm",
        "transformer", "attention mechanism", "batch normalization",
    ],
    "nlp": [
        "huggingface", "transformers", "bert", "gpt", "spacy", "nltk",
        "text classification", "ner", "sentiment analysis",
        "question answering", "summarization",
    ],
    "computer vision": [
        "opencv", "pillow", "torchvision", "yolo", "detectron2",
        "image segmentation", "object detection", "image classification",
    ],
    "mlops": [
        "mlflow", "kubeflow", "airflow", "feature store", "model registry",
        "model monitoring", "data versioning", "dvc", "bentoml", "triton",
    ],
    "reinforcement learning": [
        "rl", "openai gym", "stable-baselines3", "policy gradient",
        "dqn", "ppo", "reward shaping",
    ],
    "statistical modeling": [
        "bayesian inference", "a/b testing", "hypothesis testing",
        "regression", "time series", "forecasting", "scipy", "statsmodels",
    ],
}

#: LLM / Generative AI → sub-skills and technologies.
_LLM_TAXONOMY: Dict[str, List[str]] = {
    "llm": [
        "prompt engineering", "rag", "fine-tuning", "lora", "qlora",
        "inference", "embeddings", "sentence transformers", "langchain",
        "llamaindex", "openai api", "anthropic", "cohere", "mistral",
        "instruction tuning", "chain of thought", "in-context learning",
    ],
    "generative ai": [
        "llm", "diffusion models", "gans", "vae", "stable diffusion",
        "dall-e", "midjourney api", "text-to-image", "text-to-speech",
    ],
    "rag": [
        "vector database", "faiss", "milvus", "pinecone", "qdrant",
        "chroma", "weaviate", "embeddings", "chunking", "retrieval",
        "reranking",
    ],
    "fine-tuning": [
        "lora", "qlora", "peft", "instruction tuning", "rlhf",
        "huggingface", "transformers", "deepspeed", "fsdp",
    ],
}

#: Vector database → specific solutions.
_VECTOR_DB_TAXONOMY: Dict[str, List[str]] = {
    "vector database": ["faiss", "milvus", "pinecone", "qdrant", "chroma", "weaviate"],
    "faiss": ["vector search", "ann", "approximate nearest neighbor"],
    "milvus": ["vector search", "ann"],
    "pinecone": ["managed vector search", "embeddings"],
    "qdrant": ["vector search", "filtering"],
    "chroma": ["embedding store", "local vector search"],
}

#: Cloud platform → services.
_CLOUD_TAXONOMY: Dict[str, List[str]] = {
    "aws": [
        "s3", "ec2", "lambda", "sagemaker", "ecs", "eks", "fargate",
        "rds", "dynamodb", "cloudformation", "iam", "vpc", "api gateway",
        "bedrock",
    ],
    "gcp": [
        "bigquery", "cloud run", "gke", "vertex ai", "cloud storage",
        "cloud functions", "dataflow", "pub/sub", "cloud sql",
    ],
    "azure": [
        "azure ml", "aks", "azure functions", "cosmos db", "blob storage",
        "azure openai", "cognitive services", "azure data factory",
    ],
    "google cloud": ["gcp", "bigquery", "vertex ai", "cloud run"],
}

#: DevOps / Platform → tooling.
_DEVOPS_TAXONOMY: Dict[str, List[str]] = {
    "docker": ["containerization", "docker compose", "dockerfile"],
    "kubernetes": ["k8s", "helm", "argo cd", "istio", "service mesh"],
    "ci/cd": [
        "github actions", "gitlab ci", "jenkins", "circleci", "travis ci",
        "argocd", "spinnaker",
    ],
    "terraform": ["infrastructure as code", "iac", "pulumi", "cloudformation"],
    "observability": [
        "prometheus", "grafana", "datadog", "newrelic", "elk stack",
        "jaeger", "opentelemetry", "fluentd", "loki",
    ],
}

#: Database → specific technologies.
_DB_TAXONOMY: Dict[str, List[str]] = {
    "database": [
        "postgresql", "mysql", "mongodb", "redis", "cassandra",
        "elasticsearch", "dynamodb", "sqlite", "neo4j",
    ],
    "postgresql": ["sql", "rdbms", "psycopg2"],
    "mongodb": ["nosql", "pymongo"],
    "elasticsearch": ["search", "kibana", "logstash", "lucene"],
    "redis": ["caching", "pub/sub", "in-memory database"],
    "snowflake": ["data warehouse", "sql", "dbt"],
    "databricks": ["spark", "delta lake", "lakehouse"],
}

#: Search / analytics technologies.
_SEARCH_ANALYTICS_TAXONOMY: Dict[str, List[str]] = {
    "elasticsearch": ["lucene", "kibana", "full-text search", "opensearch"],
    "opensearch": ["elasticsearch", "full-text search"],
    "spark": ["pyspark", "hadoop", "scala", "databricks"],
    "kafka": ["event streaming", "pub/sub", "confluent", "flink"],
    "airflow": ["dag", "pipeline orchestration", "etl"],
    "dbt": ["data transformation", "sql", "data modeling"],
}

#: Monitoring / logging platforms.
_MONITORING_TAXONOMY: Dict[str, List[str]] = {
    "prometheus": ["metrics", "alerting", "time series"],
    "grafana": ["dashboards", "visualization"],
    "datadog": ["apm", "logging", "metrics", "tracing"],
    "newrelic": ["apm", "observability"],
    "sentry": ["error tracking", "performance monitoring"],
}

#: Combined master taxonomy — all parents → children.
_MASTER_TAXONOMY: Dict[str, List[str]] = {
    **_LANG_TAXONOMY,
    **_ML_TAXONOMY,
    **_LLM_TAXONOMY,
    **_VECTOR_DB_TAXONOMY,
    **_CLOUD_TAXONOMY,
    **_DEVOPS_TAXONOMY,
    **_DB_TAXONOMY,
    **_SEARCH_ANALYTICS_TAXONOMY,
    **_MONITORING_TAXONOMY,
}

# Pre-built reverse index: child → parents (for taxonomy expansion).
_TAXONOMY_REVERSE: Dict[str, List[str]] = {}
for _parent, _children in _MASTER_TAXONOMY.items():
    for _child in _children:
        _TAXONOMY_REVERSE.setdefault(_child, []).append(_parent)

# ---------------------------------------------------------------------------
# Section detection patterns
# ---------------------------------------------------------------------------

#: Ordered list of (section_name, compiled_regex) pairs.
#: First match wins.  Order matters for ambiguous headings.
_SECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("must_have",       re.compile(r"must[\s\-]?have|absolutely required|hard requirements?", re.I)),
    ("nice_to_have",    re.compile(r"nice[\s\-]?to[\s\-]?have|good[\s\-]?to[\s\-]?have|plus|bonus", re.I)),
    ("responsibilities",re.compile(r"responsibilit|what you.ll do|day.to.day|key duties|about the role|your role|what you will do", re.I)),
    ("requirements",    re.compile(r"requirement|minimum qual|basic qual|what we.re looking for|we require|you must|essential", re.I)),
    ("preferred",       re.compile(r"preferred|desired|ideal|advantageous|would be a plus|optional qual", re.I)),
    ("tech_stack",      re.compile(r"tech stack|technologies|tools|stack|platforms|our stack", re.I)),
    ("skills",          re.compile(r"skill|competenc|expertise|proficienc", re.I)),
    ("about_you",       re.compile(r"about you|who you are|you should|you will|ideal candidate", re.I)),
    ("qualifications",  re.compile(r"qualification|education|academic|degree", re.I)),
    ("benefits",        re.compile(r"benefit|perk|compensation|salary|package|we offer|what we offer", re.I)),
    ("about_company",   re.compile(r"about us|who we are|our company|our mission|company overview", re.I)),
]

# ---------------------------------------------------------------------------
# Recruiter signal patterns
# ---------------------------------------------------------------------------

#: Positive context patterns → (signal_type, signal_value).
_BONUS_SIGNAL_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"startup experience|fast.paced startup|early.stage", re.I),   "startup_background"),
    (re.compile(r"open.source|open source contribution", re.I),                "open_source_contributor"),
    (re.compile(r"published research|published paper|arxiv|acl|neurips|icml", re.I), "research_publication"),
    (re.compile(r"phd (preferred|is a plus)|doctorate preferred", re.I),       "phd_preferred"),
    (re.compile(r"kaggle|hackathon|competitive programming", re.I),             "competitive_background"),
    (re.compile(r"led a team|managed a team|team lead", re.I),                 "team_leadership"),
    (re.compile(r"patent|inventor|inventorship", re.I),                        "patent_holder"),
]

#: Penalty signal patterns → (signal_type, signal_value).
_PENALTY_SIGNAL_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"production experience required|production.grade|enterprise scale", re.I), "academic_only"),
    (re.compile(r"customer.facing|client.facing|external.facing", re.I),                    "research_only"),
    (re.compile(r"no fully remote|on.?site required|must be in office|in.person", re.I),   "remote_only"),
    (re.compile(r"5\+?\s*years?.{0,20}required|7\+?\s*years|10\+?\s*years", re.I),         "low_experience"),
    (re.compile(r"series [abc]|funded startup|well.funded", re.I),                          "pre_revenue_only"),
    (re.compile(r"top.tier university|ivy league|iit|nit required", re.I),                  "non_tier1_education"),
]

# ---------------------------------------------------------------------------
# Soft skill patterns
# ---------------------------------------------------------------------------

_SOFT_SKILL_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"leadership|lead\b|leads\b", re.I),                    "leadership"),
    (re.compile(r"ownership|owner\b|take ownership", re.I),             "ownership"),
    (re.compile(r"communic|collaboration|collaborate|work with teams?", re.I), "communication"),
    (re.compile(r"mentor|coach|guide junior", re.I),                    "mentoring"),
    (re.compile(r"problem.solving|analytical|diagnos|debug", re.I),     "problem_solving"),
    (re.compile(r"cross.functional|cross functional|cross.team", re.I), "cross_functional"),
    (re.compile(r"customer.facing|client.facing|stakeholder", re.I),   "customer_facing"),
    (re.compile(r"innovat|creative|experiment|research.minded", re.I),  "innovation"),
    (re.compile(r"fast.paced|move fast|startup mindset", re.I),        "adaptability"),
    (re.compile(r"detail.oriented|attention to detail", re.I),          "attention_to_detail"),
    (re.compile(r"self.starter|self-motivated|independent", re.I),      "self_directed"),
    (re.compile(r"data.driven|metrics.driven|kpi|okr", re.I),           "data_driven"),
]

# ---------------------------------------------------------------------------
# Skill keyword sets (used in extraction step)
# ---------------------------------------------------------------------------

_ALL_SKILL_TERMS: FrozenSet[str] = frozenset({
    # ── Languages ───────────────────────────────────────────────────────
    "python", "java", "javascript", "typescript", "golang", "go", "rust",
    "c++", "c#", "scala", "ruby", "php", "kotlin", "swift", "r",
    # ── ML / AI ─────────────────────────────────────────────────────────
    "machine learning", "ml", "deep learning", "neural network",
    "nlp", "natural language processing", "computer vision", "cv",
    "reinforcement learning", "rl", "statistical modeling", "statistics",
    "bayesian", "feature engineering", "model training", "mlops",
    "pytorch", "tensorflow", "keras", "scikit-learn", "xgboost",
    "lightgbm", "catboost", "sklearn", "huggingface", "transformers",
    "bert", "gpt", "llama", "mistral", "claude", "gemini",
    "mlflow", "wandb", "weights & biases", "kubeflow", "bentoml",
    "triton", "onnx", "deepspeed", "fsdp", "vllm",
    # ── LLM / GenAI ─────────────────────────────────────────────────────
    "llm", "large language model", "generative ai", "gen ai",
    "prompt engineering", "rag", "fine-tuning", "fine tuning", "lora",
    "qlora", "peft", "rlhf", "instruction tuning", "embeddings",
    "sentence transformers", "langchain", "llamaindex", "openai",
    "anthropic", "cohere", "chain of thought", "in-context learning",
    # ── Vector DBs ──────────────────────────────────────────────────────
    "vector database", "faiss", "milvus", "pinecone", "qdrant", "chroma",
    "weaviate", "ann", "approximate nearest neighbor",
    # ── Cloud ────────────────────────────────────────────────────────────
    "aws", "gcp", "azure", "google cloud", "sagemaker", "vertex ai",
    "azure ml", "bedrock", "s3", "ec2", "lambda", "cloud functions",
    "cloud run", "bigquery", "cloud storage",
    # ── DevOps ───────────────────────────────────────────────────────────
    "docker", "kubernetes", "k8s", "helm", "ci/cd", "github actions",
    "gitlab ci", "jenkins", "terraform", "pulumi", "argocd", "istio",
    "prometheus", "grafana", "datadog", "newrelic", "elk stack",
    "opentelemetry", "observability",
    # ── Databases ────────────────────────────────────────────────────────
    "sql", "postgresql", "mysql", "mongodb", "redis", "cassandra",
    "elasticsearch", "opensearch", "dynamodb", "neo4j", "sqlite",
    "snowflake", "databricks", "dbt", "bigquery",
    # ── Data / Streaming ─────────────────────────────────────────────────
    "spark", "pyspark", "kafka", "airflow", "hadoop", "flink",
    "delta lake", "data warehouse", "etl", "data pipeline",
    # ── Frameworks / APIs ─────────────────────────────────────────────────
    "fastapi", "flask", "django", "spring", "spring boot", "express",
    "graphql", "rest", "grpc", "microservices", "rest api",
    # ── Frontend ──────────────────────────────────────────────────────────
    "react", "vue", "angular", "next.js", "svelte", "html", "css",
    # ── Mobile ────────────────────────────────────────────────────────────
    "ios", "android", "react native", "flutter",
    # ── Monitoring ────────────────────────────────────────────────────────
    "prometheus", "grafana", "datadog", "newrelic", "sentry", "jaeger",
    # ── Search ────────────────────────────────────────────────────────────
    "elasticsearch", "opensearch", "solr", "lucene",
    # ── Testing ───────────────────────────────────────────────────────────
    "pytest", "unit testing", "integration testing", "tdd", "bdd",
    # ── Other ─────────────────────────────────────────────────────────────
    "git", "github", "gitlab", "linux", "bash", "shell scripting",
    "system design", "distributed systems", "concurrency",
    "data structures", "algorithms", "api design", "event driven",
})

# ---------------------------------------------------------------------------
# Experience extraction patterns
# ---------------------------------------------------------------------------

_EXP_PATTERNS: List[re.Pattern] = [
    re.compile(r"(\d+)\s*\+?\s*(?:to|\-|–)\s*(\d+)\s*years?", re.I),   # "3-5 years"
    re.compile(r"(\d+)\s*\+\s*years?", re.I),                           # "5+ years"
    re.compile(r"minimum\s+(\d+)\s+years?", re.I),                      # "minimum 3 years"
    re.compile(r"at\s+least\s+(\d+)\s+years?", re.I),                   # "at least 3 years"
    re.compile(r"(\d+)\s+years?(?:\s+of)?\s+experience", re.I),         # "5 years of experience"
    re.compile(r"experience(?:\s+of)?\s+(\d+)\s+years?", re.I),         # "experience of 5 years"
]

# ---------------------------------------------------------------------------
# Education extraction patterns
# ---------------------------------------------------------------------------

_DEGREE_PATTERNS: List[Tuple[re.Pattern, EducationLevel]] = [
    (re.compile(r"\bph\.?d\.?\b|doctorate|doctor of", re.I),             EducationLevel.PHD),
    (re.compile(r"\bmba\b|master of business", re.I),                     EducationLevel.MBA),
    (re.compile(r"\bmaster.?s?\b|\bm\.tech\b|\bm\.e\b|\bm\.s\.?\b|\bmsc\b|graduate degree", re.I), EducationLevel.MASTER),
    (re.compile(r"\bbachelor.?s?\b|\bb\.tech\b|\bb\.e\b|\bb\.sc\b|\bundergraduate\b|\bbsc\b", re.I), EducationLevel.BACHELOR),
    (re.compile(r"\basso?ciate\b|\ba\.a\.\b|\ba\.s\.\b", re.I),           EducationLevel.ASSOCIATE),
    (re.compile(r"\bdiploma\b|\bpolytechnic\b", re.I),                     EducationLevel.DIPLOMA),
    (re.compile(r"\bhigh school\b|\bhsc\b|\bssc\b|\b12th\b|\bsecondary\b",re.I), EducationLevel.HIGH_SCHOOL),
]

# ---------------------------------------------------------------------------
# Responsibility normalisation
# ---------------------------------------------------------------------------

_RESPONSIBILITY_STOP_WORDS: FrozenSet[str] = frozenset({
    "the", "a", "an", "and", "or", "with", "in", "to", "for", "of",
    "on", "is", "are", "will", "be", "as", "by", "our", "your",
    "this", "that", "these", "those", "we", "you", "they",
})

_RESPONSIBILITY_VERB_SIGNALS: FrozenSet[str] = frozenset({
    "build", "design", "develop", "implement", "deploy", "maintain",
    "architect", "research", "collaborate", "lead", "own", "drive",
    "optimize", "scale", "create", "integrate", "manage", "define",
    "support", "ensure", "establish", "monitor", "improve", "analyse",
    "analyze", "evaluate", "deliver", "ship", "debug", "troubleshoot",
    "automate", "document", "mentor", "train", "coordinate", "partner",
})

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class JobSkill:
    """A single skill extracted from a job description.

    Attributes:
        name:       Canonical, lowercased skill name.
        importance: How prominently the skill is featured in the JD.
        category:   Broad category (ml, cloud, devops, backend, frontend, …).
        aliases:    Alternative names or related terms for this skill.
        taxonomy_expanded: Whether this skill was inferred via taxonomy.
    """

    name: str
    importance: SkillImportance
    category: str = "other"
    aliases: List[str] = field(default_factory=list)
    taxonomy_expanded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation suitable for JSON serialisation.
        """
        return {
            "name": self.name,
            "importance": self.importance.value,
            "category": self.category,
            "aliases": self.aliases,
            "taxonomy_expanded": self.taxonomy_expanded,
        }


@dataclass(slots=True)
class JobRequirement:
    """A structured requirement extracted from a job description.

    Attributes:
        req_type:    Semantic type of the requirement.
        description: Human-readable requirement text.
        value:       Parsed scalar value when applicable (e.g., years).
        importance:  How critical this requirement is.
    """

    req_type: RequirementType
    description: str
    value: Optional[Any] = None
    importance: ImportanceLevel = ImportanceLevel.REQUIRED

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation suitable for JSON serialisation.
        """
        return {
            "req_type": self.req_type.value,
            "description": self.description,
            "value": self.value,
            "importance": self.importance.value,
        }


@dataclass(slots=True)
class JobResponsibility:
    """A normalised responsibility statement from a job description.

    Attributes:
        text:         Normalised, verb-anchored action phrase.
        raw:          Original text before normalisation.
        has_ai_signal:Whether this responsibility implies AI/ML work.
        has_management_signal: Whether this responsibility implies people management.
    """

    text: str
    raw: str
    has_ai_signal: bool = False
    has_management_signal: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation suitable for JSON serialisation.
        """
        return {
            "text": self.text,
            "raw": self.raw,
            "has_ai_signal": self.has_ai_signal,
            "has_management_signal": self.has_management_signal,
        }


@dataclass(slots=True)
class JobMetadata:
    """Pipeline provenance metadata attached to a parsed JobProfile.

    Attributes:
        source_path:     Absolute path to the source file (None for raw text).
        source_format:   "docx", "markdown", "text", or "raw".
        parse_time_ms:   Wall-clock parse time in milliseconds.
        char_count:      Total character count of the raw document.
        sections_found:  Names of sections successfully detected.
        warnings:        Non-fatal anomalies detected during parsing.
        skill_count_raw: Skill mentions before deduplication.
    """

    source_path: Optional[str] = None
    source_format: str = "raw"
    parse_time_ms: float = 0.0
    char_count: int = 0
    sections_found: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    skill_count_raw: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict representation suitable for JSON serialisation.
        """
        return {
            "source_path": self.source_path,
            "source_format": self.source_format,
            "parse_time_ms": round(self.parse_time_ms, 2),
            "char_count": self.char_count,
            "sections_found": self.sections_found,
            "warnings": self.warnings,
            "skill_count_raw": self.skill_count_raw,
        }


@dataclass(slots=True)
class JobProfile:
    """Structured representation of a job description.

    This is the canonical output of ``JobParser`` and the single contract
    between the parsing stage and all downstream ranking components.

    Consumed by:
    - ``semantic_matching.py`` — ``embedding_text`` is the primary input.
    - ``hybrid_scoring.py``    — ``required_skills``, ``experience_min/max``,
                                  ``must_have``, ``nice_to_have``.
    - ``ranking_engine.py``    — ``must_have``, ``nice_to_have``,
                                  ``penalty_signals``, ``bonus_skills``.

    Attributes:
        title:                    Normalised job title.
        company:                  Company name (if present in JD).
        department:               Department or team (if present).
        location:                 Location string (if present).
        employment_type:          Employment type enum.
        experience_min:           Minimum years of experience required.
        experience_max:           Maximum years of experience mentioned.
        education_requirements:   List of structured education requirements.
        required_skills:          Skills explicitly required (must_have).
        preferred_skills:         Skills preferred / nice to have.
        required_tools:           Required tooling (distinguished from skills).
        preferred_tools:          Preferred tooling.
        required_languages:       Human languages required.
        required_certifications:  Certifications explicitly required.
        preferred_certifications: Certifications that are a plus.
        industries:               Relevant industry context.
        responsibilities:         Normalised responsibility statements.
        soft_skills:              Inferred soft skills.
        must_have:                Critical requirements for penalty application.
        nice_to_have:             Preferred but not critical requirements.
        bonus_skills:             Skills that materially lift ranking score.
        penalty_signals:          Inferred signals that penalise specific profiles.
        keywords:                 All significant terms for BM25-style retrieval.
        semantic_tags:            High-level topic tags (ml, llm, cloud, …).
        embedding_text:           Signal-dense canonical text for embedding.
        metadata:                 Pipeline provenance metadata.
    """

    title: str
    company: str = ""
    department: str = ""
    location: str = ""
    employment_type: EmploymentTypeJP = EmploymentTypeJP.FULL_TIME
    experience_min: float = 0.0
    experience_max: float = 0.0
    education_requirements: List[JobRequirement] = field(default_factory=list)
    required_skills: List[JobSkill] = field(default_factory=list)
    preferred_skills: List[JobSkill] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)
    preferred_tools: List[str] = field(default_factory=list)
    required_languages: List[str] = field(default_factory=list)
    required_certifications: List[str] = field(default_factory=list)
    preferred_certifications: List[str] = field(default_factory=list)
    industries: List[str] = field(default_factory=list)
    responsibilities: List[JobResponsibility] = field(default_factory=list)
    soft_skills: List[str] = field(default_factory=list)
    must_have: List[str] = field(default_factory=list)
    nice_to_have: List[str] = field(default_factory=list)
    bonus_skills: List[str] = field(default_factory=list)
    penalty_signals: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    semantic_tags: List[str] = field(default_factory=list)
    embedding_text: str = ""
    metadata: JobMetadata = field(default_factory=JobMetadata)

    # ------------------------------------------------------------------
    # Convenience accessors for downstream consumers
    # ------------------------------------------------------------------

    def required_skill_names(self) -> List[str]:
        """Return a list of required skill names (canonical, lowercased).

        Returns:
            Sorted list of required skill name strings.
        """
        return sorted({s.name for s in self.required_skills})

    def preferred_skill_names(self) -> List[str]:
        """Return a list of preferred skill names (canonical, lowercased).

        Returns:
            Sorted list of preferred skill name strings.
        """
        return sorted({s.name for s in self.preferred_skills})

    def all_skill_names(self) -> List[str]:
        """Return the union of required and preferred skill names.

        Returns:
            Sorted deduplicated list of all skill names.
        """
        return sorted(
            {s.name for s in self.required_skills}
            | {s.name for s in self.preferred_skills}
        )

    def responsibility_texts(self) -> List[str]:
        """Return normalised responsibility texts as a flat list.

        Returns:
            List of normalised responsibility strings.
        """
        return [r.text for r in self.responsibilities]

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the full ``JobProfile`` to a nested dictionary.

        Returns:
            Nested dict; all values are JSON-serialisable.
        """
        return {
            "title": self.title,
            "company": self.company,
            "department": self.department,
            "location": self.location,
            "employment_type": self.employment_type.value,
            "experience_min": self.experience_min,
            "experience_max": self.experience_max,
            "education_requirements": [r.to_dict() for r in self.education_requirements],
            "required_skills": [s.to_dict() for s in self.required_skills],
            "preferred_skills": [s.to_dict() for s in self.preferred_skills],
            "required_tools": self.required_tools,
            "preferred_tools": self.preferred_tools,
            "required_languages": self.required_languages,
            "required_certifications": self.required_certifications,
            "preferred_certifications": self.preferred_certifications,
            "industries": self.industries,
            "responsibilities": [r.to_dict() for r in self.responsibilities],
            "soft_skills": self.soft_skills,
            "must_have": self.must_have,
            "nice_to_have": self.nice_to_have,
            "bonus_skills": self.bonus_skills,
            "penalty_signals": self.penalty_signals,
            "keywords": self.keywords,
            "semantic_tags": self.semantic_tags,
            "embedding_text": self.embedding_text,
            "metadata": self.metadata.to_dict(),
        }


# ---------------------------------------------------------------------------
# JobParserStatistics
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class JobParserStatistics:
    """Aggregated metrics from a ``JobParser`` session.

    Attributes:
        jds_processed:      Total JDs submitted for parsing.
        jds_succeeded:      JDs that returned a valid ``JobProfile``.
        jds_failed:         JDs that raised an unhandled exception.
        total_elapsed_ms:   Cumulative wall-clock parse time in milliseconds.
    """

    jds_processed: int = 0
    jds_succeeded: int = 0
    jds_failed: int = 0
    total_elapsed_ms: float = 0.0

    @property
    def avg_parse_ms(self) -> float:
        """Average parse time per JD in milliseconds.

        Returns:
            Float milliseconds; ``0.0`` if nothing processed.
        """
        if self.jds_processed == 0:
            return 0.0
        return self.total_elapsed_ms / self.jds_processed

    @property
    def success_rate(self) -> float:
        """Fraction of JDs parsed successfully.

        Returns:
            Float in [0.0, 1.0].
        """
        if self.jds_processed == 0:
            return 1.0
        return self.jds_succeeded / self.jds_processed

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict suitable for logging or JSON output.
        """
        return {
            "jds_processed": self.jds_processed,
            "jds_succeeded": self.jds_succeeded,
            "jds_failed": self.jds_failed,
            "total_elapsed_ms": round(self.total_elapsed_ms, 2),
            "avg_parse_ms": round(self.avg_parse_ms, 2),
            "success_rate": round(self.success_rate, 4),
        }

    def __repr__(self) -> str:
        return (
            f"JobParserStatistics("
            f"processed={self.jds_processed}, "
            f"ok={self.jds_succeeded}, "
            f"failed={self.jds_failed}, "
            f"avg={self.avg_parse_ms:.1f} ms, "
            f"success={self.success_rate:.1%})"
        )


# ---------------------------------------------------------------------------
# JobParser — main class
# ---------------------------------------------------------------------------


class JobParser:
    """Transform unstructured job descriptions into structured ``JobProfile`` objects.

    The parser follows a strict 10-step pipeline described in the module
    docstring.  It is stateless between individual ``parse_*`` calls; the
    ``statistics`` attribute accumulates across the lifetime of the instance.

    No external API is called.  All extraction is local regex + taxonomy dict
    lookup, which keeps parse time well under 300 ms per JD.

    Args:
        expand_taxonomy:    If ``True`` (default), infer child skills from
                            parent skill mentions using ``_MASTER_TAXONOMY``.
        max_responsibilities:Maximum number of responsibilities to extract.
                            ``50`` keeps output manageable.
        min_responsibility_words:Filter responsibilities shorter than this.

    Example — parse from raw text::

        parser = JobParser()
        profile = parser.parse_text(title="ML Engineer", text=raw_jd)
        print(profile.embedding_text)
        print(profile.required_skill_names())

    Example — parse from file::

        profile = parser.parse_docx(path=Path("jobs/ml_engineer.docx"), title="ML Engineer")
        profile = parser.parse_markdown(path=Path("jobs/ml_engineer.md"), title="ML Engineer")
    """

    def __init__(
        self,
        expand_taxonomy: bool = True,
        max_responsibilities: int = 50,
        min_responsibility_words: int = 4,
    ) -> None:
        self._expand_taxonomy = expand_taxonomy
        self._max_responsibilities = max_responsibilities
        self._min_responsibility_words = min_responsibility_words
        self.statistics = JobParserStatistics()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_docx(
        self,
        path: Path,
        title: str = "",
        company: str = "",
    ) -> JobProfile:
        """Parse a ``.docx`` job description file.

        Args:
            path:    Absolute or relative path to the ``.docx`` file.
            title:   Override job title; if empty, extracted from the document.
            company: Override company name; if empty, extracted from the document.

        Returns:
            A fully parsed ``JobProfile``.

        Raises:
            ParserError: If the file cannot be read or parsed.
        """
        t0 = time.perf_counter()
        try:
            text = _read_docx(Path(path))
        except Exception as exc:
            self.statistics.jds_processed += 1
            self.statistics.jds_failed += 1
            raise ParserError(
                f"Failed to read .docx file: {path}",
                context={"path": str(path), "error": str(exc)},
            ) from exc

        profile = self._run_pipeline(
            text=text,
            title=title,
            company=company,
            source_path=str(path),
            source_format="docx",
            parse_start=t0,
        )
        return profile

    def parse_markdown(
        self,
        path: Path,
        title: str = "",
        company: str = "",
    ) -> JobProfile:
        """Parse a ``.md`` Markdown job description file.

        Args:
            path:    Absolute or relative path to the ``.md`` file.
            title:   Override job title.
            company: Override company name.

        Returns:
            A fully parsed ``JobProfile``.

        Raises:
            ParserError: If the file cannot be read or parsed.
        """
        t0 = time.perf_counter()
        try:
            text = _read_markdown(Path(path))
        except Exception as exc:
            self.statistics.jds_processed += 1
            self.statistics.jds_failed += 1
            raise ParserError(
                f"Failed to read .md file: {path}",
                context={"path": str(path), "error": str(exc)},
            ) from exc

        profile = self._run_pipeline(
            text=text,
            title=title,
            company=company,
            source_path=str(path),
            source_format="markdown",
            parse_start=t0,
        )
        return profile

    def parse_text(
        self,
        text: str,
        title: str = "",
        company: str = "",
        source_path: Optional[str] = None,
    ) -> JobProfile:
        """Parse a raw plain-text job description string.

        This is the primary entry point when reading from a ``.txt`` file
        or when the JD is already in memory as a string.

        Args:
            text:        Raw job description text (any encoding already decoded).
            title:       Override job title.
            company:     Override company name.
            source_path: Optional provenance path for metadata.

        Returns:
            A fully parsed ``JobProfile``.

        Raises:
            ParserError: If the text is empty or unparseable.
        """
        t0 = time.perf_counter()
        return self._run_pipeline(
            text=text,
            title=title,
            company=company,
            source_path=source_path,
            source_format="text",
            parse_start=t0,
        )

    def parse(
        self,
        path: Path,
        title: str = "",
        company: str = "",
    ) -> JobProfile:
        """Auto-detect format and parse a job description from a file path.

        Dispatches to ``parse_docx()``, ``parse_markdown()``, or ``parse_text()``
        based on the file extension (``.docx``, ``.md``/``.markdown``,
        ``.txt`` or any other).

        Args:
            path:    Path to the job description file.
            title:   Override job title.
            company: Override company name.

        Returns:
            A fully parsed ``JobProfile``.

        Raises:
            ParserError: If the file format is unsupported or unreadable.
        """
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix == ".docx":
            return self.parse_docx(path=path, title=title, company=company)
        if suffix in (".md", ".markdown"):
            return self.parse_markdown(path=path, title=title, company=company)

        # .txt or anything else: read as plain text.
        t0 = time.perf_counter()
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            self.statistics.jds_processed += 1
            self.statistics.jds_failed += 1
            raise ParserError(
                f"Failed to read file: {path}",
                context={"path": str(path), "error": str(exc)},
            ) from exc
        return self._run_pipeline(
            text=raw,
            title=title,
            company=company,
            source_path=str(path),
            source_format="text",
            parse_start=t0,
        )

    # ------------------------------------------------------------------
    # Core pipeline orchestrator (private)
    # ------------------------------------------------------------------

    def _run_pipeline(
        self,
        text: str,
        title: str,
        company: str,
        source_path: Optional[str],
        source_format: str,
        parse_start: float,
    ) -> JobProfile:
        """Execute all 10 pipeline steps and return a ``JobProfile``.

        Args:
            text:         Raw, fully decoded job description text.
            title:        Caller-supplied override title (may be empty).
            company:      Caller-supplied override company (may be empty).
            source_path:  Provenance path for metadata.
            source_format:Format label ("docx", "markdown", "text", "raw").
            parse_start:  ``time.perf_counter()`` value at pipeline entry.

        Returns:
            A validated, fully populated ``JobProfile``.
        """
        warnings: List[str] = []

        # ── Step 1: Normalize ────────────────────────────────────────────
        clean_text = _normalize_text(text)
        if len(clean_text.strip()) < 50:
            warnings.append("Job description is very short (<50 chars after normalisation)")

        char_count = len(clean_text)

        # ── Step 2: Section detection ────────────────────────────────────
        sections: Dict[str, str] = _detect_sections(clean_text)
        sections_found = sorted(sections.keys())

        # ── Step 3: Skill extraction ─────────────────────────────────────
        req_raw, pref_raw, skill_count_raw = _extract_skills_from_sections(sections)

        # ── Step 4: Taxonomy expansion ───────────────────────────────────
        if self._expand_taxonomy:
            req_raw = _expand_skills(req_raw, SkillImportance.MUST_HAVE)
            pref_raw = _expand_skills(pref_raw, SkillImportance.NICE_TO_HAVE)

        # Deduplicate: if a skill appears in required, remove from preferred.
        req_names = {s.name for s in req_raw}
        pref_raw = [s for s in pref_raw if s.name not in req_names]

        # ── Step 5: Requirement parsing ──────────────────────────────────
        all_text_for_reqs = clean_text
        exp_min, exp_max = _extract_experience(all_text_for_reqs)
        edu_reqs = _extract_education(all_text_for_reqs)
        industries = _extract_industries(all_text_for_reqs)
        emp_type = _extract_employment_type(all_text_for_reqs)

        # ── Step 6: Responsibility extraction ───────────────────────────
        resp_section = sections.get("responsibilities", "")
        responsibilities = _extract_responsibilities(
            text=resp_section,
            max_count=self._max_responsibilities,
            min_words=self._min_responsibility_words,
        )
        if not responsibilities and clean_text:
            # Fallback: try the full text if no section detected.
            responsibilities = _extract_responsibilities(
                text=clean_text,
                max_count=self._max_responsibilities,
                min_words=self._min_responsibility_words,
            )

        # ── Step 7: Soft skills ──────────────────────────────────────────
        soft_skills = _extract_soft_skills(clean_text)

        # ── Step 8: Recruiter signals ────────────────────────────────────
        must_have, nice_to_have, bonus_skills, penalty_signals = _infer_recruiter_signals(
            text=clean_text,
            sections=sections,
            required_skills=req_raw,
            preferred_skills=pref_raw,
        )

        # Title / company extraction fallback
        inferred_title = title or _extract_title(clean_text)
        inferred_company = company or _extract_company(clean_text)

        # ── Step 9: Embedding text assembly ──────────────────────────────
        embedding_text = _build_embedding_text(
            title=inferred_title,
            responsibilities=responsibilities,
            required_skills=req_raw,
            preferred_skills=pref_raw,
            edu_reqs=edu_reqs,
            industries=industries,
            soft_skills=soft_skills,
            exp_min=exp_min,
            exp_max=exp_max,
        )

        # ── Step 10: Keywords and semantic tags ──────────────────────────
        keywords = _build_keyword_list(req_raw, pref_raw, responsibilities, industries)
        semantic_tags = _infer_semantic_tags(req_raw, pref_raw, clean_text)

        # Required/preferred certifications
        req_certs, pref_certs = _extract_certifications(clean_text, sections)

        # Required languages (human languages)
        req_langs = _extract_required_languages(clean_text)

        # ── Validation ───────────────────────────────────────────────────
        if exp_min > exp_max and exp_max > 0:
            exp_min, exp_max = exp_max, exp_min
            warnings.append("Experience range was swapped (min > max).")

        if not req_raw and not pref_raw:
            warnings.append("No skills could be extracted from this job description.")

        # Parse time
        elapsed_ms = (time.perf_counter() - parse_start) * 1_000

        meta = JobMetadata(
            source_path=source_path,
            source_format=source_format,
            parse_time_ms=elapsed_ms,
            char_count=char_count,
            sections_found=sections_found,
            warnings=warnings,
            skill_count_raw=skill_count_raw,
        )

        profile = JobProfile(
            title=inferred_title,
            company=inferred_company,
            employment_type=emp_type,
            experience_min=exp_min,
            experience_max=exp_max,
            education_requirements=edu_reqs,
            required_skills=req_raw,
            preferred_skills=pref_raw,
            required_languages=req_langs,
            required_certifications=req_certs,
            preferred_certifications=pref_certs,
            industries=sorted(set(industries)),
            responsibilities=responsibilities,
            soft_skills=sorted(set(soft_skills)),
            must_have=sorted(set(must_have)),
            nice_to_have=sorted(set(nice_to_have)),
            bonus_skills=sorted(set(bonus_skills)),
            penalty_signals=sorted(set(penalty_signals)),
            keywords=keywords,
            semantic_tags=semantic_tags,
            embedding_text=embedding_text,
            metadata=meta,
        )

        # Update statistics
        elapsed_ms_final = (time.perf_counter() - parse_start) * 1_000
        self.statistics.jds_processed += 1
        self.statistics.jds_succeeded += 1
        self.statistics.total_elapsed_ms += elapsed_ms_final

        logger.info(
            "Parsed JD '%s' in %.1f ms | %d req skills | %d pref skills | "
            "%d responsibilities | %d sections",
            inferred_title,
            elapsed_ms_final,
            len(req_raw),
            len(pref_raw),
            len(responsibilities),
            len(sections_found),
        )

        return profile


# ---------------------------------------------------------------------------
# Step 1: Document readers (private)
# ---------------------------------------------------------------------------


def _read_docx(path: Path) -> str:
    """Extract plain text from a .docx file using python-docx.

    Preserves heading structure by inserting a blank line before each
    heading paragraph so that section detection works correctly.

    Args:
        path: Path to the .docx file.

    Returns:
        Extracted text with headings separated by blank lines.

    Raises:
        ImportError: If ``python-docx`` is not installed.
        OSError:     If the file cannot be opened.
    """
    try:
        import docx  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "python-docx is required for .docx parsing. "
            "Install it with: pip install python-docx"
        ) from exc

    doc = docx.Document(str(path))
    lines: List[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        # Heading paragraphs get a preceding blank line so section detection fires.
        if para.style and "Heading" in para.style.name:
            lines.append("")
        lines.append(text)

    return "\n".join(lines)


def _read_markdown(path: Path) -> str:
    """Convert a Markdown file to clean plain text.

    Uses the ``markdown`` library to parse to HTML, then strips all HTML
    tags to yield readable plain text.  Preserves heading text while
    removing Markdown syntax symbols (``#``, ``*``, ``-``).

    Args:
        path: Path to the .md file.

    Returns:
        Plain text extracted from the Markdown file.

    Raises:
        ImportError: If ``markdown`` is not installed.
        OSError:     If the file cannot be opened.
    """
    try:
        import markdown as md_lib  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "markdown is required for .md parsing. "
            "Install it with: pip install markdown"
        ) from exc

    raw = path.read_text(encoding="utf-8", errors="replace")
    # Convert to HTML then strip tags for plain-text section detection.
    html = md_lib.markdown(raw)
    text = re.sub(r"<[^>]+>", " ", html)
    # Also strip Markdown syntax that may survive without the library.
    text = re.sub(r"#{1,6}\s+", "\n", text)
    text = re.sub(r"[*_`]{1,3}", "", text)
    return text


# ---------------------------------------------------------------------------
# Step 1 helper: text normalisation (private)
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    """Normalise a raw job description string.

    Operations applied (in order):
    1. Unicode normalisation (NFC form).
    2. Replace Windows line endings.
    3. Replace non-breaking spaces and other whitespace variants.
    4. Normalise bullet characters (•, ●, ◦, ▸, ➤, →, –, —, ►) to "-".
    5. Collapse excessive blank lines (>2 in a row → 2).
    6. Strip leading/trailing whitespace from each line.
    7. Strip the overall string.

    Args:
        text: Raw, possibly messy job description text.

    Returns:
        Cleaned, normalised text string.
    """
    # 1. Unicode NFC
    text = unicodedata.normalize("NFC", text)

    # 2. Line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 3. Non-breaking and other whitespace variants → regular space
    text = re.sub(r"[\u00a0\u2009\u200b\u202f\u2060\ufeff]", " ", text)

    # 4. Bullet characters → "-"
    text = re.sub(r"[•●◦▸➤→►‣▪▫]", "-", text)

    # 5. Em/en dashes used as bullets → "-"
    text = re.sub(r"^[\s]*[–—]\s+", "- ", text, flags=re.MULTILINE)

    # 6. Strip per-line, collapse blank lines
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned: List[str] = []
    blank_run = 0
    for line in lines:
        if not line.strip():
            blank_run += 1
            if blank_run <= 2:
                cleaned.append("")
        else:
            blank_run = 0
            cleaned.append(line)

    return "\n".join(cleaned).strip()


# ---------------------------------------------------------------------------
# Step 2: Section detection (private)
# ---------------------------------------------------------------------------


def _detect_sections(text: str) -> Dict[str, str]:
    """Split normalised JD text into labelled sections.

    Strategy:
    - Split the text on lines that look like headings (short, followed by a
      blank line or followed by a colon, or written in ALL CAPS).
    - Match each heading line against ``_SECTION_PATTERNS``.
    - Accumulate subsequent lines into the matched section bucket.
    - Lines before the first heading go into an ``"intro"`` bucket.

    Args:
        text: Normalised job description text.

    Returns:
        Dict mapping section name → accumulated text for that section.
        Multiple headings that match the same section name are concatenated.
    """
    sections: Dict[str, List[str]] = {"intro": []}
    current_section = "intro"

    for line in text.split("\n"):
        stripped = line.strip()
        heading_candidate = _is_heading(stripped)
        if heading_candidate:
            matched_section = _match_section(stripped)
            current_section = matched_section
            if current_section not in sections:
                sections[current_section] = []
        else:
            sections.setdefault(current_section, []).append(stripped)

    # Collapse list values to strings, drop empty sections.
    return {
        k: "\n".join(v).strip()
        for k, v in sections.items()
        if "\n".join(v).strip()
    }


def _is_heading(line: str) -> bool:
    """Heuristically decide whether a line is a section heading.

    Criteria (any one sufficient):
    - Entirely uppercase and 3–80 characters.
    - Ends with a colon.
    - Is short (<= 60 chars) and the line above/below is blank
      (this is handled by the caller's blank-line logic).
    - Matches a known heading pattern.

    Args:
        line: Single stripped line of text.

    Returns:
        ``True`` if the line appears to be a section heading.
    """
    if not line or len(line) > 80:
        return False
    # Ends with colon (common in JDs: "Requirements:", "Skills:")
    if line.endswith(":") and len(line) <= 60:
        return True
    # All-caps heading
    if line.isupper() and 3 <= len(line) <= 60:
        return True
    # Matches a known section name pattern
    for _name, pattern in _SECTION_PATTERNS:
        if pattern.match(line.rstrip(":").strip()):
            return True
    return False


def _match_section(heading: str) -> str:
    """Map a heading line to a canonical section name.

    Args:
        heading: The stripped heading line (without trailing colon).

    Returns:
        A canonical section name string (e.g. "requirements", "preferred").
        Falls back to ``"other"`` if no pattern matches.
    """
    h = heading.rstrip(":").strip()
    for name, pattern in _SECTION_PATTERNS:
        if pattern.search(h):
            return name
    return "other"


# ---------------------------------------------------------------------------
# Step 3: Skill extraction (private)
# ---------------------------------------------------------------------------


def _extract_skills_from_sections(
    sections: Dict[str, str],
) -> Tuple[List[JobSkill], List[JobSkill], int]:
    """Extract required and preferred skills from detected sections.

    Required skills come from: ``must_have``, ``requirements``, ``tech_stack``,
    ``skills``, ``about_you``, ``qualifications``.
    Preferred skills come from: ``nice_to_have``, ``preferred``.

    Args:
        sections: Dict mapping section name → section text.

    Returns:
        Tuple of:
        - List of required ``JobSkill`` objects.
        - List of preferred ``JobSkill`` objects.
        - Raw skill mention count before deduplication.
    """
    required_sections = {"must_have", "requirements", "tech_stack",
                         "skills", "about_you", "qualifications", "other", "intro"}
    preferred_sections = {"nice_to_have", "preferred"}

    req_text = "\n".join(
        text for name, text in sections.items() if name in required_sections
    )
    pref_text = "\n".join(
        text for name, text in sections.items() if name in preferred_sections
    )

    req_skills = _extract_skills_from_text(req_text, SkillImportance.MUST_HAVE)
    pref_skills = _extract_skills_from_text(pref_text, SkillImportance.NICE_TO_HAVE)

    raw_count = len(req_skills) + len(pref_skills)

    # Deduplicate within each list (keep first occurrence).
    req_skills = _deduplicate_skills(req_skills)
    pref_skills = _deduplicate_skills(pref_skills)

    return req_skills, pref_skills, raw_count


def _extract_skills_from_text(
    text: str,
    importance: SkillImportance,
) -> List[JobSkill]:
    """Scan a text block for known skill terms.

    Matches are case-insensitive substring searches against ``_ALL_SKILL_TERMS``.
    Multi-word terms (e.g. "machine learning") are checked before single words
    to avoid partial matches.

    Args:
        text:       The text block to scan.
        importance: The ``SkillImportance`` to assign to all found skills.

    Returns:
        List of ``JobSkill`` objects (may contain duplicates).
    """
    lower_text = text.lower()
    found: List[JobSkill] = []
    matched_positions: Set[int] = set()

    # Sort by length descending so multi-word terms match before their sub-terms.
    sorted_terms = sorted(_ALL_SKILL_TERMS, key=len, reverse=True)

    for term in sorted_terms:
        start = 0
        while True:
            pos = lower_text.find(term, start)
            if pos == -1:
                break

            # Check word boundary to avoid "rest" matching "interest"
            pre = lower_text[pos - 1] if pos > 0 else " "
            post = lower_text[pos + len(term)] if pos + len(term) < len(lower_text) else " "

            if pre.isalnum() or post.isalnum():
                start = pos + 1
                continue

            # Reject if any character in this span is already matched.
            span = range(pos, pos + len(term))
            if any(p in matched_positions for p in span):
                start = pos + 1
                continue

            matched_positions.update(span)
            found.append(
                JobSkill(
                    name=term,
                    importance=importance,
                    category=_categorise_skill(term),
                )
            )
            start = pos + len(term)

    return found


def _categorise_skill(term: str) -> str:
    """Assign a broad category string to a skill term.

    Args:
        term: Lowercased, canonical skill name.

    Returns:
        Category string: "ml", "llm", "cloud", "devops", "database",
        "search", "monitoring", "backend", "frontend", or "other".
    """
    if term in _AI_ML_KEYWORDS_SET:
        return "ml"
    if term in _LLM_KEYWORDS_SET:
        return "llm"
    if term in _VECTOR_DB_KEYWORDS_SET:
        return "vector_db"
    if term in _CLOUD_KEYWORDS_SET:
        return "cloud"
    if term in _DEVOPS_KEYWORDS_SET:
        return "devops"
    if term in _DB_KEYWORDS_SET:
        return "database"
    if term in _SEARCH_KEYWORDS_SET:
        return "search"
    if term in _MONITORING_KEYWORDS_SET:
        return "monitoring"
    if term in _FRONTEND_KEYWORDS_SET:
        return "frontend"
    if term in _LANG_KEYWORDS_SET:
        return "backend"
    return "other"


# Pre-build category membership sets for O(1) lookup.
_AI_ML_KEYWORDS_SET: FrozenSet[str] = frozenset(
    list(_ML_TAXONOMY.keys()) + [v for vals in _ML_TAXONOMY.values() for v in vals]
)
_LLM_KEYWORDS_SET: FrozenSet[str] = frozenset(
    list(_LLM_TAXONOMY.keys()) + [v for vals in _LLM_TAXONOMY.values() for v in vals]
)
_VECTOR_DB_KEYWORDS_SET: FrozenSet[str] = frozenset(
    list(_VECTOR_DB_TAXONOMY.keys()) + [v for vals in _VECTOR_DB_TAXONOMY.values() for v in vals]
)
_CLOUD_KEYWORDS_SET: FrozenSet[str] = frozenset(
    list(_CLOUD_TAXONOMY.keys()) + [v for vals in _CLOUD_TAXONOMY.values() for v in vals]
)
_DEVOPS_KEYWORDS_SET: FrozenSet[str] = frozenset(
    list(_DEVOPS_TAXONOMY.keys()) + [v for vals in _DEVOPS_TAXONOMY.values() for v in vals]
)
_DB_KEYWORDS_SET: FrozenSet[str] = frozenset(
    list(_DB_TAXONOMY.keys()) + [v for vals in _DB_TAXONOMY.values() for v in vals]
)
_SEARCH_KEYWORDS_SET: FrozenSet[str] = frozenset(
    list(_SEARCH_ANALYTICS_TAXONOMY.keys())
    + [v for vals in _SEARCH_ANALYTICS_TAXONOMY.values() for v in vals]
)
_MONITORING_KEYWORDS_SET: FrozenSet[str] = frozenset(
    list(_MONITORING_TAXONOMY.keys())
    + [v for vals in _MONITORING_TAXONOMY.values() for v in vals]
)
_FRONTEND_KEYWORDS_SET: FrozenSet[str] = frozenset({
    "react", "vue", "angular", "next.js", "svelte", "html", "css",
    "typescript", "javascript", "webpack", "vite", "redux",
})
_LANG_KEYWORDS_SET: FrozenSet[str] = frozenset(
    list(_LANG_TAXONOMY.keys())
    + [v for vals in _LANG_TAXONOMY.values() for v in vals]
)


def _deduplicate_skills(skills: List[JobSkill]) -> List[JobSkill]:
    """Remove duplicate skills by name, keeping the first occurrence.

    Args:
        skills: List of ``JobSkill`` objects (may have duplicates).

    Returns:
        Deduplicated list preserving insertion order.
    """
    seen: Set[str] = set()
    result: List[JobSkill] = []
    for skill in skills:
        if skill.name not in seen:
            seen.add(skill.name)
            result.append(skill)
    return result


# ---------------------------------------------------------------------------
# Step 4: Taxonomy expansion (private)
# ---------------------------------------------------------------------------


def _expand_skills(
    skills: List[JobSkill],
    default_importance: SkillImportance,
) -> List[JobSkill]:
    """Add child skills inferred from parent skills via ``_MASTER_TAXONOMY``.

    For each extracted skill that is a key in ``_MASTER_TAXONOMY``, its
    children are added with ``taxonomy_expanded=True``.  Children already
    present are skipped.

    Args:
        skills:             List of already-extracted ``JobSkill`` objects.
        default_importance: Importance to assign to inferred children.

    Returns:
        Expanded list with inferred skills appended.
    """
    existing_names = {s.name for s in skills}
    additions: List[JobSkill] = []

    for skill in skills:
        children = _MASTER_TAXONOMY.get(skill.name, [])
        for child in children:
            if child not in existing_names:
                additions.append(
                    JobSkill(
                        name=child,
                        importance=default_importance,
                        category=_categorise_skill(child),
                        taxonomy_expanded=True,
                    )
                )
                existing_names.add(child)

    return skills + additions


# ---------------------------------------------------------------------------
# Step 5: Requirement parsing helpers (private)
# ---------------------------------------------------------------------------


def _extract_experience(text: str) -> Tuple[float, float]:
    """Extract minimum and maximum years of experience from text.

    Tests each pattern in ``_EXP_PATTERNS`` in order and takes the
    first meaningful match.  Returns ``(0.0, 0.0)`` if no experience
    requirement is found.

    Args:
        text: Full normalised JD text.

    Returns:
        Tuple of (min_years, max_years) as floats.
    """
    # Pattern 1: range "3-5 years" or "3 to 5 years"
    range_pattern = re.compile(
        r"(\d+(?:\.\d+)?)\s*(?:to|\-|–|–)\s*(\d+(?:\.\d+)?)\s*years?",
        re.I,
    )
    match = range_pattern.search(text)
    if match:
        lo, hi = float(match.group(1)), float(match.group(2))
        return (min(lo, hi), max(lo, hi))

    # Pattern 2: "5+ years"
    plus_pattern = re.compile(r"(\d+(?:\.\d+)?)\s*\+\s*years?", re.I)
    match = plus_pattern.search(text)
    if match:
        val = float(match.group(1))
        return (val, val + 5.0)

    # Pattern 3: "minimum N years" / "at least N years" / "N years of experience"
    for pat in _EXP_PATTERNS[2:]:
        match = pat.search(text)
        if match:
            val = float(match.group(1))
            return (val, val)

    return (0.0, 0.0)


def _extract_education(text: str) -> List[JobRequirement]:
    """Extract education requirements from the full JD text.

    Args:
        text: Full normalised JD text.

    Returns:
        List of ``JobRequirement`` objects with ``req_type=EDUCATION``.
    """
    requirements: List[JobRequirement] = []
    seen_levels: Set[EducationLevel] = set()

    for pattern, level in _DEGREE_PATTERNS:
        if pattern.search(text) and level not in seen_levels:
            seen_levels.add(level)
            # Determine importance: "required" vs "preferred".
            ctx_window = _context_window(text, pattern)
            importance = (
                ImportanceLevel.PREFERRED
                if re.search(r"prefer|plus|bonus|ideal", ctx_window, re.I)
                else ImportanceLevel.REQUIRED
            )
            requirements.append(
                JobRequirement(
                    req_type=RequirementType.EDUCATION,
                    description=f"{level.value} degree",
                    value=level.value,
                    importance=importance,
                )
            )

    # Return highest level only if multiple found (avoid redundancy).
    if len(requirements) > 1:
        level_rank = {
            EducationLevel.HIGH_SCHOOL: 1, EducationLevel.DIPLOMA: 2,
            EducationLevel.ASSOCIATE: 3, EducationLevel.BACHELOR: 4,
            EducationLevel.MASTER: 5, EducationLevel.MBA: 5,
            EducationLevel.PHD: 7,
        }
        requirements.sort(
            key=lambda r: level_rank.get(EducationLevel(r.value or "any"), 0),
            reverse=True,
        )

    return requirements


def _extract_employment_type(text: str) -> EmploymentTypeJP:
    """Infer the employment type from the JD text.

    Args:
        text: Full normalised JD text.

    Returns:
        ``EmploymentTypeJP`` enum value; defaults to ``FULL_TIME``.
    """
    lower = text.lower()
    if re.search(r"\binternship\b|\bintern\b", lower):
        return EmploymentTypeJP.INTERNSHIP
    if re.search(r"\bfreelance\b|\bfreelancer\b", lower):
        return EmploymentTypeJP.FREELANCE
    if re.search(r"\bcontract\b|\bcontractor\b|\bfixed.term\b", lower):
        return EmploymentTypeJP.CONTRACT
    if re.search(r"\bpart.time\b", lower):
        return EmploymentTypeJP.PART_TIME
    return EmploymentTypeJP.FULL_TIME


def _extract_industries(text: str) -> List[str]:
    """Extract industry signals from the JD text.

    Args:
        text: Full normalised JD text.

    Returns:
        List of industry label strings.
    """
    lower = text.lower()
    found: List[str] = []

    _INDUSTRY_PATTERNS: List[Tuple[re.Pattern, str]] = [
        (re.compile(r"\bfintech\b|\bfinancial technology\b", re.I),    "fintech"),
        (re.compile(r"\bhealthcare\b|\bhealth tech\b|\bmedtech\b", re.I), "healthtech"),
        (re.compile(r"\be.commerce\b|\becommerce\b|\bretail tech\b", re.I), "ecommerce"),
        (re.compile(r"\bedtech\b|\beducation technology\b", re.I),     "edtech"),
        (re.compile(r"\bsaas\b|\bsoftware.as.a.service\b", re.I),     "saas"),
        (re.compile(r"\bgaming\b|\bgame development\b", re.I),          "gaming"),
        (re.compile(r"\bcyber.?security\b|\binfosec\b", re.I),          "cybersecurity"),
        (re.compile(r"\bautonomous.?vehicle\b|\bself.driving\b", re.I), "autonomous_vehicles"),
        (re.compile(r"\brobotic\b|\bautomation\b", re.I),               "robotics"),
        (re.compile(r"\badvert(?:ising)?\b|\bmartech\b", re.I),         "adtech"),
        (re.compile(r"\bsupply chain\b|\blogistic\b", re.I),            "logistics"),
        (re.compile(r"\btelecommunication\b|\btelecom\b", re.I),        "telecom"),
        (re.compile(r"\bmedia\b|\bstreaming\b|\bcontent platform\b", re.I), "media"),
        (re.compile(r"\bdefense\b|\bdefence\b|\bgovernment\b", re.I),  "government"),
    ]

    for pattern, label in _INDUSTRY_PATTERNS:
        if pattern.search(lower) and label not in found:
            found.append(label)

    return found


# ---------------------------------------------------------------------------
# Step 6: Responsibility extraction (private)
# ---------------------------------------------------------------------------


def _extract_responsibilities(
    text: str,
    max_count: int,
    min_words: int,
) -> List[JobResponsibility]:
    """Convert a responsibilities section into normalised action phrases.

    Strategy:
    - Split on bullet points ("-", "•", digits) and newlines.
    - Filter to lines that start with or contain an action verb.
    - Normalise each line to a clean, lowercase action phrase.

    Args:
        text:      Text of the responsibilities section (or full JD).
        max_count: Maximum number of responsibilities to return.
        min_words: Minimum word count to include a responsibility.

    Returns:
        List of ``JobResponsibility`` objects, at most ``max_count`` long.
    """
    _AI_SIGNAL_TERMS: FrozenSet[str] = frozenset({
        "machine learning", "ml", "ai", "deep learning", "model", "llm",
        "neural", "nlp", "computer vision", "embedding", "rag", "fine-tun",
        "inference", "training", "dataset", "feature engineering",
    })
    _MGMT_SIGNAL_TERMS: FrozenSet[str] = frozenset({
        "manage", "lead", "mentor", "hire", "recruit", "team", "roadmap",
        "stakeholder", "report", "coordinate",
    })

    # Split on bullet indicators and sentence boundaries.
    raw_lines = re.split(r"\n|(?<=\.) (?=[A-Z])", text)
    responsibilities: List[JobResponsibility] = []

    for raw in raw_lines:
        line = _normalise_responsibility(raw)
        if not line:
            continue
        words = line.split()
        if len(words) < min_words:
            continue
        # Must start with or contain an action verb to qualify.
        if not _has_action_verb(words[:4]):
            continue

        lower_line = line.lower()
        has_ai = any(term in lower_line for term in _AI_SIGNAL_TERMS)
        has_mgmt = any(term in lower_line for term in _MGMT_SIGNAL_TERMS)

        responsibilities.append(
            JobResponsibility(
                text=line,
                raw=raw.strip(),
                has_ai_signal=has_ai,
                has_management_signal=has_mgmt,
            )
        )

        if len(responsibilities) >= max_count:
            break

    return responsibilities


def _normalise_responsibility(line: str) -> str:
    """Normalise a raw responsibility line to a clean action phrase.

    Operations:
    - Strip leading bullet indicators (``-``, ``•``, ``*``, digits+dot).
    - Lowercase.
    - Strip trailing punctuation.
    - Collapse multiple spaces.

    Args:
        line: Raw responsibility line.

    Returns:
        Normalised, lowercase action phrase; empty string if nothing meaningful.
    """
    line = line.strip()
    # Remove bullet / numbered list indicators
    line = re.sub(r"^[\-\*•◦▸➤→►\d]+[.):\s]+", "", line).strip()
    # Lowercase
    line = line.lower()
    # Strip trailing punctuation
    line = line.rstrip(".,;:!?")
    # Collapse spaces
    line = re.sub(r"\s+", " ", line).strip()
    return line


def _has_action_verb(first_words: List[str]) -> bool:
    """Check if any of the first few words is an action verb.

    Args:
        first_words: The first 4 (or fewer) words of the responsibility.

    Returns:
        ``True`` if at least one word matches ``_RESPONSIBILITY_VERB_SIGNALS``.
    """
    return any(w in _RESPONSIBILITY_VERB_SIGNALS for w in first_words)


# ---------------------------------------------------------------------------
# Step 7: Soft skill extraction (private)
# ---------------------------------------------------------------------------


def _extract_soft_skills(text: str) -> List[str]:
    """Extract soft skill signals from the full JD text.

    Uses ``_SOFT_SKILL_PATTERNS`` to match contextual phrases.

    Args:
        text: Full normalised JD text.

    Returns:
        Deduplicated list of soft skill strings.
    """
    found: List[str] = []
    for pattern, skill in _SOFT_SKILL_PATTERNS:
        if pattern.search(text) and skill not in found:
            found.append(skill)
    return found


# ---------------------------------------------------------------------------
# Step 8: Recruiter signal inference (private)
# ---------------------------------------------------------------------------


def _infer_recruiter_signals(
    text: str,
    sections: Dict[str, str],
    required_skills: List[JobSkill],
    preferred_skills: List[JobSkill],
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Infer must_have, nice_to_have, bonus, and penalty signals.

    Must_have: names of required skills that appear in a "must_have" section.
    Nice_to_have: names of preferred skill names.
    Bonus: special background signals that materially lift ranking score.
    Penalty: signals that should penalise specific candidate archetypes.

    Args:
        text:            Full normalised JD text.
        sections:        Detected section dict.
        required_skills: List of required ``JobSkill`` objects.
        preferred_skills:List of preferred ``JobSkill`` objects.

    Returns:
        Tuple of (must_have, nice_to_have, bonus_skills, penalty_signals).
    """
    must_have = [s.name for s in required_skills if s.importance == SkillImportance.MUST_HAVE]
    nice_to_have = [s.name for s in preferred_skills]

    # Also pull explicitly named must_have section items.
    must_have_text = sections.get("must_have", "")
    if must_have_text:
        for skill in required_skills:
            if skill.name in must_have_text.lower() and skill.name not in must_have:
                must_have.append(skill.name)

    # Bonus signals
    bonus_skills: List[str] = []
    for pattern, signal in _BONUS_SIGNAL_PATTERNS:
        if pattern.search(text) and signal not in bonus_skills:
            bonus_skills.append(signal)

    # Penalty signals
    penalty_signals: List[str] = []
    for pattern, signal in _PENALTY_SIGNAL_PATTERNS:
        if pattern.search(text) and signal not in penalty_signals:
            penalty_signals.append(signal)

    return must_have, nice_to_have, bonus_skills, penalty_signals


# ---------------------------------------------------------------------------
# Step 9: Embedding text assembly (private)
# ---------------------------------------------------------------------------


def _build_embedding_text(
    title: str,
    responsibilities: List[JobResponsibility],
    required_skills: List[JobSkill],
    preferred_skills: List[JobSkill],
    edu_reqs: List[JobRequirement],
    industries: List[str],
    soft_skills: List[str],
    exp_min: float,
    exp_max: float,
) -> str:
    """Assemble a signal-dense canonical text for sentence embedding.

    The embedding text deliberately excludes:
    - Benefits / compensation sections.
    - Company marketing ("We are a fast-growing…").
    - Legal boilerplate and equal-opportunity statements.

    It includes only signals that are meaningful for candidate–job matching:
    - Title, experience expectation, industry context.
    - Responsibility action phrases.
    - Required and preferred skill names.
    - Education requirements.
    - Soft skills.

    Args:
        title:            Job title.
        responsibilities: Normalised responsibility objects.
        required_skills:  List of required ``JobSkill`` objects.
        preferred_skills: List of preferred ``JobSkill`` objects.
        edu_reqs:         Education requirement objects.
        industries:       Industry label strings.
        soft_skills:      Soft skill strings.
        exp_min:          Minimum experience years.
        exp_max:          Maximum experience years.

    Returns:
        A single, clean, embedding-ready string.
    """
    parts: List[str] = []

    # Title
    if title:
        parts.append(f"Job title: {title}.")

    # Experience expectation
    if exp_min > 0 or exp_max > 0:
        if exp_min == exp_max or exp_max == 0:
            parts.append(f"Experience required: {exp_min:.0f} years.")
        else:
            parts.append(f"Experience required: {exp_min:.0f} to {exp_max:.0f} years.")

    # Industries
    if industries:
        parts.append(f"Industry context: {', '.join(industries)}.")

    # Education
    for req in edu_reqs[:2]:  # At most 2 edu requirements
        parts.append(f"Education: {req.description}.")

    # Responsibilities
    if responsibilities:
        resp_block = " ".join(r.text for r in responsibilities[:20])
        parts.append(f"Responsibilities: {resp_block}.")

    # Required skills
    req_names = sorted({s.name for s in required_skills if not s.taxonomy_expanded})
    if req_names:
        parts.append(f"Required skills: {', '.join(req_names)}.")

    # Preferred skills
    pref_names = sorted({s.name for s in preferred_skills if not s.taxonomy_expanded})
    if pref_names:
        parts.append(f"Preferred skills: {', '.join(pref_names)}.")

    # Soft skills
    if soft_skills:
        parts.append(f"Soft skills: {', '.join(soft_skills)}.")

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Step 10: Keywords, semantic tags, certifications, languages (private)
# ---------------------------------------------------------------------------


def _build_keyword_list(
    required_skills: List[JobSkill],
    preferred_skills: List[JobSkill],
    responsibilities: List[JobResponsibility],
    industries: List[str],
) -> List[str]:
    """Build a sorted, deduplicated keyword list for BM25-style retrieval.

    Args:
        required_skills:  Required ``JobSkill`` objects.
        preferred_skills: Preferred ``JobSkill`` objects.
        responsibilities: Responsibility objects.
        industries:       Industry labels.

    Returns:
        Sorted list of unique lowercase keyword strings.
    """
    kws: Set[str] = set()
    for sk in required_skills + preferred_skills:
        kws.add(sk.name)
        kws.update(sk.aliases)
    for resp in responsibilities:
        for word in resp.text.split():
            if word not in _RESPONSIBILITY_STOP_WORDS and len(word) > 3:
                kws.add(word)
    kws.update(industries)
    return sorted(kws)


def _infer_semantic_tags(
    required_skills: List[JobSkill],
    preferred_skills: List[JobSkill],
    text: str,
) -> List[str]:
    """Infer high-level topic tags for the job description.

    Topic tags provide coarse-grained routing for retrieval and are
    more stable than raw keywords.

    Args:
        required_skills:  Required skill objects.
        preferred_skills: Preferred skill objects.
        text:             Full normalised JD text (lowercase).

    Returns:
        Sorted list of semantic tag strings.
    """
    tags: Set[str] = set()
    all_skill_names = {s.name for s in required_skills + preferred_skills}

    if all_skill_names & _AI_ML_KEYWORDS_SET:
        tags.add("machine_learning")
    if all_skill_names & _LLM_KEYWORDS_SET:
        tags.add("llm_genai")
    if all_skill_names & _VECTOR_DB_KEYWORDS_SET:
        tags.add("vector_search")
    if all_skill_names & _CLOUD_KEYWORDS_SET:
        tags.add("cloud")
    if all_skill_names & _DEVOPS_KEYWORDS_SET:
        tags.add("devops")
    if all_skill_names & _DB_KEYWORDS_SET:
        tags.add("databases")
    if all_skill_names & _SEARCH_KEYWORDS_SET:
        tags.add("search")
    if all_skill_names & _FRONTEND_KEYWORDS_SET:
        tags.add("frontend")
    if all_skill_names & _LANG_KEYWORDS_SET:
        tags.add("backend")

    lower = text.lower()
    if re.search(r"research|publication|phd|paper|arxiv", lower):
        tags.add("research")
    if re.search(r"manager|management|lead|director|head of", lower):
        tags.add("leadership")
    if re.search(r"data engineer|pipeline|etl|airflow|spark|dbt", lower):
        tags.add("data_engineering")
    if re.search(r"product manag|product manager|roadmap|pm\b", lower):
        tags.add("product")

    return sorted(tags)


def _extract_certifications(
    text: str,
    sections: Dict[str, str],
) -> Tuple[List[str], List[str]]:
    """Extract required and preferred certifications.

    Args:
        text:     Full normalised JD text.
        sections: Detected section dict.

    Returns:
        Tuple of (required_certs, preferred_certs) string lists.
    """
    _CERT_PATTERNS: List[Tuple[re.Pattern, str]] = [
        (re.compile(r"aws certified|aws solutions architect|aws saa", re.I), "AWS Certified"),
        (re.compile(r"google professional|gcp certified", re.I),             "Google Cloud Certified"),
        (re.compile(r"azure certified|az-\d{3}", re.I),                      "Azure Certified"),
        (re.compile(r"cka\b|certified kubernetes", re.I),                    "CKA (Kubernetes)"),
        (re.compile(r"ckad\b", re.I),                                         "CKAD"),
        (re.compile(r"tensorflow developer certificate", re.I),              "TensorFlow Developer Certificate"),
        (re.compile(r"pmp\b|project management professional", re.I),         "PMP"),
        (re.compile(r"scrum master|csm\b", re.I),                             "Certified Scrum Master"),
        (re.compile(r"data science certificate|data science certification", re.I), "Data Science Certificate"),
    ]

    req_certs: List[str] = []
    pref_certs: List[str] = []
    pref_section = sections.get("preferred", "") + sections.get("nice_to_have", "")

    for pattern, cert_name in _CERT_PATTERNS:
        if pattern.search(text):
            if pattern.search(pref_section):
                if cert_name not in pref_certs:
                    pref_certs.append(cert_name)
            else:
                if cert_name not in req_certs:
                    req_certs.append(cert_name)

    return sorted(req_certs), sorted(pref_certs)


def _extract_required_languages(text: str) -> List[str]:
    """Extract human-language requirements (English, Hindi, Spanish, …).

    Distinguishes human languages from programming languages by using
    context-aware patterns.

    Args:
        text: Full normalised JD text.

    Returns:
        List of human language strings required by the role.
    """
    _HUMAN_LANG_PATTERNS: List[Tuple[re.Pattern, str]] = [
        (re.compile(r"\benglish\b", re.I),     "english"),
        (re.compile(r"\bgerman\b|\bdeutsch\b", re.I),  "german"),
        (re.compile(r"\bfrench\b|\bfrançais\b", re.I), "french"),
        (re.compile(r"\bspanish\b|\bespañol\b", re.I), "spanish"),
        (re.compile(r"\bjapanese\b|\b日本語\b", re.I),  "japanese"),
        (re.compile(r"\bmandarin\b|\bchinese\b", re.I), "mandarin"),
        (re.compile(r"\bhindi\b", re.I),       "hindi"),
        (re.compile(r"\barabic\b", re.I),      "arabic"),
        (re.compile(r"\bportugues\b", re.I),   "portuguese"),
    ]

    # Only extract if there's a "language" context nearby.
    if not re.search(r"language|fluent|proficient|speaking|written", text, re.I):
        # English is implicitly required for most English-language JDs.
        return ["english"]

    found: List[str] = []
    for pattern, lang in _HUMAN_LANG_PATTERNS:
        if pattern.search(text) and lang not in found:
            found.append(lang)

    return found if found else ["english"]


# ---------------------------------------------------------------------------
# Utility helpers (private)
# ---------------------------------------------------------------------------


def _context_window(text: str, pattern: re.Pattern, window: int = 60) -> str:
    """Return up to ``window`` characters surrounding the first pattern match.

    Args:
        text:    Text to search.
        pattern: Compiled regex pattern.
        window:  Character radius around the match.

    Returns:
        Substring around the match, or empty string if no match.
    """
    match = pattern.search(text)
    if not match:
        return ""
    start = max(0, match.start() - window)
    end = min(len(text), match.end() + window)
    return text[start:end]


def _extract_title(text: str) -> str:
    """Heuristically extract the job title from the beginning of a JD.

    Looks for the first non-empty, short (<= 80 chars) line that does not
    appear to be a boilerplate heading like "About Us" or "Job Description".

    Args:
        text: Full normalised JD text.

    Returns:
        Extracted or inferred job title; empty string if none found.
    """
    _SKIP_TITLES: FrozenSet[str] = frozenset({
        "job description", "about us", "about the role", "about the position",
        "position", "role", "overview", "introduction",
    })
    for line in text.split("\n")[:10]:
        stripped = line.strip()
        if not stripped or len(stripped) > 80:
            continue
        lower = stripped.lower().rstrip(":.")
        if lower in _SKIP_TITLES:
            continue
        if any(kw in lower for kw in ("engineer", "scientist", "analyst",
                                      "developer", "manager", "director",
                                      "lead", "architect", "researcher")):
            return stripped
    return ""


def _extract_company(text: str) -> str:
    """Heuristically extract the company name from a JD.

    Looks for patterns like "at <Company>" or "join <Company>".

    Args:
        text: Full normalised JD text.

    Returns:
        Extracted company name; empty string if not found.
    """
    patterns = [
        re.compile(r"at\s+([A-Z][A-Za-z0-9\s&,\.\-]{2,40})(?:\s*,|\s+we\b|\s+is\b)", re.I),
        re.compile(r"join\s+([A-Z][A-Za-z0-9\s&,\.\-]{2,40})(?:\s*,|\s+and\b|\s+as\b)", re.I),
        re.compile(r"about\s+([A-Z][A-Za-z0-9\s&,\.\-]{2,40})(?:\n|:)", re.I),
    ]
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            candidate = match.group(1).strip().rstrip(",.")
            if 2 <= len(candidate) <= 60:
                return candidate
    return ""


# ---------------------------------------------------------------------------
# Self-test entry point
# Run directly:  python src/ranking/job_parser.py
#                python -m src.ranking.job_parser
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import json
    from pathlib import Path

    # Make the project root importable regardless of invocation method.
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

    # Re-import now that sys.path is corrected (no-op if already loaded).
    from src.core.exceptions import ParserError  # noqa: F401 — ensure import works
    from src.core.logger import get_logger as _get_logger  # noqa: F401

    _SAMPLE_JD = """
Senior Machine Learning Engineer – LLM Platform

About the Role
We are looking for a Senior ML Engineer to join our LLM Platform team.
You will design and build production-grade AI systems powered by LLMs.

Responsibilities:
- Design and build scalable RAG pipelines using Qdrant and LangChain
- Fine-tune LLMs (LLaMA, Mistral) using LoRA and QLoRA techniques
- Deploy models to production using Triton Inference Server and BentoML
- Collaborate with cross-functional teams to define the AI product roadmap
- Mentor junior engineers and own the ML platform architecture
- Build and maintain MLflow experiment tracking and model registry

Requirements:
Must Have:
- 5+ years of machine learning engineering experience
- Strong Python skills including FastAPI, asyncio, and Pydantic
- Experience with PyTorch and HuggingFace Transformers
- Hands-on production experience with LLMs: RAG, fine-tuning, prompt engineering
- Proficiency in AWS (SageMaker, EC2, S3, Lambda)
- Experience with Docker and Kubernetes

Preferred Qualifications:
- Master or PhD in Computer Science, AI, or a related field
- Experience with Pinecone, Milvus, or Chroma vector databases
- Open source contributions to ML or LLM projects
- Startup experience preferred

Tech Stack:
Python, PyTorch, HuggingFace, LangChain, Qdrant, AWS SageMaker,
Docker, Kubernetes, Terraform, MLflow, FastAPI, PostgreSQL

Benefits:
Competitive salary, health insurance, fully remote, flexible hours.
"""

    parser = JobParser()
    profile = parser.parse_text(
        text=_SAMPLE_JD,
        title="Senior ML Engineer",
        company="TalentIQ Demo",
    )

    print("=" * 60)
    print("  TalentIQ — JobParser Self-Test")
    print("=" * 60)
    print(f"  Title            : {profile.title}")
    print(f"  Company          : {profile.company}")
    print(f"  Employment type  : {profile.employment_type.value}")
    print(f"  Experience range : {profile.experience_min} – {profile.experience_max} years")
    print(f"  Required skills  : {len(profile.required_skills)}")
    print(f"  Preferred skills : {len(profile.preferred_skills)}")
    print(f"  Responsibilities : {len(profile.responsibilities)}")
    print(f"  Education reqs   : {[r.description for r in profile.education_requirements]}")
    print(f"  Industries       : {profile.industries}")
    print(f"  Soft skills      : {profile.soft_skills}")
    print(f"  Semantic tags    : {profile.semantic_tags}")
    print(f"  Sections found   : {profile.metadata.sections_found}")
    print(f"  Bonus signals    : {profile.bonus_skills}")
    print(f"  Penalty signals  : {profile.penalty_signals}")
    print(f"  Parse time       : {profile.metadata.parse_time_ms:.1f} ms")
    print(f"  Warnings         : {profile.metadata.warnings}")
    print()
    print("  Required skill names (top 20):")
    for name in sorted(profile.required_skill_names())[:20]:
        print(f"    • {name}")
    print()
    print("  Sample responsibilities:")
    for r in profile.responsibilities[:4]:
        ai_tag = "[AI]" if r.has_ai_signal else "    "
        mg_tag = "[M]" if r.has_management_signal else "   "
        print(f"    {ai_tag}{mg_tag} {r.text}")
    print()
    print("  Embedding text (first 300 chars):")
    print(f"    {profile.embedding_text[:300]}")
    print()
    print(f"  Statistics: {parser.statistics}")
    print("=" * 60)
