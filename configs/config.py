"""
configs/config.py
=================
Central configuration module for the TalentIQ AI Candidate Intelligence Engine.

Architecture
------------
A single ``AppConfig`` dataclass (backed by Pydantic v2 ``BaseSettings``) is the
authoritative source of truth for every runtime parameter consumed by the pipeline.
It is constructed once via ``AppConfig.from_env()`` and passed by reference through
the call stack – never re-instantiated per call.

All field groups are logically separated by nested ``BaseModel`` sub-configs:

    AppConfig
    ├── RuntimeConfig       – mode, seeds, verbosity, device
    ├── PathConfig          – all filesystem anchors derived from ROOT_DIR
    ├── LoggingConfig       – log level, format, rotation
    ├── EmbeddingConfig     – model id, dimensions, normalisation, pooling
    ├── CacheConfig         – TTL, eviction policy, max entries, file backend
    ├── BatchConfig         – per-stage batch / chunk sizes
    ├── ExperimentConfig    – tracking, run IDs, artefact persistence
    └── OutputConfig        – submission, predictions, experiment directories

Usage
-----
    from configs.config import AppConfig

    cfg = AppConfig.from_env()          # reads .env or process environment
    cfg.ensure_directories()            # idempotent mkdir -p
    cfg.validate_paths()                # raises ConfigurationError on bad state
    cfg.to_yaml("run_config.yaml")      # snapshot the resolved config for audit
"""

from __future__ import annotations

import hashlib
import json
import logging
import logging.config
import os
import platform
import random
import time
import warnings
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Final, List, Literal, Optional

import numpy as np
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

_ROOT_DIR: Final[Path] = Path(__file__).resolve().parents[1]
"""Absolute path to the repository root, regardless of the working directory."""

_CONFIG_DIR: Final[Path] = _ROOT_DIR / "configs"
_LOGGING_YAML: Final[Path] = _CONFIG_DIR / "logging.yaml"


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------


class ConfigurationError(RuntimeError):
    """Raised when the resolved configuration is internally inconsistent or
    references paths that cannot be satisfied."""


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class RunMode(str, Enum):
    """Execution mode controls defaults for caching, logging verbosity, and
    whether expensive GPU operations are attempted.

    Attributes:
        DEVELOPMENT: Relaxed constraints; verbose logging; small batch sizes.
        PRODUCTION: Strict constraints; structured JSON logging; optimised
            batch sizes; GPU preferred.
    """

    DEVELOPMENT = "development"
    PRODUCTION = "production"


class LogLevel(str, Enum):
    """Standard Python logging level names as a validated enum so that
    environment variable values are checked at parse time."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class PoolingStrategy(str, Enum):
    """Sentence-level pooling strategy applied on top of the token embeddings
    produced by the encoder.

    Attributes:
        MEAN: Average all token vectors (robust; default for most models).
        CLS: Use the [CLS] token representation (BERT-style).
        MAX: Element-wise maximum (useful for sparse features).
    """

    MEAN = "mean"
    CLS = "cls"
    MAX = "max"


class CacheBackend(str, Enum):
    """Serialisation backend used to persist computed embeddings to disk.

    Attributes:
        PICKLE: Fast binary serialisation; not human-readable.
        NUMPY: ``.npy`` / ``.npz`` native format; portable across Python versions.
        DISK_CACHE: ``diskcache`` library; supports concurrent access and TTL.
    """

    PICKLE = "pickle"
    NUMPY = "numpy"
    DISK_CACHE = "disk_cache"


# ---------------------------------------------------------------------------
# Sub-configuration models (pure Pydantic BaseModel – no env binding)
# ---------------------------------------------------------------------------


class RuntimeConfig(BaseModel):
    """Controls global execution behaviour.

    Attributes:
        mode: Selects development or production defaults.
        random_seed: Master seed applied to Python, NumPy, and (when available)
            PyTorch / TensorFlow at startup to ensure reproducibility.
        device: Compute device string (``"cpu"``, ``"cuda"``, ``"cuda:0"``,
            ``"mps"``).  ``"auto"`` triggers device detection at startup.
        n_jobs: Number of parallel worker processes for CPU-bound stages.
            ``-1`` means *use all available logical cores*.
        verbose: Integer verbosity level (0 = silent, 1 = progress bars,
            2 = per-step debug output).
        deterministic: When ``True``, forces deterministic CUDA kernels.
            Incurs a performance penalty; recommended for CI.
    """

    mode: RunMode = Field(RunMode.DEVELOPMENT, description="Execution mode.")
    random_seed: int = Field(42, ge=0, description="Global random seed.")
    device: str = Field("auto", description='Compute device ("auto" | "cpu" | "cuda" | "mps").')
    n_jobs: int = Field(-1, ge=-1, description="CPU parallelism (-1 = all cores).")
    verbose: int = Field(1, ge=0, le=2, description="Verbosity level 0–2.")
    deterministic: bool = Field(
        False, description="Force deterministic CUDA ops (slower but reproducible)."
    )

    @field_validator("device", mode="before")
    @classmethod
    def _resolve_device(cls, v: str) -> str:
        """Resolve ``"auto"`` to the best available device at import time.

        Args:
            v: Raw device string from the environment or default.

        Returns:
            Resolved device string (``"cuda"``, ``"mps"``, or ``"cpu"``).
        """
        if v.lower() != "auto":
            return v.lower()
        try:
            import torch  # type: ignore[import]

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ModuleNotFoundError:
            pass
        return "cpu"


class PathConfig(BaseModel):
    """Filesystem layout derived from the repository root.

    All paths are absolute so that the configuration remains valid regardless
    of the process working directory.  Paths are ``Path`` objects throughout to
    avoid string concatenation bugs.

    Attributes:
        root_dir: Absolute path to the repository root.
        configs_dir: ``configs/`` – schema files, YAML configs, taxonomy maps.
        data_raw_dir: ``data/raw/`` – immutable source artefacts.
        data_processed_dir: ``data/processed/`` – cleaned, feature-engineered files.
        data_cache_dir: ``data/cache/`` – ephemeral computation cache (gitignored).
        data_embeddings_dir: ``data/embeddings/`` – pre-computed embedding matrices.
        outputs_dir: ``outputs/`` – root for all generated artefacts.
        submissions_dir: ``outputs/submissions/`` – final challenge CSVs.
        predictions_dir: ``outputs/predictions/`` – intermediate ranked lists.
        experiments_dir: ``outputs/experiments/`` – per-run experiment snapshots.
        logs_dir: ``outputs/logs/`` – rotating log files.
        reports_dir: ``reports/`` – analysis notebooks exports, metrics CSVs.
        candidates_jsonl: Absolute path to the primary candidate dataset.
        sample_candidates_json: Smaller dataset for development / unit testing.
        job_description_docx: Source job description document.
        candidate_schema_json: JSON Schema for candidate validation.
        submission_metadata_yaml: YAML template for submission metadata.
    """

    root_dir: Path = Field(default=_ROOT_DIR, description="Repository root.")
    configs_dir: Path = Field(default=_CONFIG_DIR)
    data_raw_dir: Path = Field(default=_ROOT_DIR / "data" / "raw")
    data_processed_dir: Path = Field(default=_ROOT_DIR / "data" / "processed")
    data_cache_dir: Path = Field(default=_ROOT_DIR / "data" / "cache")
    data_embeddings_dir: Path = Field(default=_ROOT_DIR / "data" / "embeddings")
    outputs_dir: Path = Field(default=_ROOT_DIR / "outputs")
    submissions_dir: Path = Field(default=_ROOT_DIR / "outputs" / "submissions")
    predictions_dir: Path = Field(default=_ROOT_DIR / "outputs" / "predictions")
    experiments_dir: Path = Field(default=_ROOT_DIR / "outputs" / "experiments")
    logs_dir: Path = Field(default=_ROOT_DIR / "outputs" / "logs")
    reports_dir: Path = Field(default=_ROOT_DIR / "reports")

    # Well-known input file paths
    candidates_jsonl: Path = Field(
        default=_ROOT_DIR / "data" / "raw" / "candidates.jsonl"
    )
    sample_candidates_json: Path = Field(
        default=_ROOT_DIR / "data" / "raw" / "sample_candidates.json"
    )
    job_description_docx: Path = Field(
        default=_ROOT_DIR / "docs" / "job_description.docx"
    )
    candidate_schema_json: Path = Field(
        default=_ROOT_DIR / "configs" / "candidate_schema.json"
    )
    submission_metadata_yaml: Path = Field(
        default=_ROOT_DIR / "configs" / "submission_metadata_template.yaml"
    )

    @property
    def writable_dirs(self) -> List[Path]:
        """Returns all directories that must exist and be writable at runtime.

        Returns:
            Ordered list of Path objects that ``ensure_directories()`` will create.
        """
        return [
            self.data_raw_dir,
            self.data_processed_dir,
            self.data_cache_dir,
            self.data_embeddings_dir,
            self.outputs_dir,
            self.submissions_dir,
            self.predictions_dir,
            self.experiments_dir,
            self.logs_dir,
            self.reports_dir,
        ]

    @property
    def required_input_files(self) -> Dict[str, Path]:
        """Returns files that must already exist when running the full pipeline.

        Returns:
            Mapping of human-readable label to absolute Path.
        """
        return {
            "candidate_schema": self.candidate_schema_json,
        }


class LoggingConfig(BaseModel):
    """Logging behaviour.

    Attributes:
        level: Root log level (overrides the YAML config when set via env).
        format: Log record format; ``"text"`` for human-readable, ``"json"``
            for structured output consumed by log aggregators (e.g. Loki).
        log_filename: Name of the rotating log file inside ``logs_dir``.
        max_bytes: Maximum log file size before rotation (bytes).
        backup_count: Number of rotated log files to retain.
        disable_existing_loggers: Passed directly to ``logging.config.dictConfig``.
    """

    level: LogLevel = Field(LogLevel.INFO, description="Root logging level.")
    format: Literal["text", "json"] = Field(
        "text", description='Log record format: "text" or "json".'
    )
    log_filename: str = Field("pipeline.log", description="Rotating log file name.")
    max_bytes: int = Field(
        10 * 1024 * 1024, gt=0, description="Max log file size before rotation (bytes)."
    )
    backup_count: int = Field(5, ge=1, description="Number of rotated log files kept.")
    disable_existing_loggers: bool = Field(
        False, description="Whether to silence pre-existing loggers."
    )


class EmbeddingConfig(BaseModel):
    """Encoder model settings for dense retrieval.

    Attributes:
        model_name: HuggingFace model ID or local path.  The default is a
            lightweight, general-purpose bi-encoder that balances quality
            and inference cost well for resume ranking.
        embedding_dim: Expected output dimensionality.  Validated against the
            model at first use; set to 0 to skip the check.
        normalize_embeddings: Whether to L2-normalise embeddings before
            similarity computation.  Required for correct cosine similarity
            via dot product.
        pooling_strategy: Token aggregation strategy applied after the
            transformer encoder layers.
        max_seq_length: Hard token cap fed to the tokeniser.  Sequences longer
            than this are truncated.  Most resume models cap at 512.
        encode_batch_size: Number of texts encoded in a single forward pass.
            Larger batches are faster on GPU but require proportionally more VRAM.
        use_fp16: Enables half-precision inference.  Halves VRAM usage with
            negligible quality loss on modern GPUs.
        show_progress_bar: Whether ``sentence_transformers`` displays a tqdm
            bar during batch encoding.  Silenced in production mode.
    """

    model_name: str = Field(
        "BAAI/bge-large-en-v1.5",
        description="HuggingFace encoder model ID.",
    )
    embedding_dim: int = Field(
        1024, ge=0, description="Expected output dimension (0 = skip check)."
    )
    normalize_embeddings: bool = Field(
        True, description="L2-normalise embeddings for cosine similarity."
    )
    pooling_strategy: PoolingStrategy = Field(
        PoolingStrategy.MEAN, description="Token aggregation strategy."
    )
    max_seq_length: int = Field(
        512, ge=32, le=8192, description="Maximum tokeniser sequence length."
    )
    encode_batch_size: int = Field(
        64, ge=1, description="Texts per encoder forward pass."
    )
    use_fp16: bool = Field(
        False, description="Half-precision inference (requires CUDA)."
    )
    show_progress_bar: bool = Field(
        True, description="Show tqdm progress bar during encoding."
    )

    @model_validator(mode="after")
    def _warn_fp16_without_cuda(self) -> "EmbeddingConfig":
        """Emits a warning when fp16 is requested but CUDA is unavailable.

        Returns:
            The validated model instance (unchanged).
        """
        if self.use_fp16:
            try:
                import torch  # type: ignore[import]

                if not torch.cuda.is_available():
                    warnings.warn(
                        "use_fp16=True but CUDA is not available; "
                        "fp16 will be ignored.",
                        UserWarning,
                        stacklevel=2,
                    )
            except ModuleNotFoundError:
                warnings.warn(
                    "use_fp16=True but torch is not installed; "
                    "fp16 will be ignored.",
                    UserWarning,
                    stacklevel=2,
                )
        return self


class CacheConfig(BaseModel):
    """Embedding and computation cache settings.

    Attributes:
        backend: Storage engine for cached embeddings.
        ttl_seconds: Time-to-live for cache entries.  ``-1`` = never expire.
        max_entries: Maximum number of entries retained in the cache.  Oldest
            entries are evicted first (LRU).  ``-1`` = unlimited.
        cache_key_prefix: String prepended to every cache key to namespace
            entries across different pipeline versions.
        compress: Whether to apply zlib compression to pickled payloads.
            Reduces disk usage at a small CPU cost.
        enabled: Master switch; when ``False``, all cache reads miss and writes
            are no-ops, forcing full recomputation.  Useful for benchmarking.
    """

    backend: CacheBackend = Field(
        CacheBackend.NUMPY, description="Cache storage backend."
    )
    ttl_seconds: int = Field(
        -1, ge=-1, description="Cache TTL in seconds (-1 = never expire)."
    )
    max_entries: int = Field(
        100_000, ge=-1, description="Max entries before LRU eviction (-1 = unlimited)."
    )
    cache_key_prefix: str = Field(
        "talentiq_v1", description="Namespace prefix for cache keys."
    )
    compress: bool = Field(
        False, description="Apply zlib compression to cached payloads."
    )
    enabled: bool = Field(True, description="Master cache enable/disable switch.")


class BatchConfig(BaseModel):
    """Chunk and batch sizes for each pipeline stage.

    Keeping these as first-class configuration values (rather than hard-coded
    constants) allows memory-constrained environments to reduce them without
    touching source code.

    Attributes:
        data_loader_chunk_size: Number of JSONL lines read per iteration by
            ``ChunkedDataLoader``.  Controls peak RAM during ingestion.
        preprocessing_batch_size: Candidates processed per batch in cleaning
            and feature engineering stages.
        embedding_batch_size: Overrides ``EmbeddingConfig.encode_batch_size``
            specifically for the bulk embedding-build step (may differ from
            the online query batch size).
        scoring_batch_size: Candidates scored per iteration in the ranking
            engine.  Decoupled from the embedding batch to allow tuning the
            CPU-bound scoring loop independently.
        submission_chunk_size: Rows written per chunk to the output CSV.
            Avoids materialising the full submission DataFrame in RAM.
    """

    data_loader_chunk_size: int = Field(
        2_000, ge=1, description="JSONL lines per data loader iteration."
    )
    preprocessing_batch_size: int = Field(
        1_000, ge=1, description="Candidates per preprocessing batch."
    )
    embedding_batch_size: int = Field(
        128, ge=1, description="Texts per bulk embedding batch."
    )
    scoring_batch_size: int = Field(
        500, ge=1, description="Candidates per scoring batch."
    )
    submission_chunk_size: int = Field(
        100, ge=1, description="Rows per submission CSV write chunk."
    )


class ExperimentConfig(BaseModel):
    """Experiment tracking and reproducibility settings.

    Attributes:
        run_id: Unique identifier for this pipeline run.  Auto-generated from
            timestamp + a short hash when not explicitly set.
        experiment_name: Human-readable name used as a sub-directory under
            ``experiments_dir``.
        save_intermediate: Whether to persist intermediate ranked lists and
            scoring matrices to ``predictions_dir``.  Useful for debugging
            but produces large files.
        track_memory: Emit peak RSS memory usage to the log after each major
            pipeline stage.
        profile_time: Log wall-clock duration for each stage.
        tags: Free-form string tags attached to the run snapshot (e.g. git
            commit hash, model version).
    """

    run_id: str = Field(
        default="",
        description="Unique run identifier (auto-generated when empty).",
    )
    experiment_name: str = Field(
        "default", description="Human-readable experiment label."
    )
    save_intermediate: bool = Field(
        True, description="Persist intermediate outputs for debugging."
    )
    track_memory: bool = Field(
        False, description="Log peak RSS after each pipeline stage."
    )
    profile_time: bool = Field(
        True, description="Log wall-clock time per stage."
    )
    tags: List[str] = Field(
        default_factory=list, description="Arbitrary string tags for this run."
    )

    @model_validator(mode="after")
    def _generate_run_id(self) -> "ExperimentConfig":
        """Auto-generates a run ID from timestamp + hash when not provided.

        Returns:
            The validated model instance with ``run_id`` populated.
        """
        if not self.run_id:
            ts = str(time.time()).encode()
            short_hash = hashlib.sha1(ts).hexdigest()[:8]  # noqa: S324
            self.run_id = f"{int(time.time())}_{short_hash}"
        return self


class OutputConfig(BaseModel):
    """Output file naming conventions.

    Attributes:
        submission_filename_template: Python ``.format()``-compatible template
            for the final submission CSV.  Receives ``run_id`` as a keyword arg.
        predictions_filename_template: Template for intermediate prediction dumps.
        config_snapshot_filename: Name of the YAML config snapshot written at
            the start of each run for full auditability.
        overwrite_existing: When ``True``, existing output files are silently
            replaced.  When ``False``, a timestamp suffix is appended.
    """

    submission_filename_template: str = Field(
        "submission_{run_id}.csv",
        description="Filename template for final submission CSV.",
    )
    predictions_filename_template: str = Field(
        "predictions_{run_id}.jsonl",
        description="Filename template for intermediate ranked predictions.",
    )
    config_snapshot_filename: str = Field(
        "config_{run_id}.yaml",
        description="YAML config snapshot filename.",
    )
    overwrite_existing: bool = Field(
        False, description="Overwrite existing output files without prompting."
    )


# ---------------------------------------------------------------------------
# Root AppConfig  (Pydantic BaseSettings – binds to environment)
# ---------------------------------------------------------------------------


class AppConfig(BaseSettings):
    """Root configuration object for the TalentIQ pipeline.

    Composes all sub-configs into a single validated, immutable (after
    construction) object.  Environment variable overrides use the prefix
    ``TALENTIQ_`` followed by the nested field path with double-underscores
    as separators, e.g.::

        TALENTIQ_RUNTIME__MODE=production
        TALENTIQ_EMBEDDING__MODEL_NAME=BAAI/bge-base-en-v1.5
        TALENTIQ_CACHE__ENABLED=false

    Attributes:
        runtime: Global runtime and device settings.
        paths: Filesystem layout for all pipeline artefacts.
        logging: Log level, format, and rotation settings.
        embedding: Encoder model and inference settings.
        cache: Embedding cache backend and policies.
        batch: Chunk / batch sizes per pipeline stage.
        experiment: Run tracking and auditability settings.
        output: Output file naming conventions.
    """

    model_config = SettingsConfigDict(
        env_prefix="TALENTIQ_",
        env_nested_delimiter="__",
        env_file=str(_ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    paths: PathConfig = Field(default_factory=PathConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    batch: BatchConfig = Field(default_factory=BatchConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    # ------------------------------------------------------------------
    # Production-mode overrides
    # ------------------------------------------------------------------

    @model_validator(mode="after")
    def _apply_mode_defaults(self) -> "AppConfig":
        """Applies production-mode sensible defaults after initial validation.

        In production mode:
        - Logging level is raised to ``WARNING`` unless explicitly overridden.
        - Progress bars are silenced.
        - fp16 is enabled when CUDA is available.
        - ``save_intermediate`` is disabled to reduce I/O.
        - Deterministic CUDA is disabled for throughput.

        Returns:
            The validated ``AppConfig`` instance with mode defaults applied.
        """
        if self.runtime.mode == RunMode.PRODUCTION:
            if self.logging.level == LogLevel.INFO:
                # Only override if still at default; user may have set it explicitly.
                object.__setattr__(
                    self.logging, "level", LogLevel.WARNING
                )
            object.__setattr__(self.embedding, "show_progress_bar", False)
            object.__setattr__(self.experiment, "save_intermediate", False)

            # Enable fp16 on CUDA in production silently.
            try:
                import torch  # type: ignore[import]

                if torch.cuda.is_available():
                    object.__setattr__(self.embedding, "use_fp16", True)
            except ModuleNotFoundError:
                pass

        return self

    # ------------------------------------------------------------------
    # Class-level factory
    # ------------------------------------------------------------------

    @classmethod
    def from_env(
        cls,
        *,
        dotenv_path: Optional[Path] = None,
        override: Optional[Dict[str, Any]] = None,
    ) -> "AppConfig":
        """Construct ``AppConfig`` from environment variables and optional .env file.

        Environment variables take precedence over ``.env`` file values, which
        take precedence over Pydantic field defaults.  Any explicit ``override``
        dict is applied on top of everything (useful for programmatic test
        fixtures).

        Args:
            dotenv_path: Path to a ``.env`` file.  Defaults to
                ``<root>/.env`` if it exists.
            override: Optional flat or nested dict of values to forcibly apply
                after environment resolution (for testing).

        Returns:
            A fully validated ``AppConfig`` instance.

        Raises:
            ConfigurationError: If Pydantic validation fails after all sources
                are merged.

        Example::

            cfg = AppConfig.from_env(
                override={"runtime": {"mode": "production"}}
            )
        """
        init_kwargs: Dict[str, Any] = {}

        if dotenv_path is not None:
            # Temporarily override the model's env_file for this construction.
            init_kwargs["_env_file"] = str(dotenv_path)

        if override:
            init_kwargs.update(override)

        try:
            cfg = cls(**init_kwargs)
        except Exception as exc:  # pydantic ValidationError
            raise ConfigurationError(
                f"AppConfig validation failed: {exc}"
            ) from exc

        return cfg

    # ------------------------------------------------------------------
    # Directory management
    # ------------------------------------------------------------------

    def ensure_directories(self) -> None:
        """Idempotently create all writable output directories.

        Uses ``mkdir(parents=True, exist_ok=True)`` so it is safe to call
        multiple times and does not raise if directories already exist.

        Raises:
            ConfigurationError: If any directory cannot be created due to a
                permission error or invalid path.
        """
        for path in self.paths.writable_dirs:
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise ConfigurationError(
                    f"Cannot create required directory '{path}': {exc}"
                ) from exc

    # ------------------------------------------------------------------
    # Path validation
    # ------------------------------------------------------------------

    def validate_paths(self, *, strict: bool = True) -> List[str]:
        """Check that required input files exist and are readable.

        Args:
            strict: When ``True``, raises ``ConfigurationError`` on the first
                missing file.  When ``False``, returns a list of warning strings
                without raising (useful for health-check endpoints).

        Returns:
            List of warning strings describing missing optional resources.  Empty
            list means all required paths are satisfied.

        Raises:
            ConfigurationError: If ``strict=True`` and a required input file
                is missing or unreadable.
        """
        warnings_out: List[str] = []

        for label, path in self.paths.required_input_files.items():
            if not path.exists():
                msg = f"Required input file '{label}' not found at: {path}"
                if strict:
                    raise ConfigurationError(msg)
                warnings_out.append(msg)
            elif not os.access(path, os.R_OK):
                msg = f"Required input file '{label}' exists but is not readable: {path}"
                if strict:
                    raise ConfigurationError(msg)
                warnings_out.append(msg)

        # Soft-check (warn only) for large optional files.
        optional: Dict[str, Path] = {
            "candidates_jsonl": self.paths.candidates_jsonl,
            "sample_candidates_json": self.paths.sample_candidates_json,
            "job_description_docx": self.paths.job_description_docx,
        }
        for label, path in optional.items():
            if not path.exists():
                warnings_out.append(
                    f"Optional file '{label}' not found at: {path}"
                )

        return warnings_out

    # ------------------------------------------------------------------
    # Seed management
    # ------------------------------------------------------------------

    def seed_everything(self) -> None:
        """Apply ``runtime.random_seed`` to all relevant random number generators.

        Seeds Python's built-in ``random`` module, NumPy, and PyTorch (both CPU
        and all CUDA devices) when each library is available.  Also sets
        ``PYTHONHASHSEED`` so that hash-based data structures are reproducible
        across process restarts.

        Note:
            Call this at the very start of your pipeline entry point, before
            any data is loaded or model is instantiated.
        """
        seed = self.runtime.random_seed
        random.seed(seed)
        np.random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)

        try:
            import torch  # type: ignore[import]

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            if self.runtime.deterministic:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        except ModuleNotFoundError:
            pass

    # ------------------------------------------------------------------
    # Logging initialisation
    # ------------------------------------------------------------------

    def configure_logging(self) -> None:
        """Initialise the Python logging system from the resolved config.

        Prefers the YAML logging config at ``configs/logging.yaml`` and patches
        the log file path and root level using the resolved ``LoggingConfig``.
        Falls back to a minimal ``basicConfig`` call when the YAML file is absent.

        Note:
            Must be called before any module-level loggers emit records.
        """
        log_file = str(self.paths.logs_dir / self.logging.log_filename)
        level_name = self.logging.level.value

        if _LOGGING_YAML.exists():
            with _LOGGING_YAML.open("r", encoding="utf-8") as fh:
                log_cfg = yaml.safe_load(fh)

            # Patch the file handler path with the resolved absolute path.
            for handler in log_cfg.get("handlers", {}).values():
                if "filename" in handler:
                    handler["filename"] = log_file

            # Patch the root logger level.
            log_cfg.setdefault("root", {})["level"] = level_name
            log_cfg["disable_existing_loggers"] = self.logging.disable_existing_loggers

            logging.config.dictConfig(log_cfg)
        else:
            fmt = (
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
                if self.logging.format == "text"
                else '{"time": "%(asctime)s", "level": "%(levelname)s", '
                '"logger": "%(name)s", "message": "%(message)s"}'
            )
            logging.basicConfig(
                level=getattr(logging, level_name),
                format=fmt,
                handlers=[
                    logging.StreamHandler(),
                    logging.handlers.RotatingFileHandler(  # type: ignore[attr-defined]
                        log_file,
                        maxBytes=self.logging.max_bytes,
                        backupCount=self.logging.backup_count,
                        encoding="utf-8",
                    ),
                ],
            )

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the entire config to a plain nested Python dictionary.

        Converts ``Path`` objects to strings and ``Enum`` values to their
        primitive equivalents so the result is immediately JSON-serialisable.

        Returns:
            Nested dict representation of the resolved configuration.
        """

        def _convert(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, Enum):
                return obj.value
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_convert(i) for i in obj]
            return obj

        return _convert(self.model_dump())

    def to_json(self, indent: int = 2) -> str:
        """Serialise the config to a JSON string.

        Args:
            indent: Number of spaces used for pretty-printing.

        Returns:
            JSON string representation of the config.
        """
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_yaml(self, output_path: Optional[Path] = None) -> str:
        """Serialise the config to a YAML string and optionally write to disk.

        Args:
            output_path: When provided, the YAML string is written to this path
                in addition to being returned.  The parent directory must exist.

        Returns:
            YAML string representation of the config.
        """
        yaml_str = yaml.dump(
            self.to_dict(),
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=True,
        )
        if output_path is not None:
            output_path.write_text(yaml_str, encoding="utf-8")
        return yaml_str

    # ------------------------------------------------------------------
    # Convenience derived properties
    # ------------------------------------------------------------------

    @property
    def is_development(self) -> bool:
        """Returns ``True`` when running in development mode.

        Returns:
            ``True`` if ``runtime.mode == RunMode.DEVELOPMENT``.
        """
        return self.runtime.mode == RunMode.DEVELOPMENT

    @property
    def is_production(self) -> bool:
        """Returns ``True`` when running in production mode.

        Returns:
            ``True`` if ``runtime.mode == RunMode.PRODUCTION``.
        """
        return self.runtime.mode == RunMode.PRODUCTION

    @property
    def effective_device(self) -> str:
        """Returns the resolved compute device string.

        Returns:
            Device string (e.g. ``"cpu"``, ``"cuda"``, ``"mps"``).
        """
        return self.runtime.device

    @property
    def submission_path(self) -> Path:
        """Resolves the full submission CSV path for this run.

        Returns:
            Absolute ``Path`` to the output submission file.
        """
        filename = self.output.submission_filename_template.format(
            run_id=self.experiment.run_id
        )
        return self.paths.submissions_dir / filename

    @property
    def config_snapshot_path(self) -> Path:
        """Resolves the full path for the YAML config snapshot of this run.

        Returns:
            Absolute ``Path`` to the config snapshot file.
        """
        filename = self.output.config_snapshot_filename.format(
            run_id=self.experiment.run_id
        )
        return self.paths.experiments_dir / filename

    @property
    def system_info(self) -> Dict[str, str]:
        """Collects diagnostic system metadata for the run snapshot.

        Returns:
            Dict containing Python version, platform, CPU count, and
            torch/CUDA version if available.
        """
        info: Dict[str, str] = {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": str(os.cpu_count() or "unknown"),
            "device": self.effective_device,
        }
        try:
            import torch  # type: ignore[import]

            info["torch_version"] = torch.__version__
            info["cuda_available"] = str(torch.cuda.is_available())
            if torch.cuda.is_available():
                info["cuda_version"] = torch.version.cuda or "unknown"
                info["gpu_name"] = torch.cuda.get_device_name(0)
        except ModuleNotFoundError:
            info["torch_version"] = "not installed"
        return info


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

settings: AppConfig = AppConfig.from_env()
"""Module-level singleton.  Import and use directly::

    from configs.config import settings

    model_name = settings.embedding.model_name
    settings.seed_everything()
    settings.ensure_directories()
"""
