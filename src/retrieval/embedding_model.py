"""
src/retrieval/embedding_model.py
=================================
Semantic embedding engine for the TalentIQ AI Candidate Intelligence Engine.

Responsibility
--------------
Convert ``Candidate.all_text()`` and ``JobProfile.embedding_text`` (a
pre-populated string field set by ``JobParser``) into dense, L2-normalised
``float32`` NumPy vectors that are ready for cosine-similarity search.

Downstream consumers
--------------------
- ``vector_store.py``      -- ingests ``np.ndarray`` matrices produced by
                              ``encode_candidates`` / ``encode_job``.
- ``similarity.py``        -- computes cosine similarity against stored vectors.
- ``semantic_matching.py`` -- orchestrates the full candidate vs. job ranking.

Design principles
-----------------
- Single responsibility: only produces embeddings; ranking logic belongs in
  ``ranking/``.
- Config-driven: every tunable parameter is read from ``AppConfig.embedding``
  so operators can change them without touching source code.
- Two-tier caching: in-process LRU + SHA-256-keyed disk cache eliminates
  redundant forward passes across pipeline restarts.
- Graceful degradation: GPU OOM falls back to CPU; missing model triggers a
  descriptive ``EmbeddingError``.
- Type safety: all public functions are fully annotated; Google-style
  docstrings describe every parameter and return value.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Generator, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
# When this file is executed directly (e.g. ``python src/retrieval/embedding_model.py``)
# the project root is not on sys.path, so ``import src`` fails.  The block
# below detects that situation and inserts the root so all ``src.*`` imports
# resolve correctly.  During normal package import (``import src.retrieval.
# embedding_model``) the root is already on the path and this is a no-op.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]  # TalentIQ/
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.core.exceptions import EmbeddingError  # noqa: E402
from src.core.logger import get_logger  # noqa: E402

# ---------------------------------------------------------------------------
# Module-level logger
# ---------------------------------------------------------------------------

_log: logging.Logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_MODEL_NAME: str = "BAAI/bge-large-en-v1.5"
"""BGE-large is the default encoder; state-of-the-art on MTEB as of 2024."""

_DEFAULT_EMBEDDING_DIM: int = 1024
"""Expected output dimensionality for BAAI/bge-large-en-v1.5."""

_BGE_QUERY_PREFIX: str = "Represent this sentence: "
"""BGE models require this prefix on *query* inputs but not on corpus texts."""

_MIN_TEXT_LENGTH: int = 3
"""Texts shorter than this (post-stripping) are treated as empty."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class EmbeddingBatch:
    """A single encoding batch with provenance metadata.

    Attributes:
        texts: Raw input texts (after sanitisation, before truncation).
        embeddings: Resulting ``float32`` L2-normalised vectors.
            Shape: ``(len(texts), embedding_dim)``.
        cache_hits: Number of texts served from cache (memory or disk).
        cache_misses: Number of texts that required a forward pass.
        encode_time_sec: Wall-clock time spent in the encoder forward pass
            (excludes cache lookup overhead).
        batch_index: Zero-based index of this batch within the larger job.
    """

    texts: List[str]
    embeddings: np.ndarray
    cache_hits: int = 0
    cache_misses: int = 0
    encode_time_sec: float = 0.0
    batch_index: int = 0

    @property
    def throughput(self) -> float:
        """Sentences encoded per second (cache misses only).

        Returns:
            Float sentences/sec; 0.0 if encode time is zero.
        """
        if self.encode_time_sec <= 0 or self.cache_misses == 0:
            return 0.0
        return self.cache_misses / self.encode_time_sec


@dataclass
class EmbeddingStatistics:
    """Accumulated runtime statistics across an ``EmbeddingModel`` session.

    Attributes:
        total_texts: Total texts submitted (including duplicates).
        total_encoded: Texts that required a forward pass (cache misses).
        total_cache_hits: Texts served from memory or disk cache.
        total_encode_time_sec: Cumulative encoder wall-clock time.
        peak_gpu_memory_mb: Peak GPU VRAM usage in MiB (``-1`` if no GPU).
        embedding_dim: Output vector dimensionality.
        model_name: Encoder model identifier.
        device: Compute device string (``"cuda"``, ``"mps"``, ``"cpu"``).
    """

    total_texts: int = 0
    total_encoded: int = 0
    total_cache_hits: int = 0
    total_encode_time_sec: float = 0.0
    peak_gpu_memory_mb: float = -1.0
    embedding_dim: int = 0
    model_name: str = ""
    device: str = "cpu"

    @property
    def throughput(self) -> float:
        """Overall sentences-per-second across the session.

        Returns:
            Float sentences/sec; ``0.0`` when no encoding has occurred.
        """
        if self.total_encode_time_sec <= 0 or self.total_encoded == 0:
            return 0.0
        return self.total_encoded / self.total_encode_time_sec

    @property
    def cache_hit_rate(self) -> float:
        """Fraction of requests served from cache in ``[0.0, 1.0]``.

        Returns:
            Float in ``[0.0, 1.0]``.
        """
        if self.total_texts == 0:
            return 0.0
        return self.total_cache_hits / self.total_texts

    def to_dict(self) -> Dict[str, object]:
        """Serialise statistics to a plain dictionary.

        Returns:
            Dict suitable for JSON serialisation or structured logging.
        """
        return {
            "total_texts": self.total_texts,
            "total_encoded": self.total_encoded,
            "total_cache_hits": self.total_cache_hits,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "total_encode_time_sec": round(self.total_encode_time_sec, 3),
            "throughput_sentences_per_sec": round(self.throughput, 1),
            "peak_gpu_memory_mb": self.peak_gpu_memory_mb,
            "embedding_dim": self.embedding_dim,
            "model_name": self.model_name,
            "device": self.device,
        }


@dataclass
class _CacheEntry:
    """Internal record stored in the persistent disk cache.

    Attributes:
        embedding: L2-normalised ``float32`` vector.
        model_version: Model name that produced this vector.
        created_time: Unix timestamp of creation.
    """

    embedding: np.ndarray
    model_version: str
    created_time: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# EmbeddingCache
# ---------------------------------------------------------------------------


class EmbeddingCache:
    """Two-tier embedding cache: in-process LRU memory + persistent disk.

    Architecture
    ------------
    *Memory tier*: a bounded ``OrderedDict`` used as an LRU cache, protected
    by a ``threading.Lock`` for safe concurrent use.

    *Disk tier*: individual ``.pkl`` files keyed by a SHA-256 fingerprint of
    ``(text, model_version)``.  The directory layout is::

        <cache_dir>/
            v1/<hex_prefix_2>/<full_sha256>.pkl

    The two-character hex prefix shards files across 256 sub-directories to
    avoid any single directory exceeding OS inode limits at 100k+ entries.

    Args:
        cache_dir: Absolute path to the root cache directory.
        model_version: Encoder model identifier; incorporated into cache keys
            so that embeddings are automatically invalidated when the model
            changes.
        max_memory_entries: LRU memory cache size.  ``-1`` = unlimited.
        ttl_seconds: Maximum age of a disk cache entry in seconds.
            ``-1`` = never expire.
        enabled: When ``False``, all reads miss and writes are no-ops.
    """

    _SHARD_DIR = "v1"

    def __init__(
        self,
        cache_dir: Path,
        model_version: str,
        max_memory_entries: int = 10_000,
        ttl_seconds: int = -1,
        enabled: bool = True,
    ) -> None:
        self._cache_dir = Path(cache_dir) / self._SHARD_DIR
        self._model_version = model_version
        self._max_memory = max_memory_entries
        self._ttl = ttl_seconds
        self._enabled = enabled

        # In-process LRU: OrderedDict preserves insertion order.
        self._memory: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

        if self._enabled:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            _log.debug(
                "EmbeddingCache initialised | dir=%s | max_memory=%d | ttl=%ds",
                self._cache_dir,
                self._max_memory,
                self._ttl,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def key(self, text: str) -> str:
        """Compute the SHA-256 cache key for a (text, model_version) pair.

        Args:
            text: Input text to hash.

        Returns:
            64-character lowercase hex SHA-256 digest.
        """
        payload = f"{self._model_version}::{text}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def get(self, text: str) -> Optional[np.ndarray]:
        """Retrieve an embedding from cache (memory-first, then disk).

        Args:
            text: The original input text.

        Returns:
            ``float32`` embedding array if cached; ``None`` on cache miss.
        """
        if not self._enabled:
            return None

        k = self.key(text)

        # Memory tier
        with self._lock:
            if k in self._memory:
                self._memory.move_to_end(k)
                return self._memory[k]

        # Disk tier
        path = self._disk_path(k)
        if not path.exists():
            return None

        try:
            with path.open("rb") as fh:
                entry: _CacheEntry = pickle.load(fh)
        except Exception as exc:  # noqa: BLE001
            _log.warning("Disk cache read failed for key %s: %s", k[:16], exc)
            return None

        # TTL check.
        if self._ttl >= 0 and (time.time() - entry.created_time) > self._ttl:
            path.unlink(missing_ok=True)
            return None

        # Model version check (invalidate on model change).
        if entry.model_version != self._model_version:
            path.unlink(missing_ok=True)
            return None

        embedding = entry.embedding.astype(np.float32, copy=False)
        self._write_memory(k, embedding)
        return embedding

    def put(self, text: str, embedding: np.ndarray) -> None:
        """Store an embedding in both memory and disk tiers.

        Args:
            text: The original input text (used to derive the cache key).
            embedding: ``float32`` L2-normalised embedding vector.
        """
        if not self._enabled:
            return

        k = self.key(text)
        vec = embedding.astype(np.float32, copy=False)

        self._write_memory(k, vec)

        path = self._disk_path(k)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = _CacheEntry(
            embedding=vec,
            model_version=self._model_version,
        )
        try:
            with path.open("wb") as fh:
                pickle.dump(entry, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:  # noqa: BLE001
            _log.warning("Disk cache write failed for key %s: %s", k[:16], exc)

    def invalidate(self, text: str) -> None:
        """Remove a single entry from both cache tiers.

        Args:
            text: The original input text whose cache entry should be removed.
        """
        k = self.key(text)
        with self._lock:
            self._memory.pop(k, None)
        self._disk_path(k).unlink(missing_ok=True)

    def clear_memory(self) -> None:
        """Evict all in-process memory cache entries.

        Disk entries are preserved; they will be promoted back to memory on
        the next cache hit.
        """
        with self._lock:
            self._memory.clear()
        _log.debug("EmbeddingCache memory tier cleared.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _disk_path(self, key: str) -> Path:
        """Resolve the sharded disk path for a cache key.

        Args:
            key: 64-character hex SHA-256 digest.

        Returns:
            Absolute ``Path`` to the ``.pkl`` file.
        """
        prefix = key[:2]
        return self._cache_dir / prefix / f"{key}.pkl"

    def _write_memory(self, key: str, embedding: np.ndarray) -> None:
        """Insert / update the memory LRU cache, evicting the LRU entry if full.

        Args:
            key: Cache key string.
            embedding: Embedding array to store.
        """
        with self._lock:
            if key in self._memory:
                self._memory.move_to_end(key)
            self._memory[key] = embedding
            if self._max_memory > 0 and len(self._memory) > self._max_memory:
                self._memory.popitem(last=False)  # Evict LRU (oldest).


# ---------------------------------------------------------------------------
# EmbeddingModel
# ---------------------------------------------------------------------------


class EmbeddingModel:
    """Production-grade semantic encoder for TalentIQ.

    Wraps ``sentence_transformers.SentenceTransformer`` with:

    - Automatic CUDA / MPS / CPU device detection and optional FP16 promotion.
    - Two-tier embedding cache (memory LRU + SHA-256-keyed disk cache).
    - Automatic batching with optional tqdm progress bars.
    - Streaming generator for memory-efficient processing of large corpora.
    - Dimension validation against the configured expected dimension.
    - GPU OOM recovery: progressive batch-size halving, then CPU fallback.

    Args:
        model_name: HuggingFace model ID or local path.  Defaults to
            ``"BAAI/bge-large-en-v1.5"``.
        device: Compute device string (``"auto"``, ``"cuda"``, ``"mps"``,
            ``"cpu"``).  ``"auto"`` triggers automatic detection at init time.
        use_fp16: Enable half-precision inference.  Only effective on CUDA.
        batch_size: Number of texts per encoder forward pass.
        max_seq_length: Maximum tokeniser sequence length (truncates longer).
        normalize: Whether to L2-normalise output vectors in ``[0, 1]``.
        show_progress_bar: Show tqdm progress bars during encoding.
        cache_dir: Root directory for the disk embedding cache.
        cache_max_memory: Maximum in-process LRU cache entries.
        cache_ttl_seconds: Cache entry TTL in seconds (``-1`` = never expire).
        cache_enabled: Master switch for both cache tiers.
        expected_dim: Expected output dimensionality.  ``0`` skips the check.

    Raises:
        EmbeddingError: If the model cannot be loaded from HuggingFace or
            the specified local path.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL_NAME,
        device: str = "auto",
        use_fp16: bool = False,
        batch_size: int = 64,
        max_seq_length: int = 512,
        normalize: bool = True,
        show_progress_bar: bool = True,
        cache_dir: Optional[Path] = None,
        cache_max_memory: int = 10_000,
        cache_ttl_seconds: int = -1,
        cache_enabled: bool = True,
        expected_dim: int = _DEFAULT_EMBEDDING_DIM,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._normalize = normalize
        self._show_progress = show_progress_bar
        self._expected_dim = expected_dim
        self._max_seq_length = max_seq_length

        # Resolve device string.
        self._device: str = self._resolve_device(device)
        self._use_fp16: bool = use_fp16 and self._device.startswith("cuda")

        # Initialise statistics accumulator.
        self._stats = EmbeddingStatistics(
            model_name=model_name,
            device=self._device,
        )

        # Lazy-loaded SentenceTransformer (populated by load_model or on first encode).
        self._model: Optional[object] = None

        # Set up cache.
        effective_cache_dir = cache_dir or Path(
            os.environ.get("TALENTIQ_CACHE_DIR", "data/cache/embeddings")
        )
        self._cache = EmbeddingCache(
            cache_dir=effective_cache_dir,
            model_version=model_name,
            max_memory_entries=cache_max_memory,
            ttl_seconds=cache_ttl_seconds,
            enabled=cache_enabled,
        )

        _log.info(
            "EmbeddingModel created | model=%s | device=%s | fp16=%s | batch=%d",
            model_name,
            self._device,
            self._use_fp16,
            batch_size,
        )

    # ------------------------------------------------------------------
    # Class-level factory from AppConfig
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: object) -> "EmbeddingModel":
        """Construct an ``EmbeddingModel`` from an ``AppConfig`` instance.

        This is the canonical production entry point.  All tunable parameters
        are read from ``cfg.embedding``, ``cfg.cache``, ``cfg.paths``, and
        ``cfg.runtime`` so that operators only touch environment variables.

        Args:
            cfg: An ``AppConfig`` object (``configs.config.AppConfig``).

        Returns:
            A fully initialised ``EmbeddingModel`` (model not yet loaded;
            call ``load_model()`` explicitly or rely on lazy loading).

        Raises:
            AttributeError: If ``cfg`` does not expose the expected sub-config
                attributes (``embedding``, ``cache``, ``paths``, ``runtime``).
        """
        emb = cfg.embedding  # type: ignore[attr-defined]
        cache = cfg.cache  # type: ignore[attr-defined]
        paths = cfg.paths  # type: ignore[attr-defined]
        rt = cfg.runtime  # type: ignore[attr-defined]

        mem_cap = (
            min(cache.max_entries, 50_000) if cache.max_entries > 0 else 10_000
        )

        return cls(
            model_name=emb.model_name,
            device=rt.device,
            use_fp16=emb.use_fp16,
            batch_size=emb.encode_batch_size,
            max_seq_length=emb.max_seq_length,
            normalize=emb.normalize_embeddings,
            show_progress_bar=emb.show_progress_bar,
            cache_dir=paths.data_cache_dir / "embeddings",
            cache_max_memory=mem_cap,
            cache_ttl_seconds=cache.ttl_seconds,
            cache_enabled=cache.enabled,
            expected_dim=emb.embedding_dim,
        )

    # ------------------------------------------------------------------
    # Public API -- model lifecycle
    # ------------------------------------------------------------------

    def load_model(self) -> "EmbeddingModel":
        """Eagerly load the encoder model onto the target device.

        Calling this method is optional; the model is loaded lazily on the
        first call to any ``encode_*`` method.  Calling it explicitly at
        startup surfaces loading errors before data ingestion begins.

        Returns:
            ``self`` for fluent chaining:
            ``model = EmbeddingModel().load_model()``.

        Raises:
            EmbeddingError: If the model cannot be located or loaded.
        """
        self._ensure_model_loaded()
        return self

    # ------------------------------------------------------------------
    # Public API -- single-text encoding
    # ------------------------------------------------------------------

    def encode_text(self, text: str, *, is_query: bool = False) -> np.ndarray:
        """Encode a single text string into a dense embedding.

        Args:
            text: Input text.  Empty / whitespace-only strings are handled
                gracefully by returning a zero vector.
            is_query: When ``True``, prepend the BGE query prefix before
                encoding.  Set this for job descriptions used as search
                queries; leave ``False`` for candidate corpus texts.

        Returns:
            ``float32`` L2-normalised 1-D NumPy array of shape
            ``(embedding_dim,)``.
        """
        results = self.encode_texts([text], is_query=is_query)
        return results[0]

    # ------------------------------------------------------------------
    # Public API -- batch encoding
    # ------------------------------------------------------------------

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Encode a sequence of texts into a dense embedding matrix.

        Texts are de-duplicated before encoding to avoid redundant forward
        passes; the output matrix is re-ordered to match the input sequence.

        Args:
            texts: Sequence of input strings.  Empty strings yield zero vectors.
            is_query: Prepend BGE query prefix to every text when ``True``.
            batch_size: Override the instance batch size for this call.

        Returns:
            ``float32`` NumPy array of shape ``(len(texts), embedding_dim)``.

        Raises:
            EmbeddingError: On GPU OOM that cannot be recovered by halving the
                batch size, or on a dimension mismatch between batches.
        """
        if not texts:
            _log.warning("encode_texts called with empty input sequence.")
            return np.empty((0, self._get_dim()), dtype=np.float32)

        bs = batch_size or self._batch_size

        # Sanitise: normalise whitespace, detect empties.
        sanitised = [self._sanitise(t) for t in texts]

        # De-duplicate to avoid redundant forward passes.
        unique_texts, inverse = self._dedup(sanitised)

        # Encode unique texts.
        unique_embeddings = self._encode_unique(
            unique_texts, is_query=is_query, batch_size=bs
        )

        # Map back to original order.
        result = unique_embeddings[inverse]
        self._stats.total_texts += len(texts)
        return result.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # Public API -- domain-typed encoding
    # ------------------------------------------------------------------

    def encode_candidate(self, candidate: object) -> np.ndarray:
        """Encode a single ``Candidate`` into a dense embedding.

        Calls ``candidate.all_text()`` to obtain the signal-dense text
        representation and encodes it as a corpus document (no query prefix).

        Args:
            candidate: A ``src.core.models.Candidate`` instance.

        Returns:
            ``float32`` L2-normalised embedding of shape ``(embedding_dim,)``.

        Raises:
            EmbeddingError: If ``all_text()`` raises or returns invalid content.
        """
        cid = getattr(candidate, "candidate_id", "<unknown>")
        try:
            text: str = candidate.all_text()  # type: ignore[attr-defined]
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to extract text from candidate {cid}: {exc}",
                context={"candidate_id": cid},
            ) from exc

        return self.encode_text(text, is_query=False)

    def encode_candidates(
        self,
        candidates: Sequence[object],
        *,
        batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Encode a collection of ``Candidate`` objects in batches.

        Args:
            candidates: Sequence of ``Candidate`` instances.
            batch_size: Override the instance batch size for this call.

        Returns:
            A 2-tuple of:

            - ``embeddings``: ``float32`` array of shape
              ``(len(candidates), embedding_dim)``.
            - ``candidate_ids``: List of ``candidate_id`` strings in the same
              order as ``embeddings``.

        Raises:
            EmbeddingError: If text extraction fails for any candidate, or if
                the encoder encounters an unrecoverable error.
        """
        if not candidates:
            return np.empty((0, self._get_dim()), dtype=np.float32), []

        _log.info("Encoding %d candidates ...", len(candidates))

        texts: List[str] = []
        ids: List[str] = []

        for cand in candidates:
            cid = getattr(cand, "candidate_id", "<unknown>")
            try:
                texts.append(cand.all_text())  # type: ignore[attr-defined]
                ids.append(cid)
            except Exception as exc:
                raise EmbeddingError(
                    f"Text extraction failed for candidate {cid}: {exc}",
                    context={"candidate_id": cid},
                ) from exc

        embeddings = self.encode_texts(texts, is_query=False, batch_size=batch_size)
        _log.info("Candidate encoding complete | n=%d", len(ids))
        return embeddings, ids

    def encode_job(self, job_profile: object) -> np.ndarray:
        """Encode a ``JobProfile`` using its pre-computed ``embedding_text`` field.

        ``JobProfile.embedding_text`` is a signal-dense string built by
        ``JobParser``; it already contains the title, responsibilities,
        required skills, and semantic tags in a query-optimised format.
        The BGE query prefix is applied because a job description is used as a
        *query* against the candidate corpus.

        Args:
            job_profile: A ``src.ranking.job_parser.JobProfile`` instance.

        Returns:
            ``float32`` L2-normalised embedding of shape ``(embedding_dim,)``.

        Raises:
            EmbeddingError: If ``embedding_text`` is missing or empty and no
                fallback text can be assembled from structured fields.
        """
        text: str = getattr(job_profile, "embedding_text", "")
        if not text or not text.strip():
            # Fallback: assemble a minimal representation from structured fields.
            title = getattr(job_profile, "title", "")
            get_skill_names = getattr(job_profile, "required_skill_names", None)
            skills = " ".join(get_skill_names()) if callable(get_skill_names) else ""
            text = f"{title} {skills}".strip()
            if not text:
                raise EmbeddingError(
                    "JobProfile has no embedding_text and no structured fields "
                    "to fall back on.",
                    context={"job_title": title},
                )
            _log.warning(
                "JobProfile.embedding_text is empty; using fallback text: '%s...'",
                text[:80],
            )

        return self.encode_text(text, is_query=True)

    # ------------------------------------------------------------------
    # Public API -- normalisation
    # ------------------------------------------------------------------

    def normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """L2-normalise a batch of embedding vectors.

        Vectors with a zero norm (produced for empty texts) are left as-is
        to avoid NaN propagation.

        Args:
            embeddings: ``float32`` array of shape ``(n, dim)`` or ``(dim,)``.

        Returns:
            L2-normalised ``float32`` array of the same shape as input.
        """
        arr = embeddings.astype(np.float32, copy=True)
        if arr.ndim == 1:
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr /= norm
            return arr

        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)  # Prevent division by zero.
        arr /= norms
        return arr

    # ------------------------------------------------------------------
    # Public API -- persistence
    # ------------------------------------------------------------------

    def save_embeddings(
        self,
        embeddings: np.ndarray,
        ids: List[str],
        output_path: Path,
    ) -> None:
        """Persist an embedding matrix and corresponding IDs to disk.

        Saves two files:

        - ``<stem>.npy``     -- raw ``float32`` embedding matrix.
        - ``<stem>.ids.pkl`` -- ordered list of ID strings.

        Args:
            embeddings: ``float32`` array of shape ``(n, dim)``.
            ids: List of string IDs, one per row in ``embeddings``.
            output_path: Base output path (without extension).

        Raises:
            EmbeddingError: If the shapes do not match or file I/O fails.
        """
        if embeddings.shape[0] != len(ids):
            raise EmbeddingError(
                f"Shape mismatch: embeddings has {embeddings.shape[0]} rows "
                f"but ids has {len(ids)} entries.",
            )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        npy_path = output_path.with_suffix(".npy")
        ids_path = output_path.with_suffix("").with_name(
            output_path.stem + ".ids.pkl"
        )

        try:
            np.save(npy_path, embeddings.astype(np.float32, copy=False))
            with ids_path.open("wb") as fh:
                pickle.dump(ids, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except OSError as exc:
            raise EmbeddingError(
                f"Failed to save embeddings to {output_path}: {exc}"
            ) from exc

        _log.info(
            "Embeddings saved | path=%s | n=%d | dim=%d",
            npy_path,
            embeddings.shape[0],
            embeddings.shape[1] if embeddings.ndim == 2 else -1,
        )

    def load_embeddings(self, input_path: Path) -> Tuple[np.ndarray, List[str]]:
        """Load a previously saved embedding matrix from disk.

        Expects files produced by :meth:`save_embeddings`.

        Args:
            input_path: Base path (without extension) as used in
                :meth:`save_embeddings`.

        Returns:
            A 2-tuple of:

            - ``embeddings``: ``float32`` array of shape ``(n, dim)``.
            - ``ids``: List of string IDs in row order.

        Raises:
            EmbeddingError: If any file is missing or corrupted, or if the
                loaded matrix does not match the model's expected dimension.
        """
        input_path = Path(input_path)
        npy_path = input_path.with_suffix(".npy")
        ids_path = input_path.with_suffix("").with_name(
            input_path.stem + ".ids.pkl"
        )

        for p in (npy_path, ids_path):
            if not p.exists():
                raise EmbeddingError(
                    f"Embedding file not found: {p}",
                    context={"path": str(p)},
                )

        try:
            embeddings: np.ndarray = np.load(
                npy_path, allow_pickle=False
            ).astype(np.float32, copy=False)
            with ids_path.open("rb") as fh:
                ids: List[str] = pickle.load(fh)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load embeddings from {input_path}: {exc}"
            ) from exc

        # Validate dimensions.
        if self._expected_dim > 0 and embeddings.ndim == 2:
            if embeddings.shape[1] != self._expected_dim:
                raise EmbeddingError(
                    f"Loaded embedding dimension {embeddings.shape[1]} does not "
                    f"match expected {self._expected_dim}.",
                    context={
                        "loaded_dim": embeddings.shape[1],
                        "expected_dim": self._expected_dim,
                    },
                )

        _log.info(
            "Embeddings loaded | path=%s | n=%d | dim=%d",
            npy_path,
            embeddings.shape[0],
            embeddings.shape[1] if embeddings.ndim == 2 else -1,
        )
        return embeddings, ids

    # ------------------------------------------------------------------
    # Public API -- streaming
    # ------------------------------------------------------------------

    def stream_encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: Optional[int] = None,
        is_query: bool = False,
    ) -> Generator["EmbeddingBatch", None, None]:
        """Stream-encode texts, yielding one :class:`EmbeddingBatch` per batch.

        Memory-efficient alternative to :meth:`encode_texts` when the full
        result matrix does not need to be materialised simultaneously.
        Suitable for encoding millions of candidates while writing results
        incrementally to a vector store.

        Args:
            texts: Full list of input texts.
            batch_size: Override the instance batch size for this call.
            is_query: Apply BGE query prefix when ``True``.

        Yields:
            :class:`EmbeddingBatch` for each successive chunk of ``batch_size``
            texts.
        """
        bs = batch_size or self._batch_size
        sanitised = [self._sanitise(t) for t in texts]
        total = len(sanitised)

        for batch_idx, start in enumerate(range(0, total, bs)):
            chunk = sanitised[start : start + bs]
            hits = 0
            misses_texts: List[str] = []
            misses_positions: List[int] = []

            # Cache lookup for the whole chunk.
            cached: Dict[int, np.ndarray] = {}
            for i, text in enumerate(chunk):
                vec = self._cache.get(text)
                if vec is not None:
                    cached[i] = vec
                    hits += 1
                else:
                    misses_texts.append(text)
                    misses_positions.append(i)

            # Encode cache misses.
            encode_time = 0.0
            if misses_texts:
                to_encode = [
                    f"{_BGE_QUERY_PREFIX}{t}" if is_query else t
                    for t in misses_texts
                ]
                t0 = time.perf_counter()
                raw = self._forward(to_encode)
                encode_time = time.perf_counter() - t0

                if self._normalize:
                    raw = self.normalize_embeddings(raw)

                for pos, text, vec in zip(misses_positions, misses_texts, raw):
                    self._cache.put(text, vec)
                    cached[pos] = vec

            # Assemble ordered result.
            dim = self._get_dim()
            batch_emb = np.zeros((len(chunk), dim), dtype=np.float32)
            for i in range(len(chunk)):
                if i in cached:
                    batch_emb[i] = cached[i]

            # Update cumulative stats.
            self._stats.total_texts += len(chunk)
            self._stats.total_cache_hits += hits
            self._stats.total_encoded += len(misses_texts)
            self._stats.total_encode_time_sec += encode_time

            yield EmbeddingBatch(
                texts=chunk,
                embeddings=batch_emb,
                cache_hits=hits,
                cache_misses=len(misses_texts),
                encode_time_sec=encode_time,
                batch_index=batch_idx,
            )

    # ------------------------------------------------------------------
    # Public API -- benchmarking
    # ------------------------------------------------------------------

    def benchmark(
        self,
        n_sentences: int = 256,
        sentence_length: int = 64,
        warmup_batches: int = 2,
    ) -> Dict[str, object]:
        """Measure encoder throughput on synthetic data.

        Generates ``n_sentences`` random texts of roughly ``sentence_length``
        words each, runs ``warmup_batches`` batches to warm up CUDA kernels,
        then times the full encoding run.

        Args:
            n_sentences: Number of synthetic sentences to benchmark.
            sentence_length: Approximate word count per sentence.
            warmup_batches: Number of warm-up batches (excluded from timing).

        Returns:
            Dictionary with keys:

            - ``sentences_per_second`` (float): Sustained throughput.
            - ``batch_latency_ms`` (float): Mean per-batch wall-clock time.
            - ``gpu_memory_mb`` (float): Peak VRAM usage (``-1`` on CPU / MPS).
            - ``embedding_dim`` (int): Output vector dimensionality.
            - ``model_name`` (str): Encoder model identifier.
            - ``device`` (str): Compute device string.
            - ``batch_size`` (int): Batch size used during the benchmark.
            - ``n_sentences`` (int): Number of sentences timed.
        """
        import random
        import string

        self._ensure_model_loaded()

        sentences = [
            " ".join(
                "".join(
                    random.choices(string.ascii_lowercase, k=random.randint(3, 10))
                )
                for _ in range(sentence_length)
            )
            for _ in range(n_sentences)
        ]

        # Warm-up pass (CUDA kernel compilation).
        warmup_texts = sentences[: self._batch_size * warmup_batches]
        if warmup_texts:
            self._forward(warmup_texts)

        # Timed run.
        latencies: List[float] = []
        t_total_start = time.perf_counter()

        for start in range(0, n_sentences, self._batch_size):
            chunk = sentences[start : start + self._batch_size]
            t0 = time.perf_counter()
            self._forward(chunk)
            latencies.append((time.perf_counter() - t0) * 1_000)

        total_time = time.perf_counter() - t_total_start

        # GPU memory snapshot.
        gpu_mb: float = -1.0
        try:
            import torch  # type: ignore[import]

            if self._device.startswith("cuda") and torch.cuda.is_available():
                gpu_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                self._stats.peak_gpu_memory_mb = gpu_mb
        except ImportError:
            pass

        result: Dict[str, object] = {
            "sentences_per_second": round(n_sentences / max(total_time, 1e-9), 1),
            "batch_latency_ms": round(
                sum(latencies) / max(len(latencies), 1), 2
            ),
            "gpu_memory_mb": round(gpu_mb, 1),
            "embedding_dim": self._get_dim(),
            "model_name": self._model_name,
            "device": self._device,
            "batch_size": self._batch_size,
            "n_sentences": n_sentences,
        }
        _log.info("Benchmark result: %s", result)
        return result

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    @property
    def statistics(self) -> EmbeddingStatistics:
        """Return the accumulated session statistics.

        Returns:
            :class:`EmbeddingStatistics` instance reflecting all encoding
            activity since the model was instantiated.
        """
        self._stats.embedding_dim = self._get_dim()
        return self._stats

    # ------------------------------------------------------------------
    # Private helpers -- model lifecycle
    # ------------------------------------------------------------------

    def _ensure_model_loaded(self) -> None:
        """Load the SentenceTransformer model if not already loaded.

        Raises:
            EmbeddingError: If the model cannot be instantiated.
        """
        if self._model is not None:
            return

        _log.info(
            "Loading encoder model '%s' onto device '%s' ...",
            self._model_name,
            self._device,
        )

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed.  "
                "Run: pip install sentence-transformers",
            ) from exc

        try:
            model = SentenceTransformer(
                self._model_name,
                device=self._device,
            )
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load model '{self._model_name}': {exc}",
                context={"model_name": self._model_name, "device": self._device},
            ) from exc

        model.max_seq_length = self._max_seq_length

        # Promote to FP16 on CUDA if requested.
        if self._use_fp16:
            try:
                model = model.half()
                _log.info("FP16 enabled on CUDA device '%s'.", self._device)
            except Exception as fp16_exc:  # noqa: BLE001
                _log.warning(
                    "FP16 promotion failed: %s -- continuing in FP32.", fp16_exc
                )

        self._model = model
        actual_dim: int = model.get_sentence_embedding_dimension()
        self._stats.embedding_dim = actual_dim

        if self._expected_dim > 0 and actual_dim != self._expected_dim:
            _log.warning(
                "Model dimension mismatch: expected %d, got %d.  "
                "Update EmbeddingConfig.embedding_dim.",
                self._expected_dim,
                actual_dim,
            )

        _log.info(
            "Model loaded | dim=%d | max_seq_length=%d | device=%s",
            actual_dim,
            self._max_seq_length,
            self._device,
        )

    # ------------------------------------------------------------------
    # Private helpers -- encoding
    # ------------------------------------------------------------------

    def _encode_unique(
        self,
        unique_texts: List[str],
        *,
        is_query: bool,
        batch_size: int,
    ) -> np.ndarray:
        """Encode a pre-deduplicated text list, integrating cache read/write.

        Args:
            unique_texts: Deduplicated, sanitised input texts.
            is_query: Apply BGE query prefix when ``True``.
            batch_size: Forward-pass batch size.

        Returns:
            ``float32`` array of shape ``(len(unique_texts), dim)``.
        """
        dim = self._get_dim()
        result = np.zeros((len(unique_texts), dim), dtype=np.float32)

        # Separate cache hits from misses.
        misses_idx: List[int] = []
        misses_text: List[str] = []

        for i, text in enumerate(unique_texts):
            cached = self._cache.get(text)
            if cached is not None:
                result[i] = cached
                self._stats.total_cache_hits += 1
            else:
                misses_idx.append(i)
                misses_text.append(text)

        if misses_text:
            to_encode = [
                f"{_BGE_QUERY_PREFIX}{t}" if is_query else t
                for t in misses_text
            ]

            # Encode with adaptive batch-size halving on OOM.
            encoded = self._forward_with_oom_recovery(
                to_encode, batch_size=batch_size
            )

            if self._normalize:
                encoded = self.normalize_embeddings(encoded)

            for local_i, (global_i, text) in enumerate(
                zip(misses_idx, misses_text)
            ):
                vec = encoded[local_i]
                result[global_i] = vec
                self._cache.put(text, vec)

            self._stats.total_encoded += len(misses_text)

        return result

    def _forward(self, texts: List[str]) -> np.ndarray:
        """Execute a single forward pass through the SentenceTransformer.

        Args:
            texts: Pre-processed input texts (BGE prefix already applied).

        Returns:
            ``float32`` embedding matrix of shape ``(len(texts), dim)``.
        """
        self._ensure_model_loaded()
        t0 = time.perf_counter()

        try:
            import torch  # type: ignore[import]

            with torch.no_grad():
                raw = self._model.encode(  # type: ignore[union-attr]
                    texts,
                    batch_size=self._batch_size,
                    show_progress_bar=self._show_progress,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                )
        except ImportError:
            raw = self._model.encode(  # type: ignore[union-attr]
                texts,
                batch_size=self._batch_size,
                show_progress_bar=self._show_progress,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )

        self._stats.total_encode_time_sec += time.perf_counter() - t0

        arr = np.array(raw, dtype=np.float32)
        self._validate_embeddings(arr)
        return arr

    def _forward_with_oom_recovery(
        self,
        texts: List[str],
        batch_size: int,
    ) -> np.ndarray:
        """Encode with GPU OOM recovery via progressive batch-size halving.

        If a ``RuntimeError`` containing ``"out of memory"`` is raised,
        the batch size is halved and encoding is retried until ``batch_size``
        reaches zero, at which point the device is downgraded to CPU and a
        final retry is attempted.

        Args:
            texts: Input texts (BGE prefix already applied if needed).
            batch_size: Initial forward-pass batch size.

        Returns:
            ``float32`` embedding matrix.

        Raises:
            EmbeddingError: If encoding fails even on CPU.
        """
        current_bs = batch_size
        while current_bs >= 1:
            try:
                return self._forward_batched(texts, batch_size=current_bs)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    new_bs = current_bs // 2
                    _log.warning(
                        "GPU OOM at batch_size=%d -- halving to %d.",
                        current_bs,
                        new_bs,
                    )
                    self._free_gpu_cache()
                    current_bs = new_bs
                else:
                    raise EmbeddingError(
                        f"Encoder forward pass failed: {exc}"
                    ) from exc

        # OOM even at batch_size=1: fall back to CPU.
        _log.error(
            "GPU OOM at batch_size=1; falling back to CPU for this batch."
        )
        self._device = "cpu"
        self._model = None  # Force model reload on CPU.
        try:
            self._ensure_model_loaded()
            return self._forward_batched(texts, batch_size=32)
        except Exception as exc:
            raise EmbeddingError(
                f"Encoding failed on CPU fallback: {exc}"
            ) from exc

    def _forward_batched(self, texts: List[str], batch_size: int) -> np.ndarray:
        """Run the SentenceTransformer encode in sequential sub-batches.

        Args:
            texts: Input texts.
            batch_size: Sub-batch size for the forward pass.

        Returns:
            Concatenated ``float32`` array of shape ``(len(texts), dim)``.
        """
        self._ensure_model_loaded()
        chunks: List[np.ndarray] = []

        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            raw = self._model.encode(  # type: ignore[union-attr]
                chunk,
                batch_size=batch_size,
                show_progress_bar=(
                    self._show_progress and len(texts) > batch_size
                ),
                convert_to_numpy=True,
                normalize_embeddings=False,
            )
            chunks.append(np.array(raw, dtype=np.float32))

        return np.vstack(chunks) if len(chunks) > 1 else chunks[0]

    # ------------------------------------------------------------------
    # Private helpers -- utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve ``"auto"`` to the best available compute device.

        Detection order: CUDA > MPS > CPU.

        Args:
            device: Raw device string from config or constructor argument.

        Returns:
            Concrete device string: ``"cuda"``, ``"mps"``, or ``"cpu"``.
        """
        if device.lower() != "auto":
            return device.lower()

        try:
            import torch  # type: ignore[import]

            if torch.cuda.is_available():
                _log.debug("Auto-detected CUDA device.")
                return "cuda"
            if (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                _log.debug("Auto-detected Apple MPS device.")
                return "mps"
        except ImportError:
            _log.debug("PyTorch not installed; defaulting to CPU.")

        return "cpu"

    def _get_dim(self) -> int:
        """Return the embedding dimensionality, loading the model if needed.

        Returns:
            Integer output dimensionality.
        """
        if self._model is not None:
            return self._model.get_sentence_embedding_dimension()  # type: ignore[union-attr]
        return self._expected_dim or _DEFAULT_EMBEDDING_DIM

    @staticmethod
    def _sanitise(text: str) -> str:
        """Normalise whitespace and return a cleaned string.

        Empty or whitespace-only texts are returned as an empty string; the
        encoder produces a zero vector for these in the output matrix.

        Args:
            text: Raw input text.

        Returns:
            Cleaned string (may be empty).
        """
        if not text:
            return ""
        cleaned = " ".join(text.split())
        if len(cleaned) < _MIN_TEXT_LENGTH:
            return ""
        return cleaned

    @staticmethod
    def _dedup(texts: List[str]) -> Tuple[List[str], np.ndarray]:
        """De-duplicate texts while preserving the original order mapping.

        Args:
            texts: Sanitised input texts (may contain duplicates).

        Returns:
            A 2-tuple of:

            - ``unique_texts``: Ordered list of distinct texts.
            - ``inverse``: Integer index array of shape ``(len(texts),)``
              such that ``unique_texts[inverse[i]] == texts[i]``.
        """
        seen: Dict[str, int] = {}
        unique: List[str] = []
        inverse = np.empty(len(texts), dtype=np.int64)

        for i, text in enumerate(texts):
            if text not in seen:
                seen[text] = len(unique)
                unique.append(text)
            inverse[i] = seen[text]

        return unique, inverse

    def _validate_embeddings(self, arr: np.ndarray) -> None:
        """Raise ``EmbeddingError`` if the embedding matrix is malformed.

        Checks for:

        - Non-2-D shape (must be a matrix, not a 1-D vector or 3-D tensor).
        - NaN or Inf values (indicate a degenerate forward pass or FP16 overflow).
        - Dimension mismatch with ``_expected_dim``.

        Args:
            arr: NumPy array returned by the encoder.

        Raises:
            EmbeddingError: If any check fails.
        """
        if arr.ndim != 2:
            raise EmbeddingError(
                f"Expected 2-D embedding matrix, got shape {arr.shape}.",
                context={"shape": arr.shape},
            )

        if not np.all(np.isfinite(arr)):
            raise EmbeddingError(
                "Embedding matrix contains NaN or Inf values.  "
                "This may indicate a model issue or FP16 overflow.",
                context={"shape": arr.shape},
            )

        if self._expected_dim > 0 and arr.shape[1] != self._expected_dim:
            raise EmbeddingError(
                f"Embedding dimension mismatch: expected {self._expected_dim}, "
                f"got {arr.shape[1]}.",
                context={
                    "expected": self._expected_dim,
                    "actual": arr.shape[1],
                },
            )

    @staticmethod
    def _free_gpu_cache() -> None:
        """Attempt to free GPU VRAM (no-op if PyTorch is not available)."""
        try:
            import torch  # type: ignore[import]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


# ---------------------------------------------------------------------------
# Module-level convenience API
# ---------------------------------------------------------------------------

# Singleton instance (lazy; initialised on the first call to any module fn).
_default_model: Optional[EmbeddingModel] = None
_model_lock = threading.Lock()


def _get_default_model() -> EmbeddingModel:
    """Return the module-level singleton ``EmbeddingModel``, creating it if needed.

    Returns:
        The shared ``EmbeddingModel`` instance.
    """
    global _default_model  # noqa: PLW0603

    with _model_lock:
        if _default_model is None:
            _default_model = EmbeddingModel()
    return _default_model


def load_model(
    model_name: str = _DEFAULT_MODEL_NAME,
    *,
    device: str = "auto",
    use_fp16: bool = False,
    batch_size: int = 64,
    cache_dir: Optional[Path] = None,
    cache_enabled: bool = True,
    expected_dim: int = _DEFAULT_EMBEDDING_DIM,
) -> EmbeddingModel:
    """Create, load, and return an ``EmbeddingModel`` instance.

    This is the primary entry point for callers that do not have an
    ``AppConfig`` available (e.g., notebooks, scripts, and unit tests).
    For production pipelines, prefer :meth:`EmbeddingModel.from_config`.

    Args:
        model_name: HuggingFace model ID or local path.
        device: Compute device string (``"auto"``, ``"cuda"``, ``"mps"``,
            ``"cpu"``).
        use_fp16: Enable half-precision inference on CUDA.
        batch_size: Number of texts per encoder forward pass.
        cache_dir: Root directory for the persistent disk cache.
        cache_enabled: Master switch for both cache tiers.
        expected_dim: Expected output dimensionality (``0`` skips the check).

    Returns:
        A fully initialised and model-loaded ``EmbeddingModel`` instance.
    """
    model = EmbeddingModel(
        model_name=model_name,
        device=device,
        use_fp16=use_fp16,
        batch_size=batch_size,
        cache_dir=cache_dir,
        cache_enabled=cache_enabled,
        expected_dim=expected_dim,
    )
    model.load_model()
    return model


def encode_text(text: str, *, is_query: bool = False) -> np.ndarray:
    """Encode a single text using the module-level singleton model.

    Args:
        text: Input text string.
        is_query: Apply the BGE query prefix when ``True``.

    Returns:
        ``float32`` L2-normalised embedding vector of shape ``(embedding_dim,)``.
    """
    return _get_default_model().encode_text(text, is_query=is_query)


def encode_texts(
    texts: Sequence[str],
    *,
    is_query: bool = False,
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """Encode a sequence of texts using the module-level singleton model.

    Args:
        texts: Input text sequence.
        is_query: Apply the BGE query prefix when ``True``.
        batch_size: Override the default batch size.

    Returns:
        ``float32`` matrix of shape ``(len(texts), embedding_dim)``.
    """
    return _get_default_model().encode_texts(
        texts, is_query=is_query, batch_size=batch_size
    )


def encode_candidate(candidate: object) -> np.ndarray:
    """Encode a single ``Candidate`` using the module-level singleton model.

    Args:
        candidate: A ``src.core.models.Candidate`` instance.

    Returns:
        ``float32`` embedding vector of shape ``(embedding_dim,)``.
    """
    return _get_default_model().encode_candidate(candidate)


def encode_candidates(
    candidates: Sequence[object],
    *,
    batch_size: Optional[int] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Encode a collection of ``Candidate`` objects using the singleton model.

    Args:
        candidates: Sequence of ``Candidate`` instances.
        batch_size: Override the default batch size.

    Returns:
        Tuple of (embeddings array of shape ``(n, dim)``, candidate_ids list).
    """
    return _get_default_model().encode_candidates(
        candidates, batch_size=batch_size
    )


def encode_job(job_profile: object) -> np.ndarray:
    """Encode a ``JobProfile`` using the module-level singleton model.

    Args:
        job_profile: A ``src.ranking.job_parser.JobProfile`` instance.

    Returns:
        ``float32`` embedding vector of shape ``(embedding_dim,)``.
    """
    return _get_default_model().encode_job(job_profile)


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalise an embedding matrix using the module-level singleton model.

    Args:
        embeddings: ``float32`` array of shape ``(n, dim)`` or ``(dim,)``.

    Returns:
        L2-normalised ``float32`` array of the same shape.
    """
    return _get_default_model().normalize_embeddings(embeddings)


def save_embeddings(
    embeddings: np.ndarray,
    ids: List[str],
    output_path: Path,
) -> None:
    """Persist embeddings using the module-level singleton model.

    Args:
        embeddings: ``float32`` array of shape ``(n, dim)``.
        ids: Ordered list of string IDs.
        output_path: Base output path (without extension).
    """
    _get_default_model().save_embeddings(embeddings, ids, output_path)


def load_embeddings(input_path: Path) -> Tuple[np.ndarray, List[str]]:
    """Load embeddings using the module-level singleton model.

    Args:
        input_path: Base path (without extension) from :func:`save_embeddings`.

    Returns:
        Tuple of (embeddings array of shape ``(n, dim)``, ids list).
    """
    return _get_default_model().load_embeddings(input_path)
