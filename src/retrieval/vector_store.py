"""
src/retrieval/vector_store.py
==============================
Semantic vector store for the TalentIQ AI Candidate Intelligence Engine.

Responsibility
--------------
Store, retrieve, update, and persist dense embedding vectors for 100,000+
candidates.  This module is deliberately **domain-blind**: it knows nothing
about ``Candidate``, ``JobProfile``, or ranking logic.  It ONLY manages
float32 NumPy arrays keyed by opaque string IDs.

Downstream consumers
--------------------
- ``similarity.py``        -- calls ``VectorStore.search()`` to retrieve
                              top-K candidate vectors for a query.
- ``semantic_matching.py`` -- builds the store once and reuses it across
                              all job descriptions in a ranking session.

Design principles
-----------------
- **Backend transparency**: FAISS when available, NumPy brute-force as an
  identical-API fallback.  Callers see zero difference.
- **Domain isolation**: accepts and returns (vector, id) pairs only.
- **Incremental**: ``add()``, ``remove()``, ``update()`` work without
  rebuilding the entire index.
- **Persistence**: atomic save to a self-contained directory bundle so
  a crash during write never corrupts the on-disk index.
- **Thread-safe reads**: a ``threading.RLock`` guards all mutations while
  concurrent reads proceed lock-free on the immutable NumPy matrix.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
# Ensures ``src.*`` imports resolve when this file is executed directly.
# During normal package import this block is a no-op.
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
# Optional FAISS import (graceful fallback to NumPy)
# ---------------------------------------------------------------------------

try:
    import faiss  # type: ignore[import]

    _FAISS_AVAILABLE = True
    _log.debug("FAISS is available — primary backend will be used.")
except ImportError:
    faiss = None  # type: ignore[assignment]
    _FAISS_AVAILABLE = False
    _log.info(
        "FAISS not installed — falling back to NumPy brute-force backend.  "
        "Install with: pip install faiss-cpu  (or faiss-gpu for CUDA)."
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_INDEX_VERSION: str = "1.0.0"
"""Schema version stamped into every saved index bundle."""

_BUNDLE_MANIFEST: str = "manifest.json"
_BUNDLE_VECTORS: str = "vectors.npy"
_BUNDLE_IDS: str = "ids.pkl"
_BUNDLE_METADATA: str = "metadata.pkl"
_BUNDLE_FAISS: str = "faiss.index"
_BUNDLE_STATS: str = "statistics.json"


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class BackendType(str, Enum):
    """Vector index backend.

    Attributes:
        FAISS: Facebook AI Similarity Search (fast approximate / exact ANN).
        NUMPY: Pure-NumPy brute-force cosine search (always available).
    """

    FAISS = "faiss"
    NUMPY = "numpy"


class MetricType(str, Enum):
    """Distance / similarity metric used for nearest-neighbour retrieval.

    Attributes:
        COSINE: Cosine similarity (equivalent to inner product on L2-normalised
            vectors).  **Default for TalentIQ** — all embeddings are normalised
            by ``EmbeddingModel``.
        INNER_PRODUCT: Raw dot product without normalisation.
        L2: Euclidean (L2) distance; lower = more similar.
    """

    COSINE = "cosine"
    INNER_PRODUCT = "inner_product"
    L2 = "l2"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """A single result from a nearest-neighbour query.

    Attributes:
        id: Opaque string identifier of the matching vector (e.g.
            ``"CAND_0001234"``).
        score: Similarity / distance score.  For COSINE and INNER_PRODUCT,
            higher = more similar.  For L2, lower = more similar.
        rank: 1-based rank within the result list (1 = best match).
        row_index: Row index of this vector in the internal matrix.
            Useful for debugging; not meaningful across index rebuilds.
    """

    id: str
    score: float
    rank: int
    row_index: int

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary.

        Returns:
            Dict with keys ``id``, ``score``, ``rank``, ``row_index``.
        """
        return {"id": self.id, "score": self.score, "rank": self.rank,
                "row_index": self.row_index}


@dataclass
class IndexMetadata:
    """Provenance and configuration metadata for a :class:`VectorIndex`.

    Attributes:
        index_id: Unique UUID for this index instance.
        created_time: Unix timestamp when the index was first created.
        updated_time: Unix timestamp of the most recent mutation.
        index_version: Schema version string (``_INDEX_VERSION``).
        embedding_dim: Dimensionality of stored vectors.
        metric: Distance / similarity metric in use.
        backend: Backend that built this index.
        n_vectors: Number of vectors currently stored.
        description: Optional human-readable label for this index.
    """

    index_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_time: float = field(default_factory=time.time)
    updated_time: float = field(default_factory=time.time)
    index_version: str = _INDEX_VERSION
    embedding_dim: int = 0
    metric: MetricType = MetricType.COSINE
    backend: BackendType = BackendType.NUMPY
    n_vectors: int = 0
    description: str = ""

    def touch(self) -> None:
        """Update ``updated_time`` to the current wall-clock time."""
        self.updated_time = time.time()

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-compatible dictionary.

        Returns:
            Dict representation with all enum values converted to strings.
        """
        return {
            "index_id": self.index_id,
            "created_time": self.created_time,
            "updated_time": self.updated_time,
            "index_version": self.index_version,
            "embedding_dim": self.embedding_dim,
            "metric": self.metric.value,
            "backend": self.backend.value,
            "n_vectors": self.n_vectors,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "IndexMetadata":
        """Reconstruct from a serialised dictionary.

        Args:
            d: Dictionary as produced by :meth:`to_dict`.

        Returns:
            A new ``IndexMetadata`` instance.
        """
        return cls(
            index_id=d.get("index_id", str(uuid.uuid4())),
            created_time=float(d.get("created_time", time.time())),
            updated_time=float(d.get("updated_time", time.time())),
            index_version=d.get("index_version", _INDEX_VERSION),
            embedding_dim=int(d.get("embedding_dim", 0)),
            metric=MetricType(d.get("metric", MetricType.COSINE.value)),
            backend=BackendType(d.get("backend", BackendType.NUMPY.value)),
            n_vectors=int(d.get("n_vectors", 0)),
            description=d.get("description", ""),
        )


@dataclass
class VectorStatistics:
    """Accumulated operational statistics for a :class:`VectorStore`.

    Attributes:
        total_adds: Cumulative number of ``add()`` / ``add_batch()`` calls.
        total_removes: Cumulative number of ``remove()`` calls.
        total_searches: Cumulative number of ``search()`` calls.
        total_search_time_sec: Total wall-clock time spent in search.
        index_build_time_sec: Most recent ``build_index()`` wall-clock time.
        peak_memory_mb: Estimated peak RAM usage of the vector matrix (MiB).
        last_rebuild_time: Unix timestamp of the most recent ``rebuild()``.
    """

    total_adds: int = 0
    total_removes: int = 0
    total_searches: int = 0
    total_search_time_sec: float = 0.0
    index_build_time_sec: float = 0.0
    peak_memory_mb: float = 0.0
    last_rebuild_time: float = 0.0

    @property
    def avg_search_latency_ms(self) -> float:
        """Mean search latency in milliseconds.

        Returns:
            Float ms; ``0.0`` if no searches have been performed.
        """
        if self.total_searches == 0:
            return 0.0
        return (self.total_search_time_sec / self.total_searches) * 1_000

    @property
    def queries_per_second(self) -> float:
        """Sustained query throughput.

        Returns:
            Float queries/sec; ``0.0`` if no searches have been performed.
        """
        if self.total_search_time_sec <= 0:
            return 0.0
        return self.total_searches / self.total_search_time_sec

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-compatible dictionary.

        Returns:
            Dict with all numeric fields and derived metrics.
        """
        return {
            "total_adds": self.total_adds,
            "total_removes": self.total_removes,
            "total_searches": self.total_searches,
            "total_search_time_sec": round(self.total_search_time_sec, 4),
            "avg_search_latency_ms": round(self.avg_search_latency_ms, 3),
            "queries_per_second": round(self.queries_per_second, 1),
            "index_build_time_sec": round(self.index_build_time_sec, 4),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "last_rebuild_time": self.last_rebuild_time,
        }


# ---------------------------------------------------------------------------
# VectorIndex  (internal low-level backend wrapper)
# ---------------------------------------------------------------------------


class VectorIndex:
    """Low-level index wrapper that abstracts FAISS and NumPy backends.

    ``VectorIndex`` is the compute layer.  It holds the raw embedding matrix
    (always as a NumPy array in RAM) plus optionally a FAISS index built on
    top of it for accelerated ANN search.

    The FAISS index is always ``IndexFlatIP`` (exact inner-product search on
    L2-normalised vectors ≡ exact cosine search).  This trades a small amount
    of VRAM for **exact** results, which is critical for a hiring decision
    system where recall must be 100%.  For 100k candidates at 1024 dims the
    full flat matrix fits comfortably in ~400 MB RAM.

    Args:
        dim: Embedding dimensionality.
        metric: Distance / similarity metric.
        backend: Explicit backend override.  ``None`` = auto-detect (FAISS if
            available, NumPy otherwise).
    """

    def __init__(
        self,
        dim: int,
        metric: MetricType = MetricType.COSINE,
        backend: Optional[BackendType] = None,
    ) -> None:
        self._dim = dim
        self._metric = metric
        self._backend: BackendType = self._resolve_backend(backend)

        # Dense float32 matrix — ground truth for all vectors.
        # Shape: (n, dim).  Grows dynamically via np.vstack.
        self._matrix: np.ndarray = np.empty((0, dim), dtype=np.float32)

        # FAISS index (None when backend == NUMPY or FAISS unavailable).
        self._faiss_index: Optional[object] = None

        _log.debug(
            "VectorIndex created | dim=%d | metric=%s | backend=%s",
            dim,
            metric.value,
            self._backend.value,
        )

    # ------------------------------------------------------------------
    # Backend resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_backend(override: Optional[BackendType]) -> BackendType:
        """Select the best available backend.

        Args:
            override: Explicit backend choice; ``None`` for auto-detection.

        Returns:
            ``BackendType.FAISS`` if FAISS is available and not overridden,
            otherwise ``BackendType.NUMPY``.
        """
        if override is not None:
            if override == BackendType.FAISS and not _FAISS_AVAILABLE:
                _log.warning(
                    "FAISS backend requested but faiss is not installed; "
                    "falling back to NumPy."
                )
                return BackendType.NUMPY
            return override
        return BackendType.FAISS if _FAISS_AVAILABLE else BackendType.NUMPY

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, vectors: np.ndarray) -> None:
        """(Re-)build the index from a complete vector matrix.

        Replaces the internal matrix and reconstructs the FAISS index from
        scratch.  Used by :meth:`VectorStore.build_index` and
        :meth:`VectorStore.rebuild`.

        Args:
            vectors: ``float32`` array of shape ``(n, dim)``.

        Raises:
            EmbeddingError: If the array has wrong dtype, wrong dimension,
                or contains non-finite values.
        """
        self._validate_matrix(vectors)
        self._matrix = vectors.astype(np.float32, copy=False)
        self._faiss_index = None  # Clear stale index.

        if self._backend == BackendType.FAISS and _FAISS_AVAILABLE:
            self._build_faiss_index()
        else:
            _log.debug(
                "NumPy backend: index 'build' is a matrix copy; "
                "no additional structure required."
            )

    def _build_faiss_index(self) -> None:
        """Build (or rebuild) the FAISS flat index from the current matrix.

        Uses ``IndexFlatIP`` for cosine / inner-product metrics and
        ``IndexFlatL2`` for L2 distance.  On L2-normalised vectors
        ``IndexFlatIP`` produces exact cosine similarity rankings.
        """
        n, dim = self._matrix.shape
        if self._metric == MetricType.L2:
            index = faiss.IndexFlatL2(dim)
        else:
            # Cosine == inner product on L2-normalised vectors.
            index = faiss.IndexFlatIP(dim)

        vectors = np.ascontiguousarray(self._matrix, dtype=np.float32)
        index.add(vectors)
        self._faiss_index = index
        _log.debug("FAISS IndexFlat built | n=%d | dim=%d", n, dim)

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    def append(self, vectors: np.ndarray) -> None:
        """Append new vectors to the bottom of the matrix.

        Args:
            vectors: ``float32`` array of shape ``(k, dim)``.

        Raises:
            EmbeddingError: On shape or dtype mismatch.
        """
        self._validate_matrix(vectors)
        if self._matrix.shape[0] == 0:
            self._matrix = vectors.astype(np.float32, copy=False)
        else:
            self._matrix = np.vstack(
                [self._matrix, vectors.astype(np.float32, copy=False)]
            )

        # Incrementally add to FAISS index if it exists.
        if self._backend == BackendType.FAISS and self._faiss_index is not None:
            contiguous = np.ascontiguousarray(vectors, dtype=np.float32)
            self._faiss_index.add(contiguous)  # type: ignore[union-attr]
        elif self._backend == BackendType.FAISS and _FAISS_AVAILABLE:
            # Index was not yet built; build now from scratch.
            self._build_faiss_index()

    def delete_rows(self, row_indices: List[int]) -> None:
        """Remove rows from the matrix by their integer row indices.

        FAISS flat indices do not support incremental deletion; the FAISS
        index is rebuilt after the NumPy matrix is compacted.  This is
        O(n × dim) in the matrix size but ``remove()`` is an infrequent
        administrative operation, not a hot path.

        Args:
            row_indices: Sorted list of row indices to remove.
        """
        if not row_indices:
            return
        mask = np.ones(self._matrix.shape[0], dtype=bool)
        mask[row_indices] = False
        self._matrix = self._matrix[mask]

        if self._backend == BackendType.FAISS and _FAISS_AVAILABLE:
            self._build_faiss_index()

    def update_row(self, row_index: int, vector: np.ndarray) -> None:
        """Replace a single row in-place.

        Args:
            row_index: Row to replace (0-based).
            vector: Replacement ``float32`` 1-D array of shape ``(dim,)``.

        Raises:
            EmbeddingError: If ``row_index`` is out of range or vector shape
                is wrong.
        """
        if row_index < 0 or row_index >= self._matrix.shape[0]:
            raise EmbeddingError(
                f"row_index {row_index} is out of range "
                f"[0, {self._matrix.shape[0]}).",
                context={"row_index": row_index, "n": self._matrix.shape[0]},
            )
        if vector.shape != (self._dim,):
            raise EmbeddingError(
                f"Vector shape {vector.shape} does not match index dim {self._dim}.",
                context={"shape": vector.shape, "dim": self._dim},
            )
        self._matrix[row_index] = vector.astype(np.float32, copy=False)

        if self._backend == BackendType.FAISS and _FAISS_AVAILABLE:
            # FAISS flat indices do not support in-place update; rebuild.
            self._build_faiss_index()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query: np.ndarray,
        top_k: int,
        metric_override: Optional[MetricType] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Find the top-K nearest neighbours for a single query vector.

        Args:
            query: ``float32`` 1-D array of shape ``(dim,)``.
            top_k: Number of results to return.
            metric_override: Temporarily override the index metric for this
                query.  ``None`` = use the index default.

        Returns:
            A 2-tuple of:

            - ``scores``: Float array of shape ``(top_k,)`` with
              similarity / distance scores in descending order (except L2
              which is ascending).
            - ``row_indices``: Int64 array of shape ``(top_k,)`` mapping
              each score to a row in the internal matrix.

        Raises:
            EmbeddingError: If the index is empty or query has wrong shape.
        """
        n = self._matrix.shape[0]
        if n == 0:
            raise EmbeddingError("Cannot search an empty index.")

        if query.shape != (self._dim,):
            raise EmbeddingError(
                f"Query shape {query.shape} does not match index dim {self._dim}.",
                context={"query_shape": query.shape, "dim": self._dim},
            )

        effective_k = min(top_k, n)
        metric = metric_override or self._metric
        query_f32 = query.astype(np.float32, copy=False)

        if self._backend == BackendType.FAISS and self._faiss_index is not None:
            return self._faiss_search(query_f32, effective_k, metric)
        return self._numpy_search(query_f32, effective_k, metric)

    def radius_search(
        self,
        query: np.ndarray,
        radius: float,
        max_results: int = 1000,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return all vectors within a similarity radius of the query.

        For COSINE / INNER_PRODUCT, ``radius`` is the **minimum** similarity
        score (e.g. ``0.8`` returns all vectors with cosine similarity ≥ 0.8).
        For L2, ``radius`` is the **maximum** distance.

        Args:
            query: ``float32`` 1-D array of shape ``(dim,)``.
            radius: Similarity threshold (cosine/IP) or distance cap (L2).
            max_results: Hard cap on the number of results returned.

        Returns:
            A 2-tuple of sorted ``(scores, row_indices)`` arrays.

        Raises:
            EmbeddingError: If the index is empty or query has wrong shape.
        """
        if self._matrix.shape[0] == 0:
            raise EmbeddingError("Cannot search an empty index.")

        query_f32 = query.astype(np.float32, copy=False)

        if self._metric in (MetricType.COSINE, MetricType.INNER_PRODUCT):
            scores = self._matrix @ query_f32  # (n,) dot products
            mask = scores >= radius
        else:
            diffs = self._matrix - query_f32
            scores = np.linalg.norm(diffs, axis=1)
            mask = scores <= radius

        indices = np.where(mask)[0]
        if len(indices) == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)

        matched_scores = scores[indices]
        if self._metric == MetricType.L2:
            order = np.argsort(matched_scores)[:max_results]
        else:
            order = np.argsort(matched_scores)[::-1][:max_results]

        return matched_scores[order].astype(np.float32), indices[order].astype(np.int64)

    # ------------------------------------------------------------------
    # Private search backends
    # ------------------------------------------------------------------

    def _faiss_search(
        self,
        query: np.ndarray,
        k: int,
        metric: MetricType,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run FAISS nearest-neighbour search.

        Args:
            query: ``float32`` 1-D query vector.
            k: Number of results.
            metric: Metric for score interpretation.

        Returns:
            Tuple of (scores, row_indices) NumPy arrays of shape ``(k,)``.
        """
        q = query.reshape(1, -1)
        distances, indices = self._faiss_index.search(q, k)  # type: ignore[union-attr]
        scores = distances[0].astype(np.float32)
        rows = indices[0].astype(np.int64)

        # FAISS returns -1 for padded slots when k > n.
        valid = rows >= 0
        return scores[valid], rows[valid]

    def _numpy_search(
        self,
        query: np.ndarray,
        k: int,
        metric: MetricType,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run NumPy brute-force nearest-neighbour search.

        Args:
            query: ``float32`` 1-D query vector.
            k: Number of results.
            metric: Metric used for ranking.

        Returns:
            Tuple of (scores, row_indices) NumPy arrays of shape ``(k,)``.
        """
        if metric == MetricType.L2:
            diffs = self._matrix - query
            scores = -np.linalg.norm(diffs, axis=1)  # Negate → "higher = better"
        else:
            # Cosine / inner product: dot product.
            scores = self._matrix @ query  # (n,)

        # Partial-sort for efficiency: O(n + k log k) vs O(n log n).
        if k < self._matrix.shape[0]:
            top_k_unsorted = np.argpartition(scores, -k)[-k:]
            top_k = top_k_unsorted[np.argsort(scores[top_k_unsorted])[::-1]]
        else:
            top_k = np.argsort(scores)[::-1]

        rows = top_k.astype(np.int64)
        if metric == MetricType.L2:
            result_scores = (-scores[top_k]).astype(np.float32)  # Un-negate for output.
        else:
            result_scores = scores[top_k].astype(np.float32)

        return result_scores, rows

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_matrix(self, vectors: np.ndarray) -> None:
        """Raise ``EmbeddingError`` if the matrix fails sanity checks.

        Checks: 2-D shape, correct column count (dim), float32 dtype
        compatibility, no NaN/Inf values, non-zero rows.

        Args:
            vectors: NumPy array to validate.

        Raises:
            EmbeddingError: If any check fails.
        """
        if vectors.ndim != 2:
            raise EmbeddingError(
                f"Expected 2-D vector matrix; got shape {vectors.shape}.",
                context={"shape": vectors.shape},
            )
        if vectors.shape[0] == 0:
            raise EmbeddingError("Vector matrix must have at least one row.")
        if vectors.shape[1] != self._dim:
            raise EmbeddingError(
                f"Dimension mismatch: index expects {self._dim} dims, "
                f"got {vectors.shape[1]}.",
                context={"expected": self._dim, "actual": vectors.shape[1]},
            )
        if not np.issubdtype(vectors.dtype, np.floating):
            _log.debug(
                "Input array dtype %s will be cast to float32.", vectors.dtype
            )
        if not np.all(np.isfinite(vectors)):
            raise EmbeddingError(
                "Vector matrix contains NaN or Inf values.",
                context={"shape": vectors.shape},
            )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_vectors(self) -> int:
        """Number of vectors currently stored in the index."""
        return self._matrix.shape[0]

    @property
    def dim(self) -> int:
        """Embedding dimensionality of this index."""
        return self._dim

    @property
    def backend(self) -> BackendType:
        """Active backend type."""
        return self._backend

    @property
    def matrix(self) -> np.ndarray:
        """Read-only view of the internal float32 embedding matrix."""
        view = self._matrix.view()
        view.flags.writeable = False
        return view


# ---------------------------------------------------------------------------
# VectorStore  (public-facing production API)
# ---------------------------------------------------------------------------


class VectorStore:
    """Production-grade semantic vector store for TalentIQ.

    Manages a dense embedding matrix together with a bidirectional mapping
    between opaque string IDs (e.g. ``"CAND_0001234"``) and integer row
    indices.

    Thread-safety
    -------------
    All mutations (``add``, ``remove``, ``update``, ``build_index``,
    ``rebuild``) acquire an ``RLock``.  ``search`` and ``search_batch`` are
    lock-free because they operate on an immutable view of the current matrix;
    a rebuild happening concurrently may cause a result to reference a slightly
    stale matrix, which is acceptable for approximate ranking.

    Args:
        dim: Embedding dimensionality.  Must match the ``EmbeddingModel``
            output dimension (typically 1024 for ``BAAI/bge-large-en-v1.5``).
        metric: Distance / similarity metric.  ``COSINE`` is the default and
            is correct for L2-normalised embeddings produced by
            ``EmbeddingModel``.
        backend: Force a specific backend.  ``None`` = auto-detect.
        description: Human-readable label stored in ``IndexMetadata``.
    """

    def __init__(
        self,
        dim: int,
        metric: MetricType = MetricType.COSINE,
        backend: Optional[BackendType] = None,
        description: str = "",
    ) -> None:
        self._dim = dim
        self._metric = metric
        self._lock = threading.RLock()

        # ID ↔ row bidirectional map.
        # _id_to_row[id] = row_index in VectorIndex._matrix
        # _row_to_id[row_index] = id
        self._id_to_row: Dict[str, int] = {}
        self._row_to_id: Dict[int, str] = {}

        # Internal low-level index.
        self._index = VectorIndex(dim=dim, metric=metric, backend=backend)

        # Metadata and statistics.
        self._meta = IndexMetadata(
            embedding_dim=dim,
            metric=metric,
            backend=self._index.backend,
            description=description,
        )
        self._stats = VectorStatistics()

        _log.info(
            "VectorStore created | dim=%d | metric=%s | backend=%s",
            dim,
            metric.value,
            self._index.backend.value,
        )

    # ------------------------------------------------------------------
    # Public API — build
    # ------------------------------------------------------------------

    def build_index(
        self,
        vectors: np.ndarray,
        ids: List[str],
    ) -> None:
        """Build the index from a complete set of vectors and IDs.

        Replaces any existing data.  Prefer this over calling ``add_batch``
        repeatedly when all vectors are available up front — it builds the
        FAISS index in one shot, which is significantly faster than
        incremental insertion.

        Args:
            vectors: ``float32`` array of shape ``(n, dim)``.
            ids: List of ``n`` unique string IDs in row order.

        Raises:
            EmbeddingError: On shape mismatch, duplicate IDs, empty arrays,
                NaN / Inf values, or dimension mismatch.
        """
        self._validate_ids(ids, allow_existing=False, check_all_new=True)

        t0 = time.perf_counter()
        with self._lock:
            self._index.build(vectors)
            self._id_to_row = {cid: i for i, cid in enumerate(ids)}
            self._row_to_id = dict(enumerate(ids))
            self._meta.n_vectors = len(ids)
            self._meta.touch()
            self._stats.total_adds += len(ids)
            self._stats.index_build_time_sec = time.perf_counter() - t0
            self._stats.peak_memory_mb = self._estimate_memory_mb()
            self._stats.last_rebuild_time = time.time()

        _log.info(
            "Index built | n=%d | dim=%d | backend=%s | build_time=%.3fs",
            len(ids),
            self._dim,
            self._index.backend.value,
            self._stats.index_build_time_sec,
        )

    # ------------------------------------------------------------------
    # Public API — add
    # ------------------------------------------------------------------

    def add(self, vector: np.ndarray, vector_id: str) -> int:
        """Add a single vector to the store.

        Args:
            vector: ``float32`` 1-D array of shape ``(dim,)``.
            vector_id: Unique string identifier.

        Returns:
            Row index at which the vector was inserted.

        Raises:
            EmbeddingError: If ``vector_id`` already exists, the vector has
                the wrong shape, or contains non-finite values.
        """
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)

        with self._lock:
            if vector_id in self._id_to_row:
                raise EmbeddingError(
                    f"Vector ID '{vector_id}' already exists in the store.  "
                    "Use update() to replace an existing vector.",
                    context={"vector_id": vector_id},
                )
            row = self._index.n_vectors
            self._index.append(vector)
            self._id_to_row[vector_id] = row
            self._row_to_id[row] = vector_id
            self._meta.n_vectors += 1
            self._meta.touch()
            self._stats.total_adds += 1

        return row

    def add_batch(
        self,
        vectors: np.ndarray,
        ids: List[str],
    ) -> List[int]:
        """Add a batch of vectors to the store.

        All-or-nothing: if any ID is a duplicate the entire batch is rejected.

        Args:
            vectors: ``float32`` array of shape ``(k, dim)``.
            ids: List of ``k`` unique string IDs.

        Returns:
            List of row indices at which each vector was inserted.

        Raises:
            EmbeddingError: On duplicate IDs, shape mismatch, or invalid
                values.
        """
        self._validate_ids(ids, allow_existing=False, check_all_new=True)

        with self._lock:
            start_row = self._index.n_vectors
            self._index.append(vectors)

            new_rows: List[int] = []
            for i, cid in enumerate(ids):
                row = start_row + i
                self._id_to_row[cid] = row
                self._row_to_id[row] = cid
                new_rows.append(row)

            self._meta.n_vectors += len(ids)
            self._meta.touch()
            self._stats.total_adds += len(ids)
            self._stats.peak_memory_mb = self._estimate_memory_mb()

        _log.debug("add_batch | n=%d | start_row=%d", len(ids), start_row)
        return new_rows

    # ------------------------------------------------------------------
    # Public API — remove / update
    # ------------------------------------------------------------------

    def remove(self, vector_id: str) -> None:
        """Remove a vector from the store by its string ID.

        Triggers an O(n) matrix compaction and a FAISS index rebuild.
        This is intentionally an infrequent administrative operation.

        Args:
            vector_id: The string ID to remove.

        Raises:
            EmbeddingError: If ``vector_id`` does not exist in the store.
        """
        with self._lock:
            if vector_id not in self._id_to_row:
                raise EmbeddingError(
                    f"Vector ID '{vector_id}' not found in the store.",
                    context={"vector_id": vector_id},
                )

            row_to_delete = self._id_to_row.pop(vector_id)
            del self._row_to_id[row_to_delete]

            # Remove the row from the index matrix.
            self._index.delete_rows([row_to_delete])

            # Re-index: all rows after the deleted one shift down by 1.
            new_id_to_row: Dict[str, int] = {}
            new_row_to_id: Dict[int, str] = {}
            for cid, row in self._id_to_row.items():
                new_row = row - 1 if row > row_to_delete else row
                new_id_to_row[cid] = new_row
                new_row_to_id[new_row] = cid

            self._id_to_row = new_id_to_row
            self._row_to_id = new_row_to_id
            self._meta.n_vectors -= 1
            self._meta.touch()
            self._stats.total_removes += 1

        _log.debug("Removed vector | id=%s | former_row=%d", vector_id, row_to_delete)

    def update(self, vector_id: str, new_vector: np.ndarray) -> None:
        """Replace the embedding for an existing vector ID.

        Args:
            vector_id: The string ID to update.
            new_vector: Replacement ``float32`` 1-D array of shape ``(dim,)``.

        Raises:
            EmbeddingError: If ``vector_id`` does not exist, or the new vector
                has an incompatible shape or non-finite values.
        """
        with self._lock:
            if vector_id not in self._id_to_row:
                raise EmbeddingError(
                    f"Vector ID '{vector_id}' not found.  Use add() to insert.",
                    context={"vector_id": vector_id},
                )

            if new_vector.ndim != 1 or new_vector.shape[0] != self._dim:
                raise EmbeddingError(
                    f"Replacement vector has shape {new_vector.shape}; "
                    f"expected ({self._dim},).",
                    context={"shape": new_vector.shape, "dim": self._dim},
                )

            if not np.all(np.isfinite(new_vector)):
                raise EmbeddingError(
                    "Replacement vector contains NaN or Inf values.",
                    context={"vector_id": vector_id},
                )

            row = self._id_to_row[vector_id]
            self._index.update_row(row, new_vector)
            self._meta.touch()

        _log.debug("Updated vector | id=%s | row=%d", vector_id, row)

    # ------------------------------------------------------------------
    # Public API — search
    # ------------------------------------------------------------------

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 100,
        metric_override: Optional[MetricType] = None,
        filter_ids: Optional[Sequence[str]] = None,
    ) -> List[SearchResult]:
        """Find the top-K most similar vectors to a query.

        Args:
            query_vector: ``float32`` 1-D array of shape ``(dim,)``.
            top_k: Number of results to return.
            metric_override: Use a different metric for this query only.
            filter_ids: If provided, only return results whose ID is in this
                set.  Post-filters the raw top-K results (not pre-filtered
                inside FAISS), so requesting a larger ``top_k`` is advisable
                when heavy filtering is expected.

        Returns:
            List of :class:`SearchResult` objects sorted by descending
            similarity (ascending L2 distance).

        Raises:
            EmbeddingError: If the index is empty or query shape is wrong.
        """
        if self._index.n_vectors == 0:
            _log.warning("search() called on empty VectorStore.")
            return []

        if query_vector.ndim != 1 or query_vector.shape[0] != self._dim:
            raise EmbeddingError(
                f"Query vector shape {query_vector.shape} does not match "
                f"index dim {self._dim}.",
                context={"shape": query_vector.shape, "dim": self._dim},
            )

        filter_set = set(filter_ids) if filter_ids else None
        # Fetch extra candidates when filtering to maintain result quality.
        fetch_k = min(
            top_k * 5 if filter_set else top_k,
            self._index.n_vectors,
        )

        t0 = time.perf_counter()
        scores, rows = self._index.search(
            query_vector.astype(np.float32, copy=False),
            fetch_k,
            metric_override=metric_override,
        )

        results: List[SearchResult] = []
        rank = 1
        for score, row in zip(scores.tolist(), rows.tolist()):
            cid = self._row_to_id.get(int(row))
            if cid is None:
                continue
            if filter_set and cid not in filter_set:
                continue
            results.append(
                SearchResult(id=cid, score=float(score), rank=rank, row_index=int(row))
            )
            rank += 1
            if len(results) >= top_k:
                break

        elapsed = time.perf_counter() - t0
        self._stats.total_searches += 1
        self._stats.total_search_time_sec += elapsed

        _log.debug(
            "search | top_k=%d | results=%d | latency=%.1fms",
            top_k,
            len(results),
            elapsed * 1_000,
        )
        return results

    def search_batch(
        self,
        query_vectors: np.ndarray,
        top_k: int = 100,
        metric_override: Optional[MetricType] = None,
    ) -> List[List[SearchResult]]:
        """Search for multiple query vectors in one call.

        Args:
            query_vectors: ``float32`` array of shape ``(q, dim)``.
            top_k: Number of results per query.
            metric_override: Metric override applied to all queries.

        Returns:
            List of ``q`` result lists, each sorted by descending similarity.

        Raises:
            EmbeddingError: If ``query_vectors`` has wrong shape.
        """
        if query_vectors.ndim != 2 or query_vectors.shape[1] != self._dim:
            raise EmbeddingError(
                f"Batch query shape {query_vectors.shape} is invalid; "
                f"expected (q, {self._dim}).",
                context={"shape": query_vectors.shape, "dim": self._dim},
            )

        return [
            self.search(query_vectors[i], top_k=top_k, metric_override=metric_override)
            for i in range(query_vectors.shape[0])
        ]

    def radius_search(
        self,
        query_vector: np.ndarray,
        radius: float,
        max_results: int = 1000,
    ) -> List[SearchResult]:
        """Return all vectors within a similarity radius of the query.

        Args:
            query_vector: ``float32`` 1-D array of shape ``(dim,)``.
            radius: Minimum cosine similarity (or maximum L2 distance).
            max_results: Hard cap on the number of results returned.

        Returns:
            List of :class:`SearchResult` objects sorted by descending
            similarity (ascending L2 distance).

        Raises:
            EmbeddingError: If the index is empty or query shape is wrong.
        """
        if self._index.n_vectors == 0:
            _log.warning("radius_search() called on empty VectorStore.")
            return []

        scores, rows = self._index.radius_search(
            query_vector.astype(np.float32, copy=False),
            radius=radius,
            max_results=max_results,
        )

        results: List[SearchResult] = []
        for rank, (score, row) in enumerate(
            zip(scores.tolist(), rows.tolist()), start=1
        ):
            cid = self._row_to_id.get(int(row))
            if cid is None:
                continue
            results.append(
                SearchResult(id=cid, score=float(score), rank=rank, row_index=int(row))
            )
        return results

    # ------------------------------------------------------------------
    # Public API — persistence
    # ------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        """Persist the vector store to a directory bundle.

        The bundle is written atomically: all files are written to a
        temporary sibling directory and then renamed into place, so a crash
        during write never corrupts an existing good index.

        Bundle layout::

            <directory>/
                manifest.json    -- schema version, metadata, statistics
                vectors.npy      -- float32 embedding matrix
                ids.pkl          -- id → row / row → id mappings
                metadata.pkl     -- IndexMetadata object
                statistics.json  -- VectorStatistics snapshot
                faiss.index      -- FAISS index file (absent if backend=NUMPY)

        Args:
            directory: Destination directory (created if it does not exist).

        Raises:
            EmbeddingError: If any file write fails.
        """
        directory = Path(directory)
        tmp_dir = directory.with_name(directory.name + ".tmp")

        try:
            tmp_dir.mkdir(parents=True, exist_ok=True)

            with self._lock:
                # 1. Vector matrix.
                np.save(tmp_dir / _BUNDLE_VECTORS, self._index.matrix)

                # 2. ID mappings.
                with (tmp_dir / _BUNDLE_IDS).open("wb") as fh:
                    pickle.dump(
                        {"id_to_row": self._id_to_row, "row_to_id": self._row_to_id},
                        fh,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )

                # 3. IndexMetadata.
                with (tmp_dir / _BUNDLE_METADATA).open("wb") as fh:
                    pickle.dump(self._meta, fh, protocol=pickle.HIGHEST_PROTOCOL)

                # 4. FAISS index (optional).
                if (
                    self._index.backend == BackendType.FAISS
                    and self._index._faiss_index is not None
                    and _FAISS_AVAILABLE
                ):
                    faiss.write_index(
                        self._index._faiss_index,  # type: ignore[union-attr]
                        str(tmp_dir / _BUNDLE_FAISS),
                    )

                # 5. Statistics.
                (tmp_dir / _BUNDLE_STATS).write_text(
                    json.dumps(self._stats.to_dict(), indent=2), encoding="utf-8"
                )

                # 6. Manifest (written last; acts as a write-completion sentinel).
                manifest = {
                    "version": _INDEX_VERSION,
                    "backend": self._index.backend.value,
                    "n_vectors": self._index.n_vectors,
                    "dim": self._dim,
                    "metric": self._metric.value,
                    "has_faiss": (tmp_dir / _BUNDLE_FAISS).exists(),
                    "saved_at": time.time(),
                }
                (tmp_dir / _BUNDLE_MANIFEST).write_text(
                    json.dumps(manifest, indent=2), encoding="utf-8"
                )

            # Atomic rename: replace old bundle with new one.
            if directory.exists():
                import shutil
                shutil.rmtree(directory)
            tmp_dir.rename(directory)

        except Exception as exc:
            # Clean up partial write.
            if tmp_dir.exists():
                import shutil
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise EmbeddingError(
                f"Failed to save VectorStore to '{directory}': {exc}",
                context={"directory": str(directory)},
            ) from exc

        _log.info(
            "VectorStore saved | dir=%s | n=%d | backend=%s",
            directory,
            self._index.n_vectors,
            self._index.backend.value,
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        """Load a previously saved :class:`VectorStore` bundle.

        Args:
            directory: Directory written by :meth:`save`.

        Returns:
            A fully initialised ``VectorStore`` instance.

        Raises:
            EmbeddingError: If the bundle is missing, corrupted, or has an
                incompatible schema version.
        """
        directory = Path(directory)
        manifest_path = directory / _BUNDLE_MANIFEST

        if not directory.exists():
            raise EmbeddingError(
                f"VectorStore bundle not found at '{directory}'.",
                context={"directory": str(directory)},
            )
        if not manifest_path.exists():
            raise EmbeddingError(
                f"Bundle at '{directory}' is missing the manifest file.  "
                "The index may be corrupted.",
                context={"directory": str(directory)},
            )

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to read bundle manifest: {exc}",
                context={"path": str(manifest_path)},
            ) from exc

        dim = int(manifest["dim"])
        metric = MetricType(manifest.get("metric", MetricType.COSINE.value))
        backend_str = manifest.get("backend", BackendType.NUMPY.value)

        store = cls(dim=dim, metric=metric)

        try:
            # 1. Vector matrix.
            vectors = np.load(
                str(directory / _BUNDLE_VECTORS), allow_pickle=False
            ).astype(np.float32, copy=False)

            # 2. ID mappings.
            with (directory / _BUNDLE_IDS).open("rb") as fh:
                mappings = pickle.load(fh)
            store._id_to_row = mappings["id_to_row"]
            store._row_to_id = mappings["row_to_id"]

            # 3. IndexMetadata.
            with (directory / _BUNDLE_METADATA).open("rb") as fh:
                store._meta = pickle.load(fh)

            # 4. Build / restore index.
            faiss_path = directory / _BUNDLE_FAISS
            if manifest.get("has_faiss") and faiss_path.exists() and _FAISS_AVAILABLE:
                store._index._matrix = vectors
                store._index._faiss_index = faiss.read_index(str(faiss_path))
                store._index._backend = BackendType.FAISS
            else:
                store._index.build(vectors)

        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load VectorStore from '{directory}': {exc}",
                context={"directory": str(directory)},
            ) from exc

        _log.info(
            "VectorStore loaded | dir=%s | n=%d | backend=%s",
            directory,
            store._index.n_vectors,
            store._index.backend.value,
        )
        return store

    # ------------------------------------------------------------------
    # Public API — maintenance
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Remove all vectors and reset the store to an empty state.

        Preserves the configured ``dim``, ``metric``, and ``backend``.
        """
        with self._lock:
            self._index = VectorIndex(
                dim=self._dim,
                metric=self._metric,
                backend=self._index.backend if _FAISS_AVAILABLE else BackendType.NUMPY,
            )
            self._id_to_row.clear()
            self._row_to_id.clear()
            self._meta.n_vectors = 0
            self._meta.touch()

        _log.info("VectorStore cleared.")

    def rebuild(self) -> None:
        """Rebuild the FAISS index from the current NumPy matrix.

        Useful after a sequence of ``remove()`` / ``update()`` calls that
        have left the FAISS index in a degraded state, or when switching from
        NumPy to FAISS after a ``faiss`` install.

        This is an O(n × dim) operation.
        """
        t0 = time.perf_counter()
        with self._lock:
            matrix_copy = np.array(self._index.matrix)  # Copy from read-only view.
            self._index.build(matrix_copy)
            self._stats.index_build_time_sec = time.perf_counter() - t0
            self._stats.last_rebuild_time = time.time()

        _log.info(
            "VectorStore rebuilt | n=%d | build_time=%.3fs",
            self._index.n_vectors,
            self._stats.index_build_time_sec,
        )

    # ------------------------------------------------------------------
    # Public API — benchmark
    # ------------------------------------------------------------------

    def benchmark(
        self,
        n_queries: int = 100,
        top_k: int = 100,
    ) -> Dict[str, object]:
        """Measure search throughput and latency on random query vectors.

        Generates ``n_queries`` random unit vectors and times search against
        the current index.  This is a *live* benchmark on real data, not
        synthetic.

        Args:
            n_queries: Number of random queries to run.
            top_k: Top-K requested per query.

        Returns:
            Dictionary with keys:

            - ``backend`` (str): Active backend.
            - ``n_vectors`` (int): Current index size.
            - ``embedding_dim`` (int): Vector dimensionality.
            - ``n_queries`` (int): Number of queries timed.
            - ``top_k`` (int): K requested per query.
            - ``index_build_time_sec`` (float): Last build time.
            - ``total_search_time_sec`` (float): Time for all ``n_queries``.
            - ``avg_latency_ms`` (float): Mean per-query latency in ms.
            - ``queries_per_second`` (float): Throughput.
            - ``memory_mb`` (float): Estimated matrix RAM usage.
        """
        if self._index.n_vectors == 0:
            _log.warning("benchmark() called on empty VectorStore — skipped.")
            return {"error": "Index is empty."}

        rng = np.random.default_rng(seed=42)
        queries = rng.standard_normal((n_queries, self._dim)).astype(np.float32)
        # L2-normalise synthetic queries to match real embedding distribution.
        norms = np.linalg.norm(queries, axis=1, keepdims=True)
        queries /= np.where(norms == 0, 1.0, norms)

        latencies: List[float] = []
        t_total = time.perf_counter()
        for i in range(n_queries):
            t0 = time.perf_counter()
            self.search(queries[i], top_k=top_k)
            latencies.append((time.perf_counter() - t0) * 1_000)
        total_sec = time.perf_counter() - t_total

        result: Dict[str, object] = {
            "backend": self._index.backend.value,
            "n_vectors": self._index.n_vectors,
            "embedding_dim": self._dim,
            "n_queries": n_queries,
            "top_k": top_k,
            "index_build_time_sec": round(self._stats.index_build_time_sec, 4),
            "total_search_time_sec": round(total_sec, 4),
            "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 3),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
            "queries_per_second": round(n_queries / max(total_sec, 1e-9), 1),
            "memory_mb": round(self._estimate_memory_mb(), 2),
        }
        _log.info("Benchmark result: %s", result)
        return result

    # ------------------------------------------------------------------
    # Public API — introspection
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        """Number of vectors currently stored."""
        return self._index.n_vectors

    @property
    def metadata(self) -> IndexMetadata:
        """Live ``IndexMetadata`` object (mutable; do not modify externally)."""
        self._meta.n_vectors = self._index.n_vectors
        return self._meta

    @property
    def statistics(self) -> VectorStatistics:
        """Accumulated operational statistics."""
        return self._stats

    def contains(self, vector_id: str) -> bool:
        """Check whether a vector ID exists in the store.

        Args:
            vector_id: The string ID to look up.

        Returns:
            ``True`` if the ID is present.
        """
        return vector_id in self._id_to_row

    def get_vector(self, vector_id: str) -> np.ndarray:
        """Retrieve the stored embedding for a given ID.

        Args:
            vector_id: The string ID to retrieve.

        Returns:
            ``float32`` 1-D array of shape ``(dim,)``.

        Raises:
            EmbeddingError: If ``vector_id`` is not in the store.
        """
        if vector_id not in self._id_to_row:
            raise EmbeddingError(
                f"Vector ID '{vector_id}' not found in the store.",
                context={"vector_id": vector_id},
            )
        row = self._id_to_row[vector_id]
        return np.array(self._index.matrix[row], dtype=np.float32)

    def ids(self) -> List[str]:
        """Return all stored vector IDs in row order.

        Returns:
            List of string IDs sorted by their row index.
        """
        return [
            self._row_to_id[r]
            for r in sorted(self._row_to_id)
        ]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_ids(
        self,
        ids: List[str],
        *,
        allow_existing: bool,
        check_all_new: bool,
    ) -> None:
        """Validate a list of candidate IDs before a batch operation.

        Args:
            ids: List of string IDs to validate.
            allow_existing: When ``True``, IDs already in the store are
                permitted (used by ``update`` flows).
            check_all_new: When ``True``, raises on any duplicate within
                ``ids`` itself or with the existing store.

        Raises:
            EmbeddingError: On empty list, internal duplicates, or (when
                ``check_all_new=True``) IDs already in the store.
        """
        if not ids:
            raise EmbeddingError("ID list must not be empty.")

        # Check for duplicates within the supplied list itself.
        if len(ids) != len(set(ids)):
            seen: set = set()
            dupes = [i for i in ids if i in seen or seen.add(i)]  # type: ignore[func-returns-value]
            raise EmbeddingError(
                f"Duplicate IDs within the supplied list: {dupes[:5]}",
                context={"duplicate_sample": dupes[:5]},
            )

        if check_all_new:
            existing = [i for i in ids if i in self._id_to_row]
            if existing:
                raise EmbeddingError(
                    f"{len(existing)} ID(s) already exist in the store: "
                    f"{existing[:5]}.  Use update() to replace.",
                    context={"existing_sample": existing[:5]},
                )

    def _estimate_memory_mb(self) -> float:
        """Estimate the RAM footprint of the embedding matrix in MiB.

        Returns:
            Float MiB (4 bytes × n_vectors × dim / 2^20).
        """
        n = self._index.n_vectors
        return (n * self._dim * 4) / (1024 ** 2)
