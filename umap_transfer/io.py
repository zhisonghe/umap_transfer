"""Input extraction, validation, adaptive batching, and diagnostics."""

from __future__ import annotations

import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, TypeGuard

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from ._types import (
    AnnDataLike,
    BoolArray,
    FloatArray,
    IntArray,
    MatrixLike,
    ProjectionDiagnostics,
    ProjectionMethod,
    RefInputLike,
    SeedLike,
    SourceLike,
)

_DEFAULT_MAX_BATCH_NNZ = 2_000_000
_MAX_SCALE_K_REF = 64


# ---------------------------------------------------------------------------
# Timestamped progress logging
# ---------------------------------------------------------------------------


def log_progress(
    message: str,
    *,
    verbose: bool,
    start_time: float | None = None,
) -> None:
    """Print a flushed, timestamped progress message when ``verbose=True``."""
    if not verbose:
        return
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if start_time is not None:
        elapsed = time.perf_counter() - start_time
        print(f"[{ts}] (+{elapsed:6.2f}s) [umap_transfer] {message}", flush=True)
    else:
        print(f"[{ts}] [umap_transfer] {message}", flush=True)


# ---------------------------------------------------------------------------
# Scalar parameter validation helpers
# ---------------------------------------------------------------------------


def require_positive(name: str, value: float) -> float:
    """Validate that ``value`` is a finite strictly positive number (excluding bool)."""
    if isinstance(value, bool):
        raise ValueError(f"`{name}` must be a finite positive number, got {value!r}.")
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"`{name}` must be finite and positive, got {value}.")
    return val


def require_non_negative(name: str, value: float) -> float:
    """Validate that ``value`` is a finite non-negative number (excluding bool)."""
    if isinstance(value, bool):
        raise ValueError(
            f"`{name}` must be a finite non-negative number, got {value!r}."
        )
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"`{name}` must be finite and non-negative, got {value}.")
    return val


def require_positive_int(name: str, value: int) -> int:
    """Validate that ``value`` is a strictly positive integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"`{name}` must be a positive integer, got {value!r}.")
    val = int(value)
    if val <= 0:
        raise ValueError(f"`{name}` must be positive, got {val}.")
    return val


def require_non_negative_int(name: str, value: int) -> int:
    """Validate that ``value`` is a non-negative integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"`{name}` must be a non-negative integer, got {value!r}.")
    val = int(value)
    if val < 0:
        raise ValueError(f"`{name}` must be non-negative, got {val}.")
    return val


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    """Container for projected UMAP coordinates and diagnostic metadata.

    Attributes
    ----------
    embedding : FloatArray
        Projected query coordinates of shape ``(n_query, n_dims)``.
    method : {"sgd", "irls"}
        Projection method used.
    effective_weights : scipy.sparse.csr_matrix | None
        For IRLS, the final 2D-reweighted row-stochastic bipartite matrix of
        shape ``(n_query, n_ref)``. ``None`` for SGD.
    sigma : float | None
        Spatial bandwidth scale used (for IRLS or KDE-mode initialization).
    params : dict[str, Any]
        Hyperparameters used during projection (e.g., ``a``, ``b``, ``kernel``).
    diagnostics : ProjectionDiagnostics
        Per-cell and summary diagnostics (outlier weight fraction, shift from
        linear average, neighbor spread, effective number of neighbors, sigma).
    """

    embedding: FloatArray
    method: ProjectionMethod
    effective_weights: sparse.csr_matrix | None = None
    sigma: float | None = None
    params: dict[str, Any] = field(default_factory=dict)
    diagnostics: ProjectionDiagnostics = field(
        default_factory=lambda: ProjectionDiagnostics(
            outlier_weight_fraction=np.empty(0, dtype=np.float64),
            neighbor_spread=np.empty(0, dtype=np.float64),
            shift_from_linear=np.empty(0, dtype=np.float64),
            effective_n_neighbors=np.empty(0, dtype=np.float64),
            sigma=0.0,
        )
    )


# ---------------------------------------------------------------------------
# Duck-typing & AnnData / wrapper I/O helpers
# ---------------------------------------------------------------------------


def _is_matrix_like(obj: object) -> TypeGuard[MatrixLike]:
    """Return True if ``obj`` is a SciPy sparse matrix/array or a NumPy ndarray."""
    return bool(sparse.issparse(obj)) or isinstance(obj, np.ndarray)


def _is_anndata_like(obj: object) -> TypeGuard[AnnDataLike]:
    """Return True if ``obj`` is an AnnData-like container exposing ``.obsm``."""
    return obj is not None and not _is_matrix_like(obj) and hasattr(obj, "obsm")


def _extract_matrix_from_wrapper(
    obj: object,
    matrix_attr: str | None = None,
) -> MatrixLike:
    """Extract a ``(n_query, n_ref)`` matrix from a CellMapper-like wrapper object."""
    if matrix_attr is not None:
        if not hasattr(obj, matrix_attr):
            raise AttributeError(f"Provided object has no attribute '{matrix_attr}'.")
        mat = getattr(obj, matrix_attr)
        if _is_matrix_like(mat):
            return mat
        raise ValueError(
            f"Attribute '{matrix_attr}' on `source` is not a sparse/dense matrix "
            f"(got {type(mat).__name__})."
        )

    mat = getattr(obj, "mapping_matrix", None)
    if _is_matrix_like(mat):
        return mat

    for op_attr in ("mapping_operator", "_mapping_operator"):
        op = getattr(obj, op_attr, None)
        if op is not None:
            mat = getattr(op, "matrix", None)
            if _is_matrix_like(mat):
                return mat

    knn = getattr(obj, "knn", None)
    if knn is not None:
        for attr in ("connectivities", "weights", "matrix"):
            mat = getattr(knn, attr, None)
            if _is_matrix_like(mat):
                return mat

    obsp = getattr(obj, "obsp", None)
    if obsp is not None and "mapping_matrix" in obsp:
        mat = obsp["mapping_matrix"]
        if _is_matrix_like(mat):
            return mat

    raise ValueError(
        "Could not extract a bipartite weighted adjacency matrix from `source`. "
        "Pass a `(n_query, n_ref)` sparse/dense matrix directly, or ensure the "
        "mapping object has computed its mapping matrix."
    )


def _extract_embedding_from_adata(
    adata: object,
    obsm_key: str,
    *,
    role: str = "reference",
) -> FloatArray:
    """Read an embedding array from ``adata.obsm[obsm_key]``."""
    if not _is_anndata_like(adata):
        raise ValueError(f"Expected a {role} AnnData-like object with `.obsm`.")
    if obsm_key not in adata.obsm:
        available = list(adata.obsm.keys())
        raise KeyError(
            f"{role.capitalize()} AnnData `.obsm` does not contain '{obsm_key}'. "
            f"Available keys: {available}"
        )
    return np.asarray(adata.obsm[obsm_key], dtype=np.float64)


def _resolve_ref_coords(
    ref_umap: RefInputLike | None,
    ref_adata: AnnDataLike | None,
    fallback_ref_adata: object | None,
    obsm_key: str,
) -> FloatArray:
    """Resolve reference coordinates from ``ref_adata``, ``ref_umap``, or fallback."""
    if ref_adata is not None:
        return _extract_embedding_from_adata(ref_adata, obsm_key, role="reference")
    if ref_umap is not None:
        if _is_anndata_like(ref_umap):
            return _extract_embedding_from_adata(ref_umap, obsm_key, role="reference")
        return np.asarray(ref_umap, dtype=np.float64)
    if fallback_ref_adata is not None:
        return _extract_embedding_from_adata(
            fallback_ref_adata, obsm_key, role="reference"
        )
    raise ValueError(
        "Either `ref_umap` or `ref_adata` must be provided when `source` is a matrix."
    )


def validate_query_adata_for_write(
    query_adata: AnnDataLike | None,
    key_added: str | None,
) -> None:
    """Fail fast before optimization if ``key_added`` lacks a target ``.obsm``."""
    if key_added is not None and not _is_anndata_like(query_adata):
        raise ValueError(
            f"`key_added='{key_added}'` requires `query_adata` (an AnnData-like "
            "object with `.obsm`)."
        )


def extract_query_embedding_from_adata(
    query_adata: AnnDataLike | None,
    obsm_key: str = "X_umap",
) -> FloatArray:
    """Extract initial query coordinates from ``query_adata.obsm[obsm_key]``."""
    if not _is_anndata_like(query_adata):
        raise ValueError(
            "`init='query_obsm'` / `init_obsm_key` requires `query_adata` "
            "(an AnnData-like object with `.obsm`). Otherwise pass the array "
            "directly via `init=query_umap`."
        )
    return _extract_embedding_from_adata(query_adata, obsm_key, role="query")


def resolve_query_obsm_init(
    init: Any,
    *,
    default_init: str,
    init_obsm_key: str | None,
    query_adata: AnnDataLike | None,
    obsm_key: str,
) -> tuple[Any, str]:
    """Resolve ``init="query_obsm"`` / ``init_obsm_key`` -> ``(resolved, label)``."""
    if init_obsm_key is not None:
        if not isinstance(init, str):
            raise ValueError(
                "Cannot pass both a custom `init` array and `init_obsm_key`."
            )
        if init not in (default_init, "query_obsm"):
            raise ValueError(
                f"Conflicting initialization arguments: `init='{init}'` and "
                f"`init_obsm_key='{init_obsm_key}'`. Pass either `init` or "
                "`init_obsm_key` (or `init='query_obsm'`)."
            )
        emb = extract_query_embedding_from_adata(query_adata, obsm_key=init_obsm_key)
        return emb, f"query_obsm:{init_obsm_key}"

    if isinstance(init, str) and init == "query_obsm":
        emb = extract_query_embedding_from_adata(query_adata, obsm_key=obsm_key)
        return emb, f"query_obsm:{obsm_key}"

    label = init if isinstance(init, str) else "custom"
    return init, label


def store_in_query_adata(
    query_adata: AnnDataLike | None,
    embedding: FloatArray,
    key_added: str,
) -> None:
    """Write a copy of projected coordinates into ``query_adata.obsm[key_added]``."""
    validate_query_adata_for_write(query_adata, key_added)
    assert query_adata is not None
    query_adata.obsm[key_added] = embedding.copy()


# ---------------------------------------------------------------------------
# Matrix & coordinate validation
# ---------------------------------------------------------------------------


def _validate_ref_coords(ref_coords: FloatArray) -> FloatArray:
    """Validate reference coordinates as a finite 2D array with ``n_dims >= 1``."""
    coords = np.asarray(ref_coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 1:
        raise ValueError(
            "Reference UMAP must be a 2D array of shape (n_ref, n_dims) with "
            f"n_dims >= 1, got shape {coords.shape}."
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError("Reference UMAP contains NaN or infinite values.")
    return coords


def _coerce_and_validate_matrix(
    raw_mat: MatrixLike,
    *,
    n_ref: int,
    weight_power: float = 1.0,
) -> sparse.csr_matrix:
    """Coerce ``raw_mat`` into a canonical float64 CSR matrix with validated weights."""
    if sparse.issparse(raw_mat):
        # Normalize to csr_matrix so csr_array/csc_array/coo_array behave uniformly
        W = sparse.csr_matrix(raw_mat, dtype=np.float64, copy=True)
    else:
        arr = np.asarray(raw_mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"Bipartite adjacency matrix must be 2D, got shape {arr.shape}."
            )
        W = sparse.csr_matrix(arr, dtype=np.float64)

    if W.shape[1] != n_ref:
        hint = ""
        if W.shape[0] == n_ref:
            hint = " Did you pass a transposed (n_ref, n_query) matrix?"
        raise ValueError(
            f"Incompatible shapes: adjacency matrix has shape {W.shape} "
            f"(expected n_ref={n_ref} columns to match reference embedding).{hint}"
        )

    if W.nnz > 0:
        # Validate BEFORE sum_duplicates so negative + positive duplicates can't cancel
        if not np.all(np.isfinite(W.data)):
            raise ValueError(
                "Bipartite adjacency matrix contains NaN or infinite weights."
            )
        if np.any(W.data < 0.0):
            raise ValueError(
                "Bipartite adjacency matrix must have non-negative weights."
            )
        W.sum_duplicates()
        if not np.all(np.isfinite(W.data)):
            raise ValueError(
                "Summing duplicate weights overflowed to infinity; rescale W first."
            )
        if weight_power != 1.0:
            with np.errstate(over="ignore", under="ignore"):
                W.data = np.power(W.data, weight_power)
            if not np.all(np.isfinite(W.data)):
                raise ValueError(
                    f"`weight_power={weight_power}` produced non-finite weights; "
                    "rescale W first."
                )
        # Eliminate zeros AFTER weight_power so underflowed 0.0 weights are removed
        W.eliminate_zeros()

    return W


def _as_canonical_csr(W: MatrixLike, n_ref: int) -> sparse.csr_matrix:
    """Light canonicalizer for standalone exported helper functions."""
    return _coerce_and_validate_matrix(W, n_ref=n_ref, weight_power=1.0)


def extract_bipartite_inputs(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    obsm_key: str = "X_umap",
    matrix_attr: str | None = None,
    weight_power: float = 1.0,
) -> tuple[sparse.csr_matrix, FloatArray, AnnDataLike | None]:
    """Normalize inputs into ``(W, ref_coords, query_adata)``.

    Supports three input modes (all duck-typed, with no hard dependency on
    ``anndata`` or ``cellmapper``):

    1. **Matrix + array:** ``source=W`` (sparse/dense ``(n_query, n_ref)``) and
       ``ref_umap=coords`` (``(n_ref, n_dims)``).
    2. **Matrix + AnnData:** ``source=W`` with ``ref_adata=adata_ref`` (or
       ``ref_umap=adata_ref``) and optional ``query_adata=adata_query``.
    3. **CellMapper object (optional):** ``source=cmap`` (duck-typed).

    Parameters
    ----------
    source : MatrixLike | CellMapperLike
        Bipartite weighted adjacency matrix of shape ``(n_query, n_ref)`` with
        non-negative weights, or a fitted ``CellMapper``-like object.
    ref_umap : CoordsLike | AnnDataLike | None, default=None
        Reference embedding of shape ``(n_ref, n_dims)`` or a reference
        ``AnnData`` object (reads ``.obsm[obsm_key]``).
    ref_adata : AnnDataLike | None, default=None
        Reference ``AnnData`` object containing ``.obsm[obsm_key]``.
    query_adata : AnnDataLike | None, default=None
        Query ``AnnData`` object used for shape checks, ``init_obsm_key`` /
        ``init="query_obsm"``, and writing results via ``key_added``.
    obsm_key : str, default="X_umap"
        Key in ``ref_adata.obsm`` containing the reference UMAP coordinates.
    matrix_attr : str | None, default=None
        Optional attribute name if extracting the matrix from a wrapper object.
    weight_power : float, default=1.0
        Optional exponent applied to non-zero weights (``w ** weight_power``).

    Returns
    -------
    W : scipy.sparse.csr_matrix
        Canonical float64 CSR matrix of shape ``(n_query, n_ref)`` with summed
        duplicates and strictly positive stored entries.
    ref_coords : FloatArray
        Float64 array of shape ``(n_ref, n_dims)``.
    resolved_query_adata : AnnDataLike | None
        Query ``AnnData`` object (from ``query_adata`` or ``source.query``), or None.
    """
    wp = require_positive("weight_power", weight_power)

    if ref_umap is not None and ref_adata is not None:
        raise ValueError("Pass either `ref_umap` or `ref_adata`, not both.")

    resolved_query: AnnDataLike | None = query_adata

    if _is_matrix_like(source):
        raw_mat: MatrixLike = source
        fallback_ref: object | None = None
    else:
        raw_mat = _extract_matrix_from_wrapper(source, matrix_attr=matrix_attr)
        if resolved_query is None:
            cm_query = getattr(source, "query", None)
            if _is_anndata_like(cm_query):
                resolved_query = cm_query
        cm_ref = getattr(source, "reference", None)
        fallback_ref = cm_ref if cm_ref is not None else getattr(source, "query", None)

    ref_coords = _validate_ref_coords(
        _resolve_ref_coords(ref_umap, ref_adata, fallback_ref, obsm_key)
    )
    W = _coerce_and_validate_matrix(raw_mat, n_ref=ref_coords.shape[0], weight_power=wp)

    if resolved_query is not None:
        q_n_obs = getattr(resolved_query, "n_obs", None)
        if q_n_obs is not None and int(q_n_obs) != W.shape[0]:
            raise ValueError(
                f"Incompatible query size: `query_adata` has n_obs={q_n_obs}, "
                f"but bipartite matrix has n_query={W.shape[0]} rows."
            )

    row_nnz = np.diff(W.indptr)
    n_empty = int(np.sum(row_nnz == 0))
    if n_empty > 0:
        warnings.warn(
            f"{n_empty} query cell(s) have no positive-weight reference neighbors; "
            "their projected coordinates will be set to NaN.",
            UserWarning,
            stacklevel=3,
        )

    return W, ref_coords, resolved_query


# ---------------------------------------------------------------------------
# Adaptive CSR batching & packing
# ---------------------------------------------------------------------------


def iter_adaptive_csr_batches(
    W: sparse.csr_matrix,
    max_batch_rows: int,
    max_batch_nnz: int = _DEFAULT_MAX_BATCH_NNZ,
) -> Iterator[tuple[int, int]]:
    """Yield ``(start, end)`` row slices bounded by both row count and padded density.

    Uses an O(1) fast path when the global max degree fits inside ``max_batch_nnz``
    (true for standard fixed-k kNN graphs), and falls back to adaptive sizing on
    ragged graphs with high-degree spikes.
    """
    require_positive_int("max_batch_rows", max_batch_rows)
    n_rows = W.shape[0]
    if n_rows == 0:
        return

    lengths = np.diff(W.indptr)
    global_max_k = int(lengths.max())
    if global_max_k == 0 or max_batch_rows * global_max_k <= max_batch_nnz:
        for start in range(0, n_rows, max_batch_rows):
            yield start, min(start + max_batch_rows, n_rows)
        return

    start = 0
    while start < n_rows:
        end = start + 1
        max_k = int(lengths[start])
        limit = min(start + max_batch_rows, n_rows)
        while end < limit:
            cand_k = max(max_k, int(lengths[end]))
            if cand_k > 0 and (end - start + 1) * cand_k > max_batch_nnz:
                break
            max_k = cand_k
            end += 1
        yield start, end
        start = end


def pack_csr_batch(
    W: sparse.csr_matrix,
    start: int,
    end: int,
) -> tuple[IntArray, FloatArray, BoolArray]:
    """Pack CSR rows ``[start, end)`` into padded ``(indices, weights, valid_mask)``.

    Padded entries receive index ``0`` and weight ``0.0`` so downstream weighted
    reductions ignore them without branching.
    """
    indptr = W.indptr[start : end + 1]
    lengths = np.diff(indptr)
    batch_size = end - start
    max_k = int(lengths.max()) if batch_size > 0 else 0

    if max_k == 0:
        return (
            np.zeros((batch_size, 0), dtype=np.int64),
            np.zeros((batch_size, 0), dtype=np.float64),
            np.zeros(batch_size, dtype=bool),
        )

    valid_mask: BoolArray = lengths > 0
    nnz_start, nnz_end = int(indptr[0]), int(indptr[-1])
    if bool(np.all(lengths == max_k)):
        inds = (
            W.indices[nnz_start:nnz_end]
            .reshape(batch_size, max_k)
            .astype(np.int64, copy=False)
        )
        wts = (
            W.data[nnz_start:nnz_end]
            .reshape(batch_size, max_k)
            .astype(np.float64, copy=False)
        )
        return inds, wts, valid_mask

    inds = np.zeros((batch_size, max_k), dtype=np.int64)
    wts = np.zeros((batch_size, max_k), dtype=np.float64)
    total_nnz = nnz_end - nnz_start
    if total_nnz > 0:
        row_ids = np.repeat(np.arange(batch_size, dtype=np.int64), lengths)
        col_offsets = np.arange(total_nnz, dtype=np.int64) - np.repeat(
            indptr[:-1] - nnz_start, lengths
        )
        inds[row_ids, col_offsets] = W.indices[nnz_start:nnz_end]
        wts[row_ids, col_offsets] = W.data[nnz_start:nnz_end]
    return inds, wts, valid_mask


def mask_empty_rows_nan(W: sparse.csr_matrix, projected: FloatArray) -> None:
    """In-place set zero-degree rows of ``projected`` to ``NaN``."""
    empty_rows = np.diff(W.indptr) == 0
    if np.any(empty_rows):
        projected[empty_rows] = np.nan


def _row_normalize_csr(mat: sparse.csr_matrix) -> tuple[sparse.csr_matrix, BoolArray]:
    """Row-normalize a non-negative CSR matrix, returning ``(normalized, valid)``."""
    row_sums = np.asarray(mat.sum(axis=1), dtype=np.float64).ravel()
    valid: BoolArray = row_sums > 0.0
    if not np.any(valid):
        return mat.copy(), valid
    inv = np.zeros_like(row_sums)
    inv[valid] = 1.0 / row_sums[valid]
    normalized = (sparse.diags(inv) @ mat).tocsr()
    return normalized, valid


# ---------------------------------------------------------------------------
# Baseline linear average, scale estimation, and diagnostics
# ---------------------------------------------------------------------------


def linear_weighted_average(
    W: MatrixLike,
    ref_umap: FloatArray,
) -> FloatArray:
    """Compute standard row-normalized linear weighted average (barycentric projection).

    Parameters
    ----------
    W : MatrixLike
        Bipartite weighted adjacency matrix of shape ``(n_query, n_ref)``.
    ref_umap : FloatArray
        Reference coordinates of shape ``(n_ref, n_dims)``.

    Returns
    -------
    FloatArray
        Projected coordinates of shape ``(n_query, n_dims)`` with ``NaN`` on
        zero-degree rows.
    """
    ref_coords = _validate_ref_coords(ref_umap)
    W_csr = _as_canonical_csr(W, n_ref=ref_coords.shape[0])
    n_query = W_csr.shape[0]
    n_dims = ref_coords.shape[1]
    out: FloatArray = np.full((n_query, n_dims), np.nan, dtype=np.float64)
    if n_query == 0:
        return out
    M, valid = _row_normalize_csr(W_csr)
    if np.any(valid):
        out[valid] = np.asarray(M @ ref_coords, dtype=np.float64)[valid]
    return out


def _normalize_coords_for_scale(
    ref_coords: FloatArray,
) -> tuple[FloatArray, float]:
    """Scale and translate ``ref_coords`` to O(1) magnitude without overflow."""
    # Pre-scale by max(|ref_coords|) so subtracting median cannot overflow near 1e308
    raw_max = float(np.max(np.abs(ref_coords)))
    if not np.isfinite(raw_max) or raw_max == 0.0:
        return np.zeros_like(ref_coords), 1.0
    prescaled = ref_coords / raw_max
    center = np.median(prescaled, axis=0)
    shifted = prescaled - center
    max_abs = float(np.max(np.abs(shifted)))
    if not np.isfinite(max_abs) or max_abs == 0.0:
        return shifted, raw_max
    return shifted / max_abs, raw_max * max_abs


def _estimate_ref_spacing(
    unit_coords: FloatArray,
    *,
    k_neighbors: int,
    n_sample: int,
    rng: np.random.Generator,
) -> float:
    """Estimate median distance to the ``k_neighbors``-th non-self neighbor."""
    n_ref = unit_coords.shape[0]
    # Cap k_ref to avoid multi-GB KD-tree allocations when W is dense
    k_ref = int(np.clip(k_neighbors, 1, min(n_ref - 1, _MAX_SCALE_K_REF)))
    # Query k_ref + 1 because index 0 is the point itself at distance 0
    k_query = min(k_ref + 1, n_ref)
    sample_n = min(n_ref, n_sample)
    if sample_n < n_ref:
        sample_idx = rng.choice(n_ref, size=sample_n, replace=False)
    else:
        sample_idx = np.arange(n_ref)

    tree = cKDTree(unit_coords)
    dists, _ = tree.query(unit_coords[sample_idx], k=k_query)
    kth_dists = np.asarray(dists, dtype=np.float64)
    if kth_dists.ndim > 1:
        kth_dists = kth_dists[:, -1]
    pos_dists = kth_dists[kth_dists > 0.0]
    return float(np.median(pos_dists)) if pos_dists.size > 0 else 0.0


def _estimate_query_radius(
    unit_coords: FloatArray,
    W: sparse.csr_matrix,
    row_nnz: IntArray,
    *,
    n_sample: int,
    rng: np.random.Generator,
) -> float:
    """Estimate vectorized median-of-medians intra-neighborhood radius from ``W``."""
    valid_rows = np.flatnonzero(row_nnz >= 2)
    if valid_rows.size == 0:
        return 0.0

    q_sample_n = min(valid_rows.size, n_sample)
    if q_sample_n < valid_rows.size:
        q_idx = np.sort(rng.choice(valid_rows, size=q_sample_n, replace=False))
    else:
        q_idx = valid_rows

    W_sub = W[q_idx].tocsr()
    local_medians: list[FloatArray] = []
    for start, end in iter_adaptive_csr_batches(W_sub, max_batch_rows=1024):
        inds, wts, _ = pack_csr_batch(W_sub, start, end)
        if inds.shape[1] < 2:
            continue
        anchors = np.argmax(wts, axis=1)
        row_arange = np.arange(inds.shape[0])
        anchor_coords = unit_coords[inds[row_arange, anchors]]  # (m, D)
        nbr_coords = unit_coords[inds]  # (m, k, D)
        d = np.linalg.norm(nbr_coords - anchor_coords[:, None, :], axis=2)
        # Exclude padded entries and the anchor's own 0.0 distance
        keep = wts > 0.0
        keep[row_arange, anchors] = False
        d_masked = np.where(keep, d, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(d_masked, axis=1)
        local_medians.append(med[np.isfinite(med) & (med > 0.0)])

    if not local_medians:
        return 0.0
    all_med = np.concatenate(local_medians)
    return float(np.median(all_med)) if all_med.size > 0 else 0.0


def estimate_umap_scale(
    ref_umap: FloatArray,
    W: MatrixLike | None = None,
    *,
    n_sample: int = 5000,
    sigma_mult: float = 2.0,
    random_state: SeedLike = 0,
) -> float:
    """Automatically estimate a scale-invariant 2D neighborhood bandwidth ``sigma``.

    Combines the local spacing of ``ref_umap`` (via a KD-tree on translated/scaled
    coordinates for overflow safety) with the typical intra-neighborhood 2D radius
    of query cells (median distance from each query cell's highest-weight neighbor
    to its other neighbors, excluding the anchor itself).

    Parameters
    ----------
    ref_umap : FloatArray
        Reference coordinates of shape ``(n_ref, n_dims)``.
    W : MatrixLike | None, default=None
        Optional bipartite weighted adjacency matrix of shape ``(n_query, n_ref)``.
    n_sample : int, default=5000
        Maximum reference/query points sampled for scale estimation.
    sigma_mult : float, default=2.0
        Multiplier applied to the base local scale.
    random_state : int | np.random.Generator | None, default=0
        Random seed or Generator used for subsampling when ``n_ref`` or
        ``n_query > n_sample``.

    Returns
    -------
    float
        Estimated positive finite spatial bandwidth ``sigma``.
    """
    mult = require_positive("sigma_mult", sigma_mult)
    sample_cap = require_positive_int("n_sample", n_sample)
    ref_coords = _validate_ref_coords(ref_umap)

    rng = np.random.default_rng(random_state)
    n_ref = ref_coords.shape[0]
    if n_ref < 2:
        return mult

    W_csr = _as_canonical_csr(W, n_ref=n_ref) if W is not None else None
    row_nnz: IntArray | None = None
    if W_csr is not None and W_csr.shape[0] > 0:
        row_nnz = np.diff(W_csr.indptr).astype(np.int64, copy=False)
        nonzero_nnz = row_nnz[row_nnz > 0]
        median_k = int(np.median(nonzero_nnz)) if nonzero_nnz.size > 0 else 15
    else:
        median_k = 15

    # Compute distances in O(1) normalized coords so huge offsets/scales don't overflow
    unit_coords, coord_norm = _normalize_coords_for_scale(ref_coords)
    ref_scale = _estimate_ref_spacing(
        unit_coords, k_neighbors=median_k, n_sample=sample_cap, rng=rng
    )
    query_scale = (
        _estimate_query_radius(
            unit_coords, W_csr, row_nnz, n_sample=sample_cap, rng=rng
        )
        if W_csr is not None and row_nnz is not None
        else 0.0
    )

    base_unit_scale = max(ref_scale, query_scale)
    if base_unit_scale <= 0.0:
        span = float(np.linalg.norm(unit_coords.max(axis=0) - unit_coords.min(axis=0)))
        base_unit_scale = 0.02 * span if span > 0.0 else 1.0

    result = mult * base_unit_scale * coord_norm
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(
            f"Estimated bandwidth `sigma` is non-finite ({result}); "
            "rescale `ref_umap` or pass `sigma` explicitly."
        )
    return float(result)


def compute_projection_diagnostics(
    W: MatrixLike,
    ref_umap: FloatArray,
    projected: FloatArray,
    *,
    sigma: float | None = None,
    effective_weights: MatrixLike | None = None,
    outlier_radius_mult: float = 2.0,
    batch_size: int = 4096,
) -> ProjectionDiagnostics:
    """Compute per-cell diagnostics comparing projected coordinates to graph neighbors.

    Parameters
    ----------
    W : MatrixLike
        Bipartite weighted adjacency matrix of shape ``(n_query, n_ref)``.
    ref_umap : FloatArray
        Reference coordinates of shape ``(n_ref, n_dims)``.
    projected : FloatArray
        Projected query coordinates of shape ``(n_query, n_dims)``.
    sigma : float | None, default=None
        Spatial scale defining the outlier radius ``outlier_radius_mult * sigma``.
    effective_weights : MatrixLike | None, default=None
        Optional reweighted matrix used to compute ``effective_n_neighbors``.
    outlier_radius_mult : float, default=2.0
        Radius multiplier applied to ``sigma`` when flagging outlier neighbor weight.
    batch_size : int, default=4096
        Maximum rows per batch.

    Returns
    -------
    ProjectionDiagnostics
        Typed dictionary with keys ``outlier_weight_fraction``, ``neighbor_spread``,
        ``shift_from_linear``, ``effective_n_neighbors``, and ``sigma``.
    """
    radius_mult = require_positive("outlier_radius_mult", outlier_radius_mult)
    batch_cap = require_positive_int("batch_size", batch_size)
    ref_coords = _validate_ref_coords(ref_umap)
    W_csr = _as_canonical_csr(W, n_ref=ref_coords.shape[0])

    proj_arr = np.asarray(projected, dtype=np.float64)
    expected_shape = (W_csr.shape[0], ref_coords.shape[1])
    if proj_arr.shape != expected_shape:
        raise ValueError(
            f"`projected` must have shape {expected_shape}, got {proj_arr.shape}."
        )

    eff_csr: sparse.csr_matrix | None = None
    if effective_weights is not None:
        eff_csr = _as_canonical_csr(effective_weights, n_ref=ref_coords.shape[0])
        if eff_csr.shape != W_csr.shape:
            raise ValueError(
                f"`effective_weights` shape {eff_csr.shape} does not match "
                f"`W` shape {W_csr.shape}."
            )

    n_query = W_csr.shape[0]
    sigma_val = (
        require_positive("sigma", sigma)
        if sigma is not None
        else estimate_umap_scale(ref_coords, W_csr)
    )
    radius_sq = (radius_mult * sigma_val) ** 2

    outlier_frac: FloatArray = np.full(n_query, np.nan, dtype=np.float64)
    spread: FloatArray = np.full(n_query, np.nan, dtype=np.float64)

    for start, end in iter_adaptive_csr_batches(W_csr, max_batch_rows=batch_cap):
        inds, wts, valid = pack_csr_batch(W_csr, start, end)
        if inds.shape[1] == 0:
            continue
        w_sum = wts.sum(axis=1)
        proj_slice = proj_arr[start:end]
        ok = valid & (w_sum > 0.0) & np.all(np.isfinite(proj_slice), axis=1)
        if not np.any(ok):
            continue
        nbr_coords = ref_coords[inds[ok]]  # (m, k, D)
        proj_b = proj_slice[ok][:, None, :]  # (m, 1, D)
        dist_sq = np.sum((nbr_coords - proj_b) ** 2, axis=2)  # (m, k)
        w_norm = wts[ok] / w_sum[ok, None]
        out_slice = outlier_frac[start:end]
        spread_slice = spread[start:end]
        out_slice[ok] = np.sum(w_norm * (dist_sq > radius_sq), axis=1)
        spread_slice[ok] = np.sqrt(np.sum(w_norm * dist_sq, axis=1))

    linear_emb = linear_weighted_average(W_csr, ref_coords)
    shift: FloatArray = np.linalg.norm(proj_arr - linear_emb, axis=1)

    # Inverse Simpson / Kish effective number of neighbors: 1 / sum_j m_ij^2
    weight_mat = eff_csr if eff_csr is not None else W_csr
    eff_k: FloatArray = np.full(n_query, np.nan, dtype=np.float64)
    if n_query > 0:
        M, valid_w = _row_normalize_csr(weight_mat)
        if np.any(valid_w):
            m_sq_sum = np.asarray(M.multiply(M).sum(axis=1), dtype=np.float64).ravel()
            pos_sq = valid_w & (m_sq_sum > 0.0)
            eff_k[pos_sq] = 1.0 / m_sq_sum[pos_sq]

    return ProjectionDiagnostics(
        outlier_weight_fraction=outlier_frac,
        neighbor_spread=spread,
        shift_from_linear=shift,
        effective_n_neighbors=eff_k,
        sigma=sigma_val,
    )
