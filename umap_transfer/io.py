"""Input extraction, validation, adaptive batching, and diagnostics."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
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
    SourceLike,
)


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

    # 1. Public mapping_matrix property/attribute
    mat = getattr(obj, "mapping_matrix", None)
    if _is_matrix_like(mat):
        return mat

    # 2. MappingOperator container (public or private)
    for op_attr in ("mapping_operator", "_mapping_operator"):
        op = getattr(obj, op_attr, None)
        if op is not None:
            mat = getattr(op, "matrix", None)
            if _is_matrix_like(mat):
                return mat

    # 3. Fallback: neighbor graph connectivities
    knn = getattr(obj, "knn", None)
    if knn is not None:
        for attr in ("connectivities", "weights", "matrix"):
            mat = getattr(knn, attr, None)
            if _is_matrix_like(mat):
                return mat

    # 4. Fallback: AnnData-like obsp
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
    ref_umap : ArrayLike | AnnDataLike | None, default=None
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
    if weight_power <= 0.0:
        raise ValueError(f"`weight_power` must be positive, got {weight_power}.")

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

    ref_coords = _resolve_ref_coords(ref_umap, ref_adata, fallback_ref, obsm_key)

    if ref_coords.ndim != 2 or ref_coords.shape[1] < 1:
        raise ValueError(
            "Reference UMAP must be a 2D array of shape (n_ref, n_dims) with "
            f"n_dims >= 1, got shape {ref_coords.shape}."
        )
    if not np.all(np.isfinite(ref_coords)):
        raise ValueError("Reference UMAP contains NaN or infinite values.")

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

    if W.shape[1] != ref_coords.shape[0]:
        hint = ""
        if W.shape[0] == ref_coords.shape[0]:
            hint = " Did you pass a transposed (n_ref, n_query) matrix?"
        raise ValueError(
            f"Incompatible shapes: adjacency matrix has shape {W.shape} "
            f"(expected n_ref={ref_coords.shape[0]} columns to match reference "
            f"embedding shape {ref_coords.shape}).{hint}"
        )

    if resolved_query is not None:
        q_n_obs = getattr(resolved_query, "n_obs", None)
        if q_n_obs is not None and int(q_n_obs) != W.shape[0]:
            raise ValueError(
                f"Incompatible query size: `query_adata` has n_obs={q_n_obs}, "
                f"but bipartite matrix has n_query={W.shape[0]} rows."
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
        W.eliminate_zeros()
        if weight_power != 1.0 and W.nnz > 0:
            W.data = np.power(W.data, weight_power)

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


def validate_query_adata_for_write(
    query_adata: AnnDataLike | None,
    key_added: str | None,
) -> None:
    """Fail fast before optimization if ``key_added`` cannot be written."""
    if key_added is not None and not _is_anndata_like(query_adata):
        raise ValueError(
            f"`key_added='{key_added}'` requires `query_adata` (an AnnData-like "
            "object with `.obsm`)."
        )


def resolve_query_obsm_init(
    init: Any,
    *,
    default_init: str,
    init_obsm_key: str | None,
    query_adata: AnnDataLike | None,
    obsm_key: str,
) -> Any:
    """Resolve ``init="query_obsm"`` or ``init_obsm_key`` across entry points."""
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
        return extract_query_embedding_from_adata(query_adata, obsm_key=init_obsm_key)

    if isinstance(init, str) and init == "query_obsm":
        return extract_query_embedding_from_adata(query_adata, obsm_key=obsm_key)

    return init


def iter_adaptive_csr_batches(
    W: sparse.csr_matrix,
    max_batch_rows: int,
    max_batch_nnz: int = 2_000_000,
) -> Iterator[tuple[int, int]]:
    """Yield ``(start, end)`` row slices bounded by both row count and padded density.

    Prevents memory blow-up on ragged graphs where a single high-degree row would
    otherwise force an entire ``max_batch_rows`` block to be padded to huge width.
    """
    if max_batch_rows <= 0:
        raise ValueError(f"`batch_size` must be positive, got {max_batch_rows}.")
    n_rows = W.shape[0]
    if n_rows == 0:
        return

    lengths = np.diff(W.indptr)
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
    s, e = int(indptr[0]), int(indptr[-1])
    if bool(np.all(lengths == max_k)):
        # Fast path: uniform k across the batch (common for kNN graphs)
        inds = W.indices[s:e].reshape(batch_size, max_k).astype(np.int64, copy=False)
        wts = W.data[s:e].reshape(batch_size, max_k).astype(np.float64, copy=False)
        return inds, wts, valid_mask

    # General ragged CSR path (vectorized placement)
    inds = np.zeros((batch_size, max_k), dtype=np.int64)
    wts = np.zeros((batch_size, max_k), dtype=np.float64)
    total_nnz = e - s
    if total_nnz > 0:
        row_ids = np.repeat(np.arange(batch_size, dtype=np.int64), lengths)
        col_offsets = np.arange(total_nnz, dtype=np.int64) - np.repeat(
            indptr[:-1] - s, lengths
        )
        inds[row_ids, col_offsets] = W.indices[s:e]
        wts[row_ids, col_offsets] = W.data[s:e]
    return inds, wts, valid_mask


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


def linear_weighted_average(
    W: sparse.csr_matrix,
    ref_umap: FloatArray,
) -> FloatArray:
    """Compute standard row-normalized linear weighted average (barycentric projection).

    Parameters
    ----------
    W : scipy.sparse.csr_matrix
        Bipartite weighted adjacency matrix of shape ``(n_query, n_ref)``.
    ref_umap : FloatArray
        Reference coordinates of shape ``(n_ref, n_dims)``.

    Returns
    -------
    FloatArray
        Projected coordinates of shape ``(n_query, n_dims)`` with ``NaN`` on
        zero-degree rows.
    """
    n_query = W.shape[0]
    n_dims = ref_umap.shape[1]
    out: FloatArray = np.full((n_query, n_dims), np.nan, dtype=np.float64)
    if n_query == 0:
        return out
    M, valid = _row_normalize_csr(W)
    if np.any(valid):
        out[valid] = np.asarray(M @ ref_umap, dtype=np.float64)[valid]
    return out


def estimate_umap_scale(
    ref_umap: FloatArray,
    W: sparse.csr_matrix | None = None,
    *,
    n_sample: int = 5000,
    sigma_mult: float = 2.0,
    random_state: int | None = 0,
) -> float:
    """Automatically estimate a scale-invariant 2D neighborhood bandwidth ``sigma``.

    Combines the local spacing of ``ref_umap`` (via a KD-tree) with the typical
    intra-neighborhood 2D radius of query cells (median distance from each query
    cell's highest-weight neighbor to its other neighbors, excluding the anchor
    itself). Using a median-of-medians makes the estimate robust to outlier edges
    while adapting automatically to arbitrary UMAP coordinate scales.

    Parameters
    ----------
    ref_umap : FloatArray
        Reference coordinates of shape ``(n_ref, n_dims)``.
    W : scipy.sparse.csr_matrix | None, default=None
        Optional bipartite weighted adjacency matrix of shape ``(n_query, n_ref)``.
    n_sample : int, default=5000
        Maximum reference/query points sampled for scale estimation.
    sigma_mult : float, default=2.0
        Multiplier applied to the base local scale.
    random_state : int | None, default=0
        Random seed used for subsampling when ``n_ref`` or ``n_query > n_sample``.

    Returns
    -------
    float
        Estimated positive spatial bandwidth ``sigma``.
    """
    if sigma_mult <= 0.0:
        raise ValueError(f"`sigma_mult` must be positive, got {sigma_mult}.")
    if n_sample <= 0:
        raise ValueError(f"`n_sample` must be positive, got {n_sample}.")

    rng = np.random.default_rng(random_state)
    n_ref = ref_umap.shape[0]
    if n_ref < 2:
        return float(sigma_mult)

    # Typical neighborhood size k from W if available
    if W is not None and W.shape[0] > 0:
        row_nnz = np.diff(W.indptr)
        nonzero_nnz = row_nnz[row_nnz > 0]
        median_k = int(np.median(nonzero_nnz)) if nonzero_nnz.size > 0 else 15
    else:
        median_k = 15

    # 1. Local spacing of the reference UMAP at k_ref
    k_ref = int(np.clip(median_k, 2, n_ref))
    sample_n = min(n_ref, n_sample)
    if sample_n < n_ref:
        sample_idx = rng.choice(n_ref, size=sample_n, replace=False)
    else:
        sample_idx = np.arange(n_ref)

    tree = cKDTree(ref_umap)
    dists, _ = tree.query(ref_umap[sample_idx], k=k_ref)
    kth_dists = np.asarray(dists, dtype=np.float64)
    if kth_dists.ndim > 1:
        kth_dists = kth_dists[:, -1]
    pos_ref_dists = kth_dists[kth_dists > 0.0]
    ref_scale = float(np.median(pos_ref_dists)) if pos_ref_dists.size > 0 else 0.0

    # 2. Vectorized intra-neighborhood 2D radius from W (excluding anchor self-dist)
    query_scale = 0.0
    if W is not None and W.shape[0] > 0:
        row_nnz = np.diff(W.indptr)
        valid_rows = np.flatnonzero(row_nnz >= 2)
        if valid_rows.size > 0:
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
                anchor_coords = ref_umap[inds[row_arange, anchors]]  # (m, D)
                nbr_coords = ref_umap[inds]  # (m, k, D)
                d = np.linalg.norm(nbr_coords - anchor_coords[:, None, :], axis=2)
                # Mask padded entries and the anchor itself before per-row median
                keep = wts > 0.0
                keep[row_arange, anchors] = False
                d_masked = np.where(keep, d, np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(d_masked, axis=1)
                local_medians.append(med[np.isfinite(med) & (med > 0.0)])

            if local_medians:
                all_med = np.concatenate(local_medians)
                if all_med.size > 0:
                    query_scale = float(np.median(all_med))

    base_scale = max(ref_scale, query_scale)
    if base_scale <= 0.0:
        span = float(np.linalg.norm(ref_umap.max(axis=0) - ref_umap.min(axis=0)))
        base_scale = 0.02 * span if span > 0.0 else 1.0

    return float(sigma_mult * base_scale)


def compute_projection_diagnostics(
    W: sparse.csr_matrix,
    ref_umap: FloatArray,
    projected: FloatArray,
    *,
    sigma: float | None = None,
    effective_weights: sparse.csr_matrix | None = None,
    outlier_radius_mult: float = 2.0,
    batch_size: int = 4096,
) -> ProjectionDiagnostics:
    """Compute per-cell diagnostics comparing projected coordinates to graph neighbors.

    Parameters
    ----------
    W : scipy.sparse.csr_matrix
        Original bipartite weighted adjacency matrix of shape ``(n_query, n_ref)``.
    ref_umap : FloatArray
        Reference coordinates of shape ``(n_ref, n_dims)``.
    projected : FloatArray
        Projected query coordinates of shape ``(n_query, n_dims)``.
    sigma : float | None, default=None
        Spatial scale defining the outlier radius ``outlier_radius_mult * sigma``.
    effective_weights : scipy.sparse.csr_matrix | None, default=None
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
    if outlier_radius_mult <= 0.0:
        raise ValueError(
            f"`outlier_radius_mult` must be positive, got {outlier_radius_mult}."
        )
    if batch_size <= 0:
        raise ValueError(f"`batch_size` must be positive, got {batch_size}.")

    n_query = W.shape[0]
    sigma_val = float(sigma) if sigma is not None else estimate_umap_scale(ref_umap, W)
    radius_sq = (outlier_radius_mult * sigma_val) ** 2

    outlier_frac: FloatArray = np.full(n_query, np.nan, dtype=np.float64)
    spread: FloatArray = np.full(n_query, np.nan, dtype=np.float64)

    for start, end in iter_adaptive_csr_batches(W, max_batch_rows=batch_size):
        inds, wts, valid = pack_csr_batch(W, start, end)
        if inds.shape[1] == 0:
            continue
        w_sum = wts.sum(axis=1)
        proj_slice = projected[start:end]
        ok = valid & (w_sum > 0.0) & np.all(np.isfinite(proj_slice), axis=1)
        if not np.any(ok):
            continue
        nbr_coords = ref_umap[inds[ok]]  # (m, k, D)
        proj_b = proj_slice[ok][:, None, :]  # (m, 1, D)
        dist_sq = np.sum((nbr_coords - proj_b) ** 2, axis=2)  # (m, k)
        w_norm = wts[ok] / w_sum[ok, None]
        out_slice = outlier_frac[start:end]
        spread_slice = spread[start:end]
        out_slice[ok] = np.sum(w_norm * (dist_sq > radius_sq), axis=1)
        spread_slice[ok] = np.sqrt(np.sum(w_norm * dist_sq, axis=1))

    linear_emb = linear_weighted_average(W, ref_umap)
    shift: FloatArray = np.linalg.norm(projected - linear_emb, axis=1)

    weight_mat = effective_weights if effective_weights is not None else W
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


def store_in_query_adata(
    query_adata: AnnDataLike | None,
    embedding: FloatArray,
    key_added: str,
) -> None:
    """Write projected coordinates into ``query_adata.obsm[key_added]``."""
    if not _is_anndata_like(query_adata):
        raise ValueError(
            f"`key_added='{key_added}'` requires `query_adata` (an AnnData-like "
            "object with `.obsm`)."
        )
    query_adata.obsm[key_added] = embedding
