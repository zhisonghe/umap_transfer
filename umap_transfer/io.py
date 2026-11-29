"""Input extraction, validation, and diagnostics for bipartite UMAP projection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, Union
import warnings

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


MatrixLike = Union[sparse.spmatrix, np.ndarray]


@dataclass
class ProjectionResult:
    """Container for projected UMAP coordinates and diagnostic metadata.

    Attributes
    ----------
    embedding : np.ndarray
        Projected query coordinates of shape ``(n_query, n_dims)``.
    method : str
        Projection method used (e.g., ``"sgd"`` or ``"irls"``).
    effective_weights : scipy.sparse.csr_matrix or None
        For IRLS, the final 2D-reweighted row-stochastic bipartite matrix of
        shape ``(n_query, n_ref)``. ``None`` for SGD.
    sigma : float or None
        Spatial bandwidth scale used (for IRLS or KDE-mode initialization).
    params : dict
        Hyperparameters used during projection (e.g., ``a``, ``b``, ``kernel``).
    diagnostics : dict
        Per-cell and summary diagnostics (outlier weight fraction, shift from
        linear average, neighbor spread, effective number of neighbors).
    """

    embedding: np.ndarray
    method: str
    effective_weights: Optional[sparse.csr_matrix] = None
    sigma: Optional[float] = None
    params: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _is_matrix_like(obj: Any) -> bool:
    return sparse.issparse(obj) or isinstance(obj, np.ndarray)


def _is_anndata_like(obj: Any) -> bool:
    """Duck-type check for AnnData-like containers exposing ``.obsm``."""
    return obj is not None and not _is_matrix_like(obj) and hasattr(obj, "obsm")


def _extract_matrix_from_cellmapper(
    cmap: Any,
    matrix_attr: Optional[str] = None,
) -> MatrixLike:
    """Extract the ``(n_query, n_ref)`` weighted adjacency matrix from a CellMapper-like object."""
    if matrix_attr is not None:
        mat = getattr(cmap, matrix_attr, None)
        if mat is not None:
            return mat
        raise AttributeError(
            f"Provided object has no attribute '{matrix_attr}'."
        )

    # 1. Public mapping_matrix property/attribute
    mat = getattr(cmap, "mapping_matrix", None)
    if mat is not None:
        return mat

    # 2. MappingOperator container (public or private)
    for op_attr in ("mapping_operator", "_mapping_operator"):
        op = getattr(cmap, op_attr, None)
        if op is not None:
            mat = getattr(op, "matrix", None)
            if mat is not None:
                return mat

    # 3. Fallback: neighbor graph connectivities
    knn = getattr(cmap, "knn", None)
    if knn is not None:
        for attr in ("connectivities", "weights", "matrix"):
            mat = getattr(knn, attr, None)
            if mat is not None:
                return mat

    # 4. Fallback: AnnData-like obsp
    obsp = getattr(cmap, "obsp", None)
    if obsp is not None and "mapping_matrix" in obsp:
        return obsp["mapping_matrix"]

    raise ValueError(
        "Could not extract a bipartite weighted adjacency matrix from `source`. "
        "Pass a `(n_query, n_ref)` sparse/dense matrix directly, or ensure the "
        "mapping object has computed its mapping matrix."
    )


def _extract_embedding_from_adata(
    adata: Any,
    obsm_key: str,
    *,
    role: str = "reference",
) -> np.ndarray:
    """Read an embedding array from ``adata.obsm[obsm_key]``."""
    if adata is None or not hasattr(adata, "obsm"):
        raise ValueError(
            f"Expected a {role} AnnData-like object with `.obsm`."
        )
    if obsm_key not in adata.obsm:
        available = list(adata.obsm.keys())
        raise KeyError(
            f"{role.capitalize()} AnnData `.obsm` does not contain '{obsm_key}'. "
            f"Available keys: {available}"
        )
    return np.asarray(adata.obsm[obsm_key], dtype=np.float64)


def extract_bipartite_inputs(
    source: Any,
    ref_umap: Optional[Any] = None,
    *,
    ref_adata: Optional[Any] = None,
    query_adata: Optional[Any] = None,
    obsm_key: str = "X_umap",
    matrix_attr: Optional[str] = None,
    weight_power: float = 1.0,
) -> Tuple[sparse.csr_matrix, np.ndarray, Optional[Any]]:
    """Normalize bipartite graph + reference/query inputs into ``(W, ref_coords, query_adata)``.

    Supports three input modes (all duck-typed, with no hard dependency on
    ``anndata`` or ``cellmapper``):

    1. **Matrix + array:** ``source=W`` (sparse/dense ``(n_query, n_ref)``) and
       ``ref_umap=coords`` (``(n_ref, n_dims)``).
    2. **Matrix + AnnData:** ``source=W`` with ``ref_adata=adata_ref`` (or
       ``ref_umap=adata_ref``) and optional ``query_adata=adata_query``. Reads
       reference coordinates from ``adata_ref.obsm[obsm_key]`` and returns
       ``adata_query`` so ``init="query_obsm"`` and ``key_added`` work seamlessly.
    3. **CellMapper object (optional):** ``source=cmap`` (duck-typed), reading
       the bipartite matrix, reference ``.obsm[obsm_key]``, and query AnnData.

    Parameters
    ----------
    source : scipy.sparse.spmatrix or np.ndarray or CellMapper
        Bipartite weighted adjacency matrix of shape ``(n_query, n_ref)`` with
        non-negative weights, or a fitted ``CellMapper``-like object.
    ref_umap : np.ndarray or AnnData, optional
        Reference embedding of shape ``(n_ref, n_dims)`` or a reference ``AnnData``
        object (from which ``.obsm[obsm_key]`` is extracted).
    ref_adata : AnnData, optional
        Reference ``AnnData`` object containing ``.obsm[obsm_key]``. Alternative
        to passing ``ref_umap``.
    query_adata : AnnData, optional
        Query ``AnnData`` object. Used for validating ``n_obs == n_query``,
        reading initial coordinates via ``init="query_obsm"`` / ``init_obsm_key``,
        and writing output coordinates when ``key_added`` is provided.
    obsm_key : str, default="X_umap"
        Key in ``ref_adata.obsm`` containing the reference UMAP coordinates.
    matrix_attr : str, optional
        Optional attribute name if extracting the matrix from a wrapper object.
    weight_power : float, default=1.0
        Optional exponent applied to non-zero weights (``w ** weight_power``).

    Returns
    -------
    W : scipy.sparse.csr_matrix
        Validated float64 CSR matrix of shape ``(n_query, n_ref)`` with strictly
        positive stored entries.
    ref_coords : np.ndarray
        Float64 array of shape ``(n_ref, n_dims)``.
    resolved_query_adata : Any or None
        Query ``AnnData`` object (from ``query_adata`` or ``source.query``), or ``None``.
    """
    if weight_power <= 0:
        raise ValueError(f"`weight_power` must be positive, got {weight_power}.")

    if ref_umap is not None and ref_adata is not None:
        raise ValueError("Pass either `ref_umap` or `ref_adata`, not both.")

    resolved_query_adata = query_adata

    if _is_matrix_like(source):
        raw_mat = source
        if ref_adata is not None:
            ref_coords = _extract_embedding_from_adata(
                ref_adata, obsm_key, role="reference"
            )
        elif ref_umap is not None:
            if _is_anndata_like(ref_umap):
                ref_coords = _extract_embedding_from_adata(
                    ref_umap, obsm_key, role="reference"
                )
            else:
                ref_coords = np.asarray(ref_umap, dtype=np.float64)
        else:
            raise ValueError(
                "Either `ref_umap` or `ref_adata` must be provided when `source` is a matrix."
            )
    else:
        # Optional CellMapper-like object support (duck-typed)
        raw_mat = _extract_matrix_from_cellmapper(source, matrix_attr=matrix_attr)
        if resolved_query_adata is None:
            resolved_query_adata = getattr(source, "query", None)

        if ref_adata is not None:
            ref_coords = _extract_embedding_from_adata(
                ref_adata, obsm_key, role="reference"
            )
        elif ref_umap is not None:
            if _is_anndata_like(ref_umap):
                ref_coords = _extract_embedding_from_adata(
                    ref_umap, obsm_key, role="reference"
                )
            else:
                ref_coords = np.asarray(ref_umap, dtype=np.float64)
        else:
            cm_ref = getattr(source, "reference", None)
            if cm_ref is None:
                # Self-mapping mode uses query as reference
                cm_ref = getattr(source, "query", None)
            ref_coords = _extract_embedding_from_adata(
                cm_ref, obsm_key, role="reference"
            )

    if ref_coords.ndim != 2:
        raise ValueError(
            f"Reference UMAP must be a 2D array of shape (n_ref, n_dims), got shape {ref_coords.shape}."
        )
    if not np.all(np.isfinite(ref_coords)):
        raise ValueError("Reference UMAP contains NaN or infinite values.")

    if sparse.issparse(raw_mat):
        W = raw_mat.tocsr(copy=True).astype(np.float64)
    else:
        arr = np.asarray(raw_mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"Bipartite adjacency matrix must be 2D, got shape {arr.shape}."
            )
        W = sparse.csr_matrix(arr)

    if W.shape[1] != ref_coords.shape[0]:
        hint = ""
        if W.shape[0] == ref_coords.shape[0]:
            hint = " Did you pass a transposed (n_ref, n_query) matrix?"
        raise ValueError(
            f"Incompatible shapes: adjacency matrix has shape {W.shape} "
            f"(expected n_ref={ref_coords.shape[0]} columns to match reference "
            f"embedding shape {ref_coords.shape}).{hint}"
        )

    if resolved_query_adata is not None:
        q_n_obs = getattr(resolved_query_adata, "n_obs", None)
        if q_n_obs is not None and int(q_n_obs) != W.shape[0]:
            raise ValueError(
                f"Incompatible query size: `query_adata` has n_obs={q_n_obs}, "
                f"but bipartite matrix has n_query={W.shape[0]} rows."
            )

    if W.nnz > 0:
        if not np.all(np.isfinite(W.data)):
            raise ValueError("Bipartite adjacency matrix contains NaN or infinite weights.")
        if np.any(W.data < 0):
            raise ValueError("Bipartite adjacency matrix must have non-negative weights.")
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

    return W, ref_coords, resolved_query_adata


def pack_csr_batch(
    W: sparse.csr_matrix,
    start: int,
    end: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack CSR rows ``[start, end)`` into padded dense arrays ``(indices, weights, valid_mask)``.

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

    valid_mask = lengths > 0
    if np.all(lengths == max_k):
        # Fast path: uniform k across the batch (common for kNN graphs)
        s, e = int(indptr[0]), int(indptr[-1])
        inds = W.indices[s:e].reshape(batch_size, max_k).astype(np.int64, copy=False)
        wts = W.data[s:e].reshape(batch_size, max_k).astype(np.float64, copy=False)
        return inds, wts, valid_mask

    # General ragged CSR path (vectorized placement)
    inds = np.zeros((batch_size, max_k), dtype=np.int64)
    wts = np.zeros((batch_size, max_k), dtype=np.float64)
    s, e = int(indptr[0]), int(indptr[-1])
    total_nnz = e - s
    if total_nnz > 0:
        row_ids = np.repeat(np.arange(batch_size, dtype=np.int64), lengths)
        col_offsets = np.arange(total_nnz, dtype=np.int64) - np.repeat(
            indptr[:-1] - s, lengths
        )
        inds[row_ids, col_offsets] = W.indices[s:e]
        wts[row_ids, col_offsets] = W.data[s:e]
    return inds, wts, valid_mask


def linear_weighted_average(
    W: sparse.csr_matrix,
    ref_umap: np.ndarray,
) -> np.ndarray:
    """Compute standard row-normalized linear weighted average (barycentric projection)."""
    n_query = W.shape[0]
    n_dims = ref_umap.shape[1]
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    out = np.full((n_query, n_dims), np.nan, dtype=np.float64)
    valid = row_sums > 0
    if np.any(valid):
        inv = np.zeros_like(row_sums)
        inv[valid] = 1.0 / row_sums[valid]
        M = sparse.diags(inv) @ W
        out[valid] = (M @ ref_umap)[valid]
    return out


def estimate_umap_scale(
    ref_umap: np.ndarray,
    W: Optional[sparse.csr_matrix] = None,
    *,
    n_sample: int = 5000,
    sigma_mult: float = 2.0,
    random_state: Optional[int] = 0,
) -> float:
    """Automatically estimate a scale-invariant 2D neighborhood bandwidth ``sigma``.

    Combines the local spacing of ``ref_umap`` (via a KD-tree) with the typical
    intra-neighborhood 2D radius of query cells (median distance from each query
    cell's highest-weight neighbor to its other neighbors). Using the median
    across neighbors and across cells makes the estimate robust to outlier edges
    while adapting automatically to arbitrary UMAP coordinate scales.
    """
    rng = np.random.default_rng(random_state)
    n_ref = ref_umap.shape[0]
    if n_ref < 2:
        return 1.0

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
    if dists.ndim == 1:
        kth_dists = dists
    else:
        kth_dists = dists[:, -1]
    pos_ref_dists = kth_dists[kth_dists > 0]
    ref_scale = float(np.median(pos_ref_dists)) if pos_ref_dists.size > 0 else 0.0

    # 2. Typical intra-neighborhood 2D radius from W (robust median-of-medians)
    query_scale = 0.0
    if W is not None and W.shape[0] >= 10:
        row_nnz = np.diff(W.indptr)
        valid_rows = np.flatnonzero(row_nnz >= 2)
        if valid_rows.size > 0:
            q_sample_n = min(valid_rows.size, n_sample)
            if q_sample_n < valid_rows.size:
                q_idx = rng.choice(valid_rows, size=q_sample_n, replace=False)
            else:
                q_idx = valid_rows

            local_medians = np.empty(q_idx.size, dtype=np.float64)
            for idx_pos, row_i in enumerate(q_idx):
                s, e = W.indptr[row_i], W.indptr[row_i + 1]
                nbrs = W.indices[s:e]
                wts = W.data[s:e]
                anchor = nbrs[int(np.argmax(wts))]
                diffs = ref_umap[nbrs] - ref_umap[anchor]
                d = np.linalg.norm(diffs, axis=1)
                local_medians[idx_pos] = float(np.median(d))

            pos_q = local_medians[local_medians > 0]
            if pos_q.size > 0:
                query_scale = float(np.median(pos_q))

    base_scale = max(ref_scale, query_scale)
    if base_scale <= 0.0:
        span = float(np.linalg.norm(ref_umap.max(axis=0) - ref_umap.min(axis=0)))
        base_scale = 0.02 * span if span > 0 else 1.0

    return float(sigma_mult * base_scale)


def compute_projection_diagnostics(
    W: sparse.csr_matrix,
    ref_umap: np.ndarray,
    projected: np.ndarray,
    *,
    sigma: Optional[float] = None,
    effective_weights: Optional[sparse.csr_matrix] = None,
    outlier_radius_mult: float = 2.0,
    batch_size: int = 4096,
) -> Dict[str, Any]:
    """Compute per-cell diagnostics comparing projected coordinates to original neighbors.

    Returns a dictionary containing:
    - ``outlier_weight_fraction``: fraction of original bipartite weight lying at
      2D distance ``> outlier_radius_mult * sigma`` from each projected cell.
    - ``neighbor_spread``: weighted RMS 2D distance of original neighbors to the
      projected coordinate.
    - ``shift_from_linear``: Euclidean distance between projected coordinates and
      standard linear weighted averaging.
    - ``effective_n_neighbors``: inverse Simpson index ``1 / sum(m_ij^2)`` of
      ``effective_weights`` (if provided) or original normalized weights.
    """
    n_query = W.shape[0]
    if sigma is None:
        sigma = estimate_umap_scale(ref_umap, W)
    radius_sq = (outlier_radius_mult * sigma) ** 2

    outlier_frac = np.full(n_query, np.nan, dtype=np.float64)
    spread = np.full(n_query, np.nan, dtype=np.float64)

    for start in range(0, n_query, batch_size):
        end = min(start + batch_size, n_query)
        inds, wts, valid = pack_csr_batch(W, start, end)
        if inds.shape[1] == 0:
            continue
        w_sum = wts.sum(axis=1)
        ok = valid & (w_sum > 0) & np.all(np.isfinite(projected[start:end]), axis=1)
        if not np.any(ok):
            continue
        nbr_coords = ref_umap[inds[ok]]  # (m, k, D)
        proj_b = projected[start:end][ok][:, None, :]  # (m, 1, D)
        dist_sq = np.sum((nbr_coords - proj_b) ** 2, axis=2)  # (m, k)
        w_norm = wts[ok] / w_sum[ok, None]
        outlier_frac[start:end][ok] = np.sum(w_norm * (dist_sq > radius_sq), axis=1)
        spread[start:end][ok] = np.sqrt(np.sum(w_norm * dist_sq, axis=1))

    linear_emb = linear_weighted_average(W, ref_umap)
    shift = np.linalg.norm(projected - linear_emb, axis=1)

    weight_mat = effective_weights if effective_weights is not None else W
    w_sums = np.asarray(weight_mat.sum(axis=1)).ravel()
    eff_k = np.full(n_query, np.nan, dtype=np.float64)
    valid_w = w_sums > 0
    if np.any(valid_w):
        inv = np.zeros_like(w_sums)
        inv[valid_w] = 1.0 / w_sums[valid_w]
        M = sparse.diags(inv) @ weight_mat
        M_sq_sum = np.asarray(M.multiply(M).sum(axis=1)).ravel()
        pos_sq = valid_w & (M_sq_sum > 0)
        eff_k[pos_sq] = 1.0 / M_sq_sum[pos_sq]

    return {
        "outlier_weight_fraction": outlier_frac,
        "neighbor_spread": spread,
        "shift_from_linear": shift,
        "effective_n_neighbors": eff_k,
        "sigma": float(sigma),
    }


def extract_query_embedding_from_adata(
    query_adata: Any,
    obsm_key: str = "X_umap",
) -> np.ndarray:
    """Extract initial query coordinates from ``query_adata.obsm[obsm_key]``."""
    if query_adata is None or not hasattr(query_adata, "obsm"):
        raise ValueError(
            "`init='query_obsm'` / `init_obsm_key` requires `query_adata` "
            "(an AnnData-like object with `.obsm`). Otherwise pass the array "
            "directly via `init=query_umap`."
        )
    return _extract_embedding_from_adata(query_adata, obsm_key, role="query")


def store_in_query_adata(
    query_adata: Any,
    embedding: np.ndarray,
    key_added: str,
) -> None:
    """Write projected coordinates into ``query_adata.obsm[key_added]``."""
    if query_adata is None or not hasattr(query_adata, "obsm"):
        raise ValueError(
            f"`key_added='{key_added}'` requires `query_adata` (an AnnData-like "
            "object with `.obsm`)."
        )
    query_adata.obsm[key_added] = embedding
