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


def _extract_matrix_from_cellmapper(
    cmap: Any,
    matrix_attr: Optional[str] = None,
) -> MatrixLike:
    """Extract the (n_query, n_ref) weighted adjacency matrix from a CellMapper object."""
    if matrix_attr is not None:
        mat = getattr(cmap, matrix_attr, None)
        if mat is not None:
            return mat
        raise AttributeError(
            f"Provided CellMapper object has no attribute '{matrix_attr}'."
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
        "Could not extract a bipartite weighted matrix from the CellMapper object. "
        "Ensure you have computed the mapping matrix first (e.g. "
        "`cmap.compute_neighbors(...); cmap.compute_mapping_matrix(...)` or `cmap.map(...)`), "
        "or pass the matrix directly."
    )


def _extract_ref_umap_from_cellmapper(
    cmap: Any,
    obsm_key: str = "X_umap",
) -> np.ndarray:
    """Extract reference embedding coordinates from a CellMapper object."""
    ref_adata = getattr(cmap, "reference", None)
    if ref_adata is None:
        # Self-mapping mode in CellMapper uses query as reference
        ref_adata = getattr(cmap, "query", None)

    if ref_adata is None or not hasattr(ref_adata, "obsm"):
        raise ValueError(
            "Could not locate reference AnnData with `.obsm` on the CellMapper object. "
            "Please pass `ref_umap` explicitly."
        )

    if obsm_key not in ref_adata.obsm:
        available = list(ref_adata.obsm.keys())
        raise KeyError(
            f"Reference AnnData `.obsm` does not contain '{obsm_key}'. "
            f"Available keys: {available}"
        )

    return np.asarray(ref_adata.obsm[obsm_key])


def extract_bipartite_inputs(
    source: Any,
    ref_umap: Optional[np.ndarray] = None,
    *,
    obsm_key: str = "X_umap",
    matrix_attr: Optional[str] = None,
    weight_power: float = 1.0,
) -> Tuple[sparse.csr_matrix, np.ndarray, Optional[Any]]:
    """Normalize either a CellMapper object or a bipartite matrix into ``(W, ref_umap, cmap)``.

    Parameters
    ----------
    source : CellMapper or scipy.sparse.spmatrix or np.ndarray
        Either a fitted ``CellMapper`` instance or a bipartite weighted adjacency
        matrix of shape ``(n_query, n_ref)`` with non-negative weights.
    ref_umap : np.ndarray, optional
        Reference embedding of shape ``(n_ref, n_dims)``. Required when ``source``
        is a matrix; optional when ``source`` is a ``CellMapper`` object (in which
        case it is read from ``source.reference.obsm[obsm_key]``).
    obsm_key : str, default="X_umap"
        Key in ``reference.obsm`` used when ``source`` is a ``CellMapper`` object
        and ``ref_umap`` is not explicitly provided.
    matrix_attr : str, optional
        Optional attribute name on a ``CellMapper`` object from which to read the
        bipartite matrix.
    weight_power : float, default=1.0
        Optional exponent applied to non-zero weights (``w ** weight_power``).
        Values ``> 1`` sharpen latent weights before 2D-aware projection.

    Returns
    -------
    W : scipy.sparse.csr_matrix
        Validated float64 CSR matrix of shape ``(n_query, n_ref)`` with strictly
        positive stored entries.
    ref_coords : np.ndarray
        Float64 array of shape ``(n_ref, n_dims)``.
    cmap_obj : Any or None
        The original ``CellMapper`` object if one was passed, else ``None``.
    """
    if weight_power <= 0:
        raise ValueError(f"`weight_power` must be positive, got {weight_power}.")

    if _is_matrix_like(source):
        cmap_obj = None
        raw_mat = source
        if ref_umap is None:
            raise ValueError(
                "`ref_umap` must be provided when `source` is a matrix."
            )
        ref_coords = np.asarray(ref_umap, dtype=np.float64)
    else:
        cmap_obj = source
        raw_mat = _extract_matrix_from_cellmapper(source, matrix_attr=matrix_attr)
        if ref_umap is None:
            ref_coords = np.asarray(
                _extract_ref_umap_from_cellmapper(source, obsm_key=obsm_key),
                dtype=np.float64,
            )
        else:
            ref_coords = np.asarray(ref_umap, dtype=np.float64)

    if ref_coords.ndim != 2:
        raise ValueError(
            f"`ref_umap` must be a 2D array of shape (n_ref, n_dims), got shape {ref_coords.shape}."
        )
    if not np.all(np.isfinite(ref_coords)):
        raise ValueError("`ref_umap` contains NaN or infinite values.")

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
            f"(expected n_ref={ref_coords.shape[0]} columns to match `ref_umap` "
            f"shape {ref_coords.shape}).{hint}"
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

    return W, ref_coords, cmap_obj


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
    """Compute standard CellMapper-style row-normalized linear weighted average."""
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
        # Degenerate fallback: fraction of bounding-box diagonal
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


def extract_query_umap_from_cellmapper(
    cmap: Any,
    obsm_key: str = "X_umap",
) -> np.ndarray:
    """Extract an existing query embedding (e.g. from ``cmap.map_obsm``) from ``cmap.query.obsm``."""
    query_adata = getattr(cmap, "query", None)
    if query_adata is None or not hasattr(query_adata, "obsm"):
        raise ValueError(
            "Could not locate query AnnData with `.obsm` on the CellMapper object. "
            "Pass the initial coordinates directly as `init=query_umap`."
        )
    if obsm_key not in query_adata.obsm:
        available = list(query_adata.obsm.keys())
        raise KeyError(
            f"Query AnnData `.obsm` does not contain '{obsm_key}'. "
            f"Run `cmap.map_obsm('{obsm_key}')` first or pass `init=query_umap`. "
            f"Available keys: {available}"
        )
    return np.asarray(query_adata.obsm[obsm_key], dtype=np.float64)


def store_in_cellmapper(
    cmap: Any,
    embedding: np.ndarray,
    key_added: str,
) -> None:
    """Optionally write projected coordinates into ``cmap.query.obsm[key_added]``."""
    query_adata = getattr(cmap, "query", None)
    if query_adata is None or not hasattr(query_adata, "obsm"):
        raise ValueError(
            f"Cannot store '{key_added}': CellMapper object has no `.query.obsm`."
        )
    query_adata.obsm[key_added] = embedding
