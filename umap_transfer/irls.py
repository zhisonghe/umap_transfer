"""Option 2: 2D-geometry-aware non-linear reweighting (Cauchy / Mean-Shift / UMAP / L1 IRLS)."""

from __future__ import annotations

from typing import Any, Literal, Optional, Tuple, Union

import numpy as np
from scipy import sparse

from .io import (
    ProjectionResult,
    compute_projection_diagnostics,
    estimate_umap_scale,
    extract_bipartite_inputs,
    extract_query_umap_from_cellmapper,
    linear_weighted_average,
    pack_csr_batch,
    store_in_cellmapper,
)


KernelType = Literal["cauchy", "gaussian", "umap", "l1"]
InitType = Union[
    Literal["kde_mode", "medoid", "top_neighbor", "weighted_mean", "query_obsm"],
    np.ndarray,
]


def _select_top_k_per_row(
    inds: np.ndarray,
    wts: np.ndarray,
    k_limit: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep top ``k_limit`` entries by weight per row for O(k^2) mode initialization."""
    k = inds.shape[1]
    if k <= k_limit:
        return inds, wts
    top_pos = np.argpartition(wts, -k_limit, axis=1)[:, -k_limit:]
    rows = np.arange(inds.shape[0])[:, None]
    return inds[rows, top_pos], wts[rows, top_pos]


def _init_batch(
    inds: np.ndarray,
    wts: np.ndarray,
    valid: np.ndarray,
    ref_umap: np.ndarray,
    *,
    init: str,
    sigma: float,
    kernel: KernelType,
    max_init_neighbors: int = 256,
) -> np.ndarray:
    """Initialize projected coordinates for a packed batch of query cells."""
    batch_size = inds.shape[0]
    n_dims = ref_umap.shape[1]
    out = np.full((batch_size, n_dims), np.nan, dtype=np.float64)

    if inds.shape[1] == 0 or not np.any(valid):
        return out

    v_inds = inds[valid]
    v_wts = wts[valid]

    if init == "top_neighbor":
        best = np.argmax(v_wts, axis=1)
        chosen = v_inds[np.arange(v_inds.shape[0]), best]
        out[valid] = ref_umap[chosen]
        return out

    if init == "weighted_mean":
        coords = ref_umap[v_inds]  # (m, k, D)
        w_sum = v_wts.sum(axis=1, keepdims=True)
        out[valid] = np.einsum("mk,mkd->md", v_wts, coords) / w_sum
        return out

    # Pairwise 2D distance based initializers: cap k to bound O(k^2) memory
    c_inds, c_wts = _select_top_k_per_row(v_inds, v_wts, max_init_neighbors)
    coords = ref_umap[c_inds]  # (m, k, D)
    # Pairwise squared distances: (m, k, k)
    diff = coords[:, :, None, :] - coords[:, None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)

    if init == "medoid":
        # Weighted L1 distance sum from each candidate neighbor j to all neighbors m
        dist = np.sqrt(np.maximum(dist_sq, 0.0))
        cost = np.einsum("mjk,mk->mj", dist, c_wts)
        # Disallow padded (zero-weight) entries from being selected
        cost = np.where(c_wts > 0, cost, np.inf)
        best = np.argmin(cost, axis=1)
        chosen = c_inds[np.arange(c_inds.shape[0]), best]
        out[valid] = ref_umap[chosen]
        return out

    if init == "kde_mode":
        inv_sigma_sq = 1.0 / (sigma * sigma)
        if kernel == "gaussian":
            K = np.exp(-0.5 * dist_sq * inv_sigma_sq)
        else:
            # Cauchy kernel works cleanly for cauchy, umap, and l1
            K = 1.0 / (1.0 + dist_sq * inv_sigma_sq)
        density = np.einsum("mjk,mk->mj", K, c_wts)
        density = np.where(c_wts > 0, density, -np.inf)
        best = np.argmax(density, axis=1)
        chosen = c_inds[np.arange(c_inds.shape[0]), best]
        out[valid] = ref_umap[chosen]
        return out

    raise ValueError(
        f"Unknown init='{init}'. Expected one of "
        "'kde_mode', 'medoid', 'top_neighbor', 'weighted_mean', or an ndarray."
    )


def initialize_query_embedding(
    W: sparse.csr_matrix,
    ref_umap: np.ndarray,
    *,
    init: InitType = "kde_mode",
    sigma: Optional[float] = None,
    kernel: KernelType = "cauchy",
    batch_size: int = 2048,
    max_init_neighbors: int = 256,
) -> np.ndarray:
    """Compute robust initial 2D coordinates for query cells from a bipartite graph.

    Parameters
    ----------
    W : scipy.sparse.csr_matrix
        Bipartite weighted adjacency matrix of shape ``(n_query, n_ref)``.
    ref_umap : np.ndarray
        Reference embedding of shape ``(n_ref, n_dims)``.
    init : str or np.ndarray, default="kde_mode"
        Initialization strategy:
        - ``"kde_mode"``: neighbor with highest weighted 2D kernel density among
          the cell's own neighbors (handles outliers and 50/50 split clusters).
        - ``"medoid"``: weighted 2D L1 medoid neighbor.
        - ``"top_neighbor"``: highest-weight reference neighbor.
        - ``"weighted_mean"``: standard linear weighted average.
        - Custom ``np.ndarray`` of shape ``(n_query, n_dims)``.
    sigma : float, optional
        Bandwidth for ``"kde_mode"``. Estimated automatically if ``None``.
    kernel : {"cauchy", "gaussian", "umap", "l1"}, default="cauchy"
        Kernel family used by ``"kde_mode"``.
    batch_size : int, default=2048
        Number of query cells processed per vectorized batch.
    max_init_neighbors : int, default=256
        Maximum neighbors per cell used in O(k^2) pairwise mode search.

    Returns
    -------
    np.ndarray
        Initial coordinates of shape ``(n_query, n_dims)``.
    """
    n_query = W.shape[0]
    n_dims = ref_umap.shape[1]

    if not isinstance(init, str):
        arr = np.asarray(init, dtype=np.float64)
        if arr.shape != (n_query, n_dims):
            raise ValueError(
                f"Custom `init` array must have shape {(n_query, n_dims)}, got {arr.shape}."
            )
        return arr.copy()

    if init == "weighted_mean":
        return linear_weighted_average(W, ref_umap)

    if sigma is None:
        sigma = estimate_umap_scale(ref_umap, W)

    out = np.full((n_query, n_dims), np.nan, dtype=np.float64)
    for start in range(0, n_query, batch_size):
        end = min(start + batch_size, n_query)
        inds, wts, valid = pack_csr_batch(W, start, end)
        out[start:end] = _init_batch(
            inds,
            wts,
            valid,
            ref_umap,
            init=init,
            sigma=sigma,
            kernel=kernel,
            max_init_neighbors=max_init_neighbors,
        )
    return out


def _compute_irls_weights(
    wts: np.ndarray,
    dist_sq: np.ndarray,
    *,
    kernel: KernelType,
    sigma: float,
    a: float,
    b: float,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute row-normalized non-linearly transformed weights for one IRLS step."""
    pos_mask = wts > 0.0

    if kernel == "cauchy":
        # Minimizes sum_j w_ij * log(1 + d_ij^2 / sigma^2)  [t-UMAP attractive loss]
        inv_sigma_sq = 1.0 / (sigma * sigma)
        eff = np.where(pos_mask, wts / (1.0 + dist_sq * inv_sigma_sq), 0.0)
        denom = eff.sum(axis=1, keepdims=True)
        return np.divide(eff, denom, out=np.zeros_like(eff), where=denom > 0)

    if kernel == "gaussian":
        # Weighted Gaussian Mean-Shift: maximizes sum_j w_ij * exp(-d_ij^2 / (2 sigma^2))
        # Log-sum-exp stabilization prevents 0/0 underflow when d >> sigma.
        inv_2sigma_sq = 0.5 / (sigma * sigma)
        safe_wts = np.where(pos_mask, wts, 1.0)
        log_eff = np.where(
            pos_mask,
            np.log(safe_wts) - dist_sq * inv_2sigma_sq,
            -np.inf,
        )
        row_max = np.max(log_eff, axis=1, keepdims=True)
        shifted = np.where(pos_mask, np.exp(log_eff - row_max), 0.0)
        denom = shifted.sum(axis=1, keepdims=True)
        return np.divide(shifted, denom, out=np.zeros_like(shifted), where=denom > 0)

    if kernel == "umap":
        # Minimizes sum_j w_ij * log(1 + a * d_ij^(2b))  [exact UMAP attractive loss]
        # IRLS multiplier: (d^2 + eps^2)^(b - 1) / (1 + a * (d^2 + eps^2)^b)
        d2_safe = dist_sq + eps * eps
        d2_b = np.power(d2_safe, b)
        mult = np.power(d2_safe, b - 1.0) / (1.0 + a * d2_b)
        eff = np.where(pos_mask, wts * mult, 0.0)
        denom = eff.sum(axis=1, keepdims=True)
        return np.divide(eff, denom, out=np.zeros_like(eff), where=denom > 0)

    if kernel == "l1":
        # Weighted geometric median (Weiszfeld's algorithm): minimizes sum_j w_ij * ||y - y_j||
        mult = 1.0 / np.sqrt(dist_sq + eps * eps)
        eff = np.where(pos_mask, wts * mult, 0.0)
        denom = eff.sum(axis=1, keepdims=True)
        return np.divide(eff, denom, out=np.zeros_like(eff), where=denom > 0)

    raise ValueError(
        f"Unknown kernel='{kernel}'. Expected one of 'cauchy', 'gaussian', 'umap', 'l1'."
    )


def project_umap_irls(
    source: Any,
    ref_umap: Optional[np.ndarray] = None,
    *,
    kernel: KernelType = "cauchy",
    sigma: Optional[float] = None,
    sigma_mult: float = 2.0,
    a: Optional[float] = None,
    b: Optional[float] = None,
    init: InitType = "kde_mode",
    max_iter: int = 25,
    tol: float = 1e-4,
    weight_power: float = 1.0,
    batch_size: int = 2048,
    max_init_neighbors: int = 256,
    obsm_key: str = "X_umap",
    matrix_attr: Optional[str] = None,
    key_added: Optional[str] = None,
    return_details: bool = False,
    random_state: Optional[int] = 0,
) -> Union[np.ndarray, ProjectionResult]:
    """Project query cells onto a reference UMAP via 2D-aware non-linear IRLS (Option 2).

    Minimizes a robust redescending objective (Cauchy / t-UMAP, Gaussian Mean-Shift,
    UMAP attractive energy, or L1 geometric median) over each query cell's reference
    neighbors in 2D UMAP space. Unlike linear weighted averaging, distant 2D outlier
    neighbors have their effective weights smoothly driven toward zero.

    Parameters
    ----------
    source : CellMapper or scipy.sparse.spmatrix or np.ndarray
        A fitted ``CellMapper`` object or a ``(n_query, n_ref)`` bipartite weighted
        adjacency matrix.
    ref_umap : np.ndarray, optional
        Reference UMAP coordinates of shape ``(n_ref, n_dims)``. Required if
        ``source`` is a matrix; automatically read from ``source.reference.obsm[obsm_key]``
        if ``source`` is a ``CellMapper`` object.
    kernel : {"cauchy", "gaussian", "umap", "l1"}, default="cauchy"
        Robust kernel defining the 2D-aware weight transformation:
        - ``"cauchy"``: ``w_ij / (1 + d_ij^2 / sigma^2)`` (t-UMAP attractive loss).
        - ``"gaussian"``: ``w_ij * exp(-d_ij^2 / (2 * sigma^2))`` (weighted Mean-Shift).
        - ``"umap"``: exact UMAP attractive loss ``log(1 + a * d_ij^(2b))``.
        - ``"l1"``: weighted geometric median (convex, parameter-free).
    sigma : float, optional
        2D spatial bandwidth. If ``None``, automatically calibrated to the local
        scale of ``ref_umap`` and ``W`` via :func:`estimate_umap_scale`.
    sigma_mult : float, default=2.0
        Multiplier applied to the auto-estimated local scale when ``sigma is None``.
    a, b : float, optional
        Curve parameters for ``kernel="umap"``. If omitted, ``b=0.9`` and
        ``a = 1.0 / (sigma ** (2 * b))``.
    init : {"kde_mode", "medoid", "top_neighbor", "weighted_mean"} or np.ndarray, default="kde_mode"
        Initialization strategy. ``"kde_mode"`` locks onto the dominant 2D cluster
        among each cell's neighbors before IRLS refinement.
    max_iter : int, default=25
        Maximum number of IRLS iterations per batch.
    tol : float, default=1e-4
        Convergence tolerance on maximum coordinate step (scaled by ``sigma``).
    weight_power : float, default=1.0
        Optional exponent applied to input bipartite weights before IRLS.
    batch_size : int, default=2048
        Query batch size for vectorized NumPy execution.
    max_init_neighbors : int, default=256
        Neighbor cap for O(k^2) pairwise density evaluation during initialization.
    obsm_key : str, default="X_umap"
        Key in ``reference.obsm`` when ``source`` is a ``CellMapper`` object.
    matrix_attr : str, optional
        Explicit attribute name on a ``CellMapper`` object holding the matrix.
    key_added : str, optional
        If ``source`` is a ``CellMapper`` object and ``key_added`` is provided,
        writes the projected coordinates to ``source.query.obsm[key_added]``.
    return_details : bool, default=False
        If ``True``, return a :class:`ProjectionResult` including the final
        2D-reweighted sparse matrix ``effective_weights`` and per-cell diagnostics.
    random_state : int, optional
        Random seed used during subsampled scale estimation.

    Returns
    -------
    np.ndarray or ProjectionResult
        Projected query coordinates of shape ``(n_query, n_dims)``, or a
        :class:`ProjectionResult` when ``return_details=True``.
    """
    if max_iter < 0:
        raise ValueError(f"`max_iter` must be non-negative, got {max_iter}.")

    W, ref_coords, cmap_obj = extract_bipartite_inputs(
        source,
        ref_umap,
        obsm_key=obsm_key,
        matrix_attr=matrix_attr,
        weight_power=weight_power,
    )
    n_query, n_ref = W.shape
    n_dims = ref_coords.shape[1]

    if sigma is None:
        sigma_val = estimate_umap_scale(
            ref_coords,
            W,
            sigma_mult=sigma_mult,
            random_state=random_state,
        )
    else:
        if sigma <= 0:
            raise ValueError(f"`sigma` must be positive, got {sigma}.")
        sigma_val = float(sigma)

    b_val = 0.9 if b is None else float(b)
    a_val = (1.0 / (sigma_val ** (2.0 * b_val))) if a is None else float(a)
    tol_abs = tol * sigma_val

    init_resolved: Any = init
    if isinstance(init, str) and init == "query_obsm":
        if cmap_obj is None:
            raise ValueError(
                "`init='query_obsm'` requires a CellMapper object as `source`. "
                "When passing a matrix, supply the array directly via `init=query_umap`."
            )
        init_resolved = extract_query_umap_from_cellmapper(cmap_obj, obsm_key=obsm_key)

    y_init = initialize_query_embedding(
        W,
        ref_coords,
        init=init_resolved,
        sigma=sigma_val,
        kernel=kernel,
        batch_size=batch_size,
        max_init_neighbors=max_init_neighbors,
    )

    projected = y_init.copy()

    # Track updated CSR weights aligned with W's sparsity pattern if requested
    eff_data = np.zeros_like(W.data) if return_details else None

    for start in range(0, n_query, batch_size):
        end = min(start + batch_size, n_query)
        inds, wts, valid = pack_csr_batch(W, start, end)
        if inds.shape[1] == 0 or not np.any(valid):
            continue

        v_inds = inds[valid]
        v_wts = wts[valid]
        nbr_coords = ref_coords[v_inds]  # (m, k, D)
        y_curr = projected[start:end][valid].copy()  # (m, D)

        eff_w = None
        for _ in range(max_iter):
            diff = nbr_coords - y_curr[:, None, :]  # (m, k, D)
            dist_sq = np.sum(diff * diff, axis=2)  # (m, k)
            eff_w = _compute_irls_weights(
                v_wts,
                dist_sq,
                kernel=kernel,
                sigma=sigma_val,
                a=a_val,
                b=b_val,
            )
            y_next = np.einsum("mk,mkd->md", eff_w, nbr_coords)
            max_shift = float(np.max(np.linalg.norm(y_next - y_curr, axis=1)))
            y_curr = y_next
            if max_shift <= tol_abs:
                break

        # Final weights at converged y_curr if requested
        if return_details:
            diff = nbr_coords - y_curr[:, None, :]
            dist_sq = np.sum(diff * diff, axis=2)
            eff_w = _compute_irls_weights(
                v_wts,
                dist_sq,
                kernel=kernel,
                sigma=sigma_val,
                a=a_val,
                b=b_val,
            )
            valid_indices = np.flatnonzero(valid)
            for local_pos, row_offset in enumerate(valid_indices):
                global_row = start + int(row_offset)
                s, e = int(W.indptr[global_row]), int(W.indptr[global_row + 1])
                deg = e - s
                eff_data[s:e] = eff_w[local_pos, :deg]

        projected[start:end][valid] = y_curr

    if key_added is not None and cmap_obj is not None:
        store_in_cellmapper(cmap_obj, projected, key_added)

    if not return_details:
        return projected

    eff_matrix = sparse.csr_matrix(
        (eff_data, W.indices.copy(), W.indptr.copy()),
        shape=(n_query, n_ref),
    )
    diagnostics = compute_projection_diagnostics(
        W,
        ref_coords,
        projected,
        sigma=sigma_val,
        effective_weights=eff_matrix,
        batch_size=batch_size,
    )
    return ProjectionResult(
        embedding=projected,
        method="irls",
        effective_weights=eff_matrix,
        sigma=sigma_val,
        params={
            "kernel": kernel,
            "sigma": sigma_val,
            "a": a_val,
            "b": b_val,
            "init": init if isinstance(init, str) else "custom",
            "max_iter": max_iter,
            "tol": tol,
            "weight_power": weight_power,
        },
        diagnostics=diagnostics,
    )
