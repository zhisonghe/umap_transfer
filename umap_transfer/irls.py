"""Option 2: 2D-aware non-linear reweighting (Cauchy / Mean-Shift / UMAP / L1)."""

from __future__ import annotations

from typing import Literal, overload

import numpy as np
from scipy import sparse

from ._types import (
    AnnDataLike,
    BaseInitType,
    BoolArray,
    FloatArray,
    IntArray,
    IRLSInitType,
    KernelType,
    RefInputLike,
    SourceLike,
)
from .io import (
    ProjectionResult,
    compute_projection_diagnostics,
    estimate_umap_scale,
    extract_bipartite_inputs,
    iter_adaptive_csr_batches,
    linear_weighted_average,
    pack_csr_batch,
    resolve_query_obsm_init,
    store_in_query_adata,
    validate_query_adata_for_write,
)

_VALID_KERNELS: frozenset[str] = frozenset({"cauchy", "gaussian", "umap", "l1"})


def _validate_kernel(kernel: str) -> KernelType:
    if kernel not in _VALID_KERNELS:
        raise ValueError(
            f"Unknown kernel='{kernel}'. Expected one of 'cauchy', 'gaussian', "
            "'umap', 'l1'."
        )
    return kernel  # type: ignore[return-value]


def _select_top_k_per_row(
    inds: IntArray,
    wts: FloatArray,
    k_limit: int,
) -> tuple[IntArray, FloatArray]:
    """Keep top ``k_limit`` entries by weight per row for O(k^2) mode initialization."""
    k = inds.shape[1]
    if k <= k_limit:
        return inds, wts
    top_pos = np.argpartition(wts, -k_limit, axis=1)[:, -k_limit:]
    rows = np.arange(inds.shape[0])[:, None]
    return inds[rows, top_pos], wts[rows, top_pos]


def _pairwise_dist_sq_batched(coords: FloatArray) -> FloatArray:
    """Compute pairwise squared distances ``(m, k, k)`` without a 4D array."""
    centered = coords - np.mean(coords, axis=1, keepdims=True)
    sq_norms = np.sum(centered * centered, axis=2)  # (m, k)
    gram = np.einsum("mid,mjd->mij", centered, centered)  # (m, k, k)
    dist_sq: FloatArray = np.maximum(
        sq_norms[:, :, None] + sq_norms[:, None, :] - 2.0 * gram,
        0.0,
    )
    return dist_sq


def _init_batch(
    inds: IntArray,
    wts: FloatArray,
    valid: BoolArray,
    ref_umap: FloatArray,
    *,
    init: str,
    sigma: float,
    kernel: KernelType,
    max_init_neighbors: int = 256,
) -> FloatArray:
    """Initialize projected coordinates for a packed batch of query cells."""
    batch_size = inds.shape[0]
    n_dims = ref_umap.shape[1]
    out: FloatArray = np.full((batch_size, n_dims), np.nan, dtype=np.float64)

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

    if init not in ("medoid", "kde_mode"):
        raise ValueError(
            f"Unknown init='{init}'. Expected one of "
            "'kde_mode', 'medoid', 'top_neighbor', 'weighted_mean', or an array-like."
        )

    # Cap k and sub-chunk so m * k^2 stays bounded in memory (~64 MB peak)
    c_inds, c_wts = _select_top_k_per_row(v_inds, v_wts, max_init_neighbors)
    m, k = c_inds.shape
    sub_batch = max(1, 4_000_000 // max(k * k, 1))
    chosen_all = np.empty(m, dtype=np.int64)
    inv_sigma_sq = 1.0 / (sigma * sigma)

    for s in range(0, m, sub_batch):
        e = min(s + sub_batch, m)
        sub_inds = c_inds[s:e]
        sub_wts = c_wts[s:e]
        coords = ref_umap[sub_inds]  # (sub_m, k, D)
        dist_sq = _pairwise_dist_sq_batched(coords)  # (sub_m, k, k)
        row_arange = np.arange(e - s)

        if init == "medoid":
            dist = np.sqrt(dist_sq)
            cost = np.einsum("mjk,mk->mj", dist, sub_wts)
            cost = np.where(sub_wts > 0.0, cost, np.inf)
            best = np.argmin(cost, axis=1)
        else:
            if kernel == "gaussian":
                K = np.exp(-0.5 * dist_sq * inv_sigma_sq)
            else:
                K = 1.0 / (1.0 + dist_sq * inv_sigma_sq)
            density = np.einsum("mjk,mk->mj", K, sub_wts)
            density = np.where(sub_wts > 0.0, density, -np.inf)
            best = np.argmax(density, axis=1)

        chosen_all[s:e] = sub_inds[row_arange, best]

    out[valid] = ref_umap[chosen_all]
    return out


def initialize_query_embedding(
    W: sparse.csr_matrix,
    ref_umap: FloatArray,
    *,
    init: BaseInitType = "kde_mode",
    sigma: float | None = None,
    kernel: KernelType = "cauchy",
    batch_size: int = 2048,
    max_init_neighbors: int = 256,
) -> FloatArray:
    """Compute initial 2D coordinates for query cells from a bipartite graph.

    Parameters
    ----------
    W : scipy.sparse.csr_matrix
        Bipartite weighted adjacency matrix of shape ``(n_query, n_ref)``.
    ref_umap : FloatArray
        Reference embedding of shape ``(n_ref, n_dims)``.
    init : {"kde_mode", "medoid", "top_neighbor", "weighted_mean"} | ArrayLike
        Initialization strategy or explicit ``(n_query, n_dims)`` coordinate array.
    sigma : float | None, default=None
        Bandwidth for ``"kde_mode"``. Estimated automatically if ``None``.
    kernel : {"cauchy", "gaussian", "umap", "l1"}, default="cauchy"
        Kernel family used by ``"kde_mode"``.
    batch_size : int, default=2048
        Maximum number of query cells processed per vectorized batch.
    max_init_neighbors : int, default=256
        Maximum neighbors per cell used in O(k^2) pairwise mode search.

    Returns
    -------
    FloatArray
        Initial coordinates of shape ``(n_query, n_dims)``.
    """
    _validate_kernel(kernel)
    if batch_size <= 0:
        raise ValueError(f"`batch_size` must be positive, got {batch_size}.")
    if max_init_neighbors <= 0:
        raise ValueError(
            f"`max_init_neighbors` must be positive, got {max_init_neighbors}."
        )

    n_query = W.shape[0]
    n_dims = ref_umap.shape[1]

    if not isinstance(init, str):
        arr = np.asarray(init, dtype=np.float64)
        if arr.shape != (n_query, n_dims):
            raise ValueError(
                f"Custom `init` array must have shape {(n_query, n_dims)}, "
                f"got {arr.shape}."
            )
        non_empty = np.diff(W.indptr) > 0
        if np.any(non_empty) and not np.all(np.isfinite(arr[non_empty])):
            raise ValueError(
                "Custom `init` array contains NaN or infinite values for query "
                "cells with positive-weight neighbors."
            )
        return arr.copy()

    if init == "weighted_mean":
        return linear_weighted_average(W, ref_umap)

    sigma_val = float(sigma) if sigma is not None else estimate_umap_scale(ref_umap, W)
    if sigma_val <= 0.0:
        raise ValueError(f"`sigma` must be positive, got {sigma_val}.")

    out: FloatArray = np.full((n_query, n_dims), np.nan, dtype=np.float64)
    for start, end in iter_adaptive_csr_batches(W, max_batch_rows=batch_size):
        inds, wts, valid = pack_csr_batch(W, start, end)
        out[start:end] = _init_batch(
            inds,
            wts,
            valid,
            ref_umap,
            init=init,
            sigma=sigma_val,
            kernel=kernel,
            max_init_neighbors=max_init_neighbors,
        )
    return out


def _normalize_weights_safe(eff: FloatArray, fallback_wts: FloatArray) -> FloatArray:
    """Row-normalize ``eff`` while guarding against zero or non-finite denominators."""
    denom = np.sum(eff, axis=1, keepdims=True)
    ok = np.isfinite(denom) & (denom > 0.0)
    normed = np.divide(eff, denom, out=np.zeros_like(eff), where=ok)
    if np.all(ok):
        return normed
    # Degenerate overflow/underflow row: fall back to normalized input weights
    fb_denom = np.sum(fallback_wts, axis=1, keepdims=True)
    fb_norm = np.divide(
        fallback_wts,
        fb_denom,
        out=np.zeros_like(fallback_wts),
        where=fb_denom > 0.0,
    )
    return np.where(ok, normed, fb_norm)


def _compute_smooth_irls_weights(
    wts: FloatArray,
    dist_sq: FloatArray,
    *,
    kernel: Literal["cauchy", "gaussian", "umap"],
    sigma: float,
    a: float,
    b: float,
) -> FloatArray:
    """Compute row-normalized non-linearly transformed weights for smooth kernels."""
    pos_mask = wts > 0.0

    if kernel == "cauchy":
        inv_sigma_sq = 1.0 / (sigma * sigma)
        eff = np.where(pos_mask, wts / (1.0 + dist_sq * inv_sigma_sq), 0.0)
        return _normalize_weights_safe(eff, wts)

    if kernel == "gaussian":
        # Log-sum-exp stabilization prevents 0/0 underflow when d >> sigma.
        inv_2sigma_sq = 0.5 / (sigma * sigma)
        safe_wts = np.where(pos_mask, wts, 1.0)
        log_eff = np.where(
            pos_mask,
            np.log(safe_wts) - dist_sq * inv_2sigma_sq,
            -np.inf,
        )
        row_max = np.max(log_eff, axis=1, keepdims=True)
        finite_max = np.isfinite(row_max)
        safe_max = np.where(finite_max, row_max, 0.0)
        shifted = np.where(pos_mask & finite_max, np.exp(log_eff - safe_max), 0.0)
        return _normalize_weights_safe(shifted, wts)

    # kernel == "umap": scale-invariant floor for b < 1, exact 0 floor for b >= 1
    eps_sq = (0.01 * sigma) ** 2 if b < 1.0 else 0.0
    d2_safe = dist_sq + eps_sq
    d2_b = np.power(d2_safe, b)
    denom_term = 1.0 + a * d2_b
    if b == 1.0:
        mult = 1.0 / denom_term
    else:
        mult = np.where(
            d2_safe > 0.0,
            np.power(np.where(d2_safe > 0.0, d2_safe, 1.0), b - 1.0) / denom_term,
            0.0,
        )
    eff = np.where(pos_mask, wts * mult, 0.0)
    return _normalize_weights_safe(eff, wts)


def _umap_attractive_loss(
    wts: FloatArray,
    dist_sq: FloatArray,
    a: float,
    b: float,
) -> FloatArray:
    """Evaluate per-row UMAP attractive loss ``sum_j w_ij * log(1 + a * d_ij^(2b))``."""
    pos_mask = wts > 0.0
    d2_b = np.where(pos_mask, np.power(np.maximum(dist_sq, 0.0), b), 0.0)
    return np.sum(np.where(pos_mask, wts * np.log1p(a * d2_b), 0.0), axis=1)


def _step_l1_vardi_zhang(
    y_curr: FloatArray,
    nbr_coords: FloatArray,
    wts: FloatArray,
    sigma: float,
) -> tuple[FloatArray, FloatArray]:
    """Perform one Vardi & Zhang (2000) modified Weiszfeld step for ``kernel='l1'``.

    Handles coinciding points (``y_curr == y_j``) via the exact subgradient
    optimality test ``||R(y)|| <= eta`` so iterates initialized on a reference
    neighbor escape cleanly whenever that neighbor is not the geometric median.
    """
    pos_mask = wts > 0.0
    diff = nbr_coords - y_curr[:, None, :]  # (m, k, D)
    dist = np.linalg.norm(diff, axis=2)  # (m, k)
    coincide_tol = 1e-10 * sigma

    at_pt = pos_mask & (dist <= coincide_tol)
    off_pt = pos_mask & (~at_pt)

    eta = np.sum(np.where(at_pt, wts, 0.0), axis=1)  # (m,)
    inv_d = np.where(off_pt, wts / np.where(off_pt, dist, 1.0), 0.0)  # (m, k)
    denom = np.sum(inv_d, axis=1)  # (m,)

    safe_denom = np.where(denom > 0.0, denom, 1.0)
    t_y = np.einsum("mk,mkd->md", inv_d, nbr_coords) / safe_denom[:, None]
    r_vec = np.einsum(
        "mk,mkd->md", inv_d, diff
    )  # sum_{j in S+} w_j (y_j - y) / ||y_j - y||
    r_norm = np.linalg.norm(r_vec, axis=1)

    has_off = denom > 0.0
    is_optimal_at_pt = (~has_off) | ((eta > 0.0) & (r_norm <= eta))

    gamma = np.where(
        (eta > 0.0) & (r_norm > eta),
        eta / np.where(r_norm > 0.0, r_norm, 1.0),
        0.0,
    )
    y_moved = (1.0 - gamma)[:, None] * t_y + gamma[:, None] * y_curr
    y_next: FloatArray = np.where(is_optimal_at_pt[:, None], y_curr, y_moved)

    # Effective weights consistent with optimality at y_curr / y_next
    at_w = np.where(at_pt, wts, 0.0)
    at_norm = _normalize_weights_safe(at_w, wts)
    off_norm = np.divide(
        inv_d,
        safe_denom[:, None],
        out=np.zeros_like(inv_d),
        where=has_off[:, None],
    )
    eff_w: FloatArray = np.where(
        is_optimal_at_pt[:, None],
        at_norm,
        (1.0 - gamma)[:, None] * off_norm + gamma[:, None] * at_norm,
    )
    return y_next, eff_w


def _step_umap_b_gt_1(
    y_curr: FloatArray,
    nbr_coords: FloatArray,
    wts: FloatArray,
    *,
    sigma: float,
    a: float,
    b: float,
) -> FloatArray:
    """Monotone damped fixed-point step for ``kernel='umap'`` when ``b > 1``.

    Because ``log(1 + a * u^b)`` is convex in ``u = d^2`` near 0 for ``b > 1``,
    undamped IRLS can oscillate. Moving along the descent direction
    ``p = y_irls - y_curr`` with vectorized backtracking guarantees monotonic
    decrease of the exact UMAP attractive loss.
    """
    diff = nbr_coords - y_curr[:, None, :]
    dist_sq = np.sum(diff * diff, axis=2)
    curr_loss = _umap_attractive_loss(wts, dist_sq, a, b)

    eff_w = _compute_smooth_irls_weights(
        wts, dist_sq, kernel="umap", sigma=sigma, a=a, b=b
    )
    y_target = np.einsum("mk,mkd->md", eff_w, nbr_coords)
    direction = y_target - y_curr

    y_best = y_curr.copy()
    improved = np.zeros(y_curr.shape[0], dtype=bool)
    step = 0.5
    for _ in range(8):
        rem = ~improved
        if not np.any(rem):
            break
        cand = y_curr[rem] + step * direction[rem]
        cand_diff = nbr_coords[rem] - cand[:, None, :]
        cand_d2 = np.sum(cand_diff * cand_diff, axis=2)
        cand_loss = _umap_attractive_loss(wts[rem], cand_d2, a, b)
        better = cand_loss < curr_loss[rem] - 1e-12
        if np.any(better):
            rem_idx = np.flatnonzero(rem)
            acc = rem_idx[better]
            y_best[acc] = cand[better]
            improved[acc] = True
        step *= 0.5

    return y_best


def _run_irls_core(
    W: sparse.csr_matrix,
    ref_coords: FloatArray,
    *,
    kernel: KernelType,
    sigma_val: float,
    a_val: float,
    b_val: float,
    init: BaseInitType,
    max_iter: int,
    tol: float,
    batch_size: int,
    max_init_neighbors: int,
    compute_effective_weights: bool,
) -> tuple[FloatArray, sparse.csr_matrix | None]:
    """Internal IRLS engine shared by ``project_umap_irls`` and ``project_umap_sgd``."""
    n_query, n_ref = W.shape
    tol_abs = tol * sigma_val

    y_init = initialize_query_embedding(
        W,
        ref_coords,
        init=init,
        sigma=sigma_val,
        kernel=kernel,
        batch_size=batch_size,
        max_init_neighbors=max_init_neighbors,
    )
    projected = y_init.copy()

    eff_data: FloatArray | None = (
        np.zeros(W.data.shape, dtype=np.float64) if compute_effective_weights else None
    )

    for start, end in iter_adaptive_csr_batches(W, max_batch_rows=batch_size):
        inds, wts, valid = pack_csr_batch(W, start, end)
        if inds.shape[1] == 0 or not np.any(valid):
            continue

        v_inds = inds[valid]
        v_wts = wts[valid]
        nbr_coords = ref_coords[v_inds]  # (m, k, D)
        proj_slice = projected[start:end]
        y_curr = proj_slice[valid].copy()  # (m, D)

        for _ in range(max_iter):
            if kernel == "l1":
                y_next, _ = _step_l1_vardi_zhang(y_curr, nbr_coords, v_wts, sigma_val)
            elif kernel == "umap" and b_val > 1.0:
                y_next = _step_umap_b_gt_1(
                    y_curr, nbr_coords, v_wts, sigma=sigma_val, a=a_val, b=b_val
                )
            else:
                diff = nbr_coords - y_curr[:, None, :]
                dist_sq = np.sum(diff * diff, axis=2)
                eff_w = _compute_smooth_irls_weights(
                    v_wts,
                    dist_sq,
                    kernel=kernel,
                    sigma=sigma_val,
                    a=a_val,
                    b=b_val,
                )
                y_next = np.einsum("mk,mkd->md", eff_w, nbr_coords)

            shifts = np.linalg.norm(y_next - y_curr, axis=1)
            finite_shift = np.isfinite(shifts)
            y_curr = np.where(finite_shift[:, None], y_next, y_curr)
            max_shift = (
                float(np.max(shifts[finite_shift])) if np.any(finite_shift) else 0.0
            )
            if max_shift <= tol_abs:
                break

        if eff_data is not None:
            if kernel == "l1":
                _, final_eff_w = _step_l1_vardi_zhang(
                    y_curr, nbr_coords, v_wts, sigma_val
                )
            else:
                diff = nbr_coords - y_curr[:, None, :]
                dist_sq = np.sum(diff * diff, axis=2)
                final_eff_w = _compute_smooth_irls_weights(
                    v_wts,
                    dist_sq,
                    kernel=kernel,
                    sigma=sigma_val,
                    a=a_val,
                    b=b_val,
                )
            s_nnz = int(W.indptr[start])
            e_nnz = int(W.indptr[end])
            # W has no explicit zeros, so v_wts > 0 matches W's CSR nonzeros in order
            eff_data[s_nnz:e_nnz] = final_eff_w[v_wts > 0.0]

        proj_slice[valid] = y_curr

    # Enforce NaN on zero-degree query cells (even when custom init was passed)
    empty_rows = np.diff(W.indptr) == 0
    if np.any(empty_rows):
        projected[empty_rows] = np.nan

    if eff_data is None:
        return projected, None

    eff_matrix = sparse.csr_matrix(
        (eff_data, W.indices.copy(), W.indptr.copy()),
        shape=(n_query, n_ref),
    )
    return projected, eff_matrix


@overload
def project_umap_irls(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    kernel: KernelType = "cauchy",
    sigma: float | None = None,
    sigma_mult: float = 2.0,
    a: float | None = None,
    b: float | None = None,
    init: IRLSInitType = "kde_mode",
    init_obsm_key: str | None = None,
    max_iter: int = 25,
    tol: float = 1e-4,
    weight_power: float = 1.0,
    batch_size: int = 2048,
    max_init_neighbors: int = 256,
    obsm_key: str = "X_umap",
    matrix_attr: str | None = None,
    key_added: str | None = None,
    return_details: Literal[False] = False,
    random_state: int | None = 0,
) -> FloatArray: ...


@overload
def project_umap_irls(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    kernel: KernelType = "cauchy",
    sigma: float | None = None,
    sigma_mult: float = 2.0,
    a: float | None = None,
    b: float | None = None,
    init: IRLSInitType = "kde_mode",
    init_obsm_key: str | None = None,
    max_iter: int = 25,
    tol: float = 1e-4,
    weight_power: float = 1.0,
    batch_size: int = 2048,
    max_init_neighbors: int = 256,
    obsm_key: str = "X_umap",
    matrix_attr: str | None = None,
    key_added: str | None = None,
    return_details: Literal[True],
    random_state: int | None = 0,
) -> ProjectionResult: ...


def project_umap_irls(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    kernel: KernelType = "cauchy",
    sigma: float | None = None,
    sigma_mult: float = 2.0,
    a: float | None = None,
    b: float | None = None,
    init: IRLSInitType = "kde_mode",
    init_obsm_key: str | None = None,
    max_iter: int = 25,
    tol: float = 1e-4,
    weight_power: float = 1.0,
    batch_size: int = 2048,
    max_init_neighbors: int = 256,
    obsm_key: str = "X_umap",
    matrix_attr: str | None = None,
    key_added: str | None = None,
    return_details: bool = False,
    random_state: int | None = 0,
) -> FloatArray | ProjectionResult:
    """Project query cells onto a reference UMAP via 2D-aware IRLS (Option 2).

    Minimizes a robust redescending objective (Cauchy / t-UMAP, Gaussian Mean-Shift,
    UMAP attractive energy, or L1 geometric median) over each query cell's reference
    neighbors in 2D UMAP space. Unlike linear weighted averaging, distant 2D outlier
    neighbors have their effective weights smoothly driven toward zero.

    Parameters
    ----------
    source : MatrixLike | CellMapperLike
        A ``(n_query, n_ref)`` bipartite weighted adjacency matrix (or optionally a
        fitted ``CellMapper``-like object).
    ref_umap : ArrayLike | AnnDataLike | None, default=None
        Reference UMAP coordinates of shape ``(n_ref, n_dims)``, or a reference
        ``AnnData`` object (reads ``.obsm[obsm_key]``). Alternative to ``ref_adata``.
    ref_adata : AnnDataLike | None, default=None
        Reference ``AnnData`` object containing ``.obsm[obsm_key]``.
    query_adata : AnnDataLike | None, default=None
        Query ``AnnData`` object. Used for validating ``n_obs``, reading initial
        coordinates when ``init="query_obsm"`` or ``init_obsm_key`` is set, and
        storing results in ``query_adata.obsm[key_added]``.
    kernel : {"cauchy", "gaussian", "umap", "l1"}, default="cauchy"
        Robust kernel defining the 2D-aware weight transformation.
    sigma : float | None, default=None
        2D spatial bandwidth. If ``None``, automatically calibrated via
        :func:`estimate_umap_scale`.
    sigma_mult : float, default=2.0
        Multiplier applied to the auto-estimated local scale when ``sigma is None``.
    a, b : float | None, default=None
        Curve parameters for ``kernel="umap"``. If omitted, ``b=0.9`` and
        ``a = 1.0 / (sigma ** (2 * b))``.
    init : str | ArrayLike, default="kde_mode"
        One of ``{"kde_mode", "medoid", "top_neighbor", "weighted_mean",
        "query_obsm"}`` or a custom ``(n_query, n_dims)`` array.
    init_obsm_key : str | None, default=None
        Key in ``query_adata.obsm`` containing initial query coordinates.
    max_iter : int, default=25
        Maximum number of IRLS iterations per batch.
    tol : float, default=1e-4
        Convergence tolerance on maximum coordinate step (scaled by ``sigma``).
    weight_power : float, default=1.0
        Optional exponent applied to input bipartite weights before IRLS.
    batch_size : int, default=2048
        Maximum query batch size for vectorized NumPy execution.
    max_init_neighbors : int, default=256
        Neighbor cap for O(k^2) pairwise density evaluation during initialization.
    obsm_key : str, default="X_umap"
        Key in ``ref_adata.obsm`` (and default key in ``query_adata.obsm`` when
        ``init="query_obsm"``).
    matrix_attr : str | None, default=None
        Explicit attribute name when extracting the matrix from a wrapper object.
    key_added : str | None, default=None
        If provided, writes projected coordinates to ``query_adata.obsm[key_added]``.
    return_details : bool, default=False
        If ``True``, return a :class:`ProjectionResult` including the final
        2D-reweighted sparse matrix ``effective_weights`` and per-cell diagnostics.
    random_state : int | None, default=0
        Random seed used during subsampled scale estimation.

    Returns
    -------
    FloatArray | ProjectionResult
        Projected query coordinates of shape ``(n_query, n_dims)``, or a
        :class:`ProjectionResult` when ``return_details=True``.
    """
    valid_kernel = _validate_kernel(kernel)
    if max_iter < 0:
        raise ValueError(f"`max_iter` must be non-negative, got {max_iter}.")
    if tol < 0.0:
        raise ValueError(f"`tol` must be non-negative, got {tol}.")
    if batch_size <= 0:
        raise ValueError(f"`batch_size` must be positive, got {batch_size}.")
    if max_init_neighbors <= 0:
        raise ValueError(
            f"`max_init_neighbors` must be positive, got {max_init_neighbors}."
        )
    if sigma is not None and sigma <= 0.0:
        raise ValueError(f"`sigma` must be positive, got {sigma}.")
    if a is not None and a <= 0.0:
        raise ValueError(f"`a` must be positive, got {a}.")
    if b is not None and b <= 0.0:
        raise ValueError(f"`b` must be positive, got {b}.")

    W, ref_coords, resolved_query_adata = extract_bipartite_inputs(
        source,
        ref_umap,
        ref_adata=ref_adata,
        query_adata=query_adata,
        obsm_key=obsm_key,
        matrix_attr=matrix_attr,
        weight_power=weight_power,
    )
    validate_query_adata_for_write(resolved_query_adata, key_added)

    sigma_val = (
        float(sigma)
        if sigma is not None
        else estimate_umap_scale(
            ref_coords,
            W,
            sigma_mult=sigma_mult,
            random_state=random_state,
        )
    )

    b_val = 0.9 if b is None else float(b)
    a_val = (1.0 / (sigma_val ** (2.0 * b_val))) if a is None else float(a)

    init_resolved: BaseInitType = resolve_query_obsm_init(
        init,
        default_init="kde_mode",
        init_obsm_key=init_obsm_key,
        query_adata=resolved_query_adata,
        obsm_key=obsm_key,
    )

    projected, eff_matrix = _run_irls_core(
        W,
        ref_coords,
        kernel=valid_kernel,
        sigma_val=sigma_val,
        a_val=a_val,
        b_val=b_val,
        init=init_resolved,
        max_iter=max_iter,
        tol=tol,
        batch_size=batch_size,
        max_init_neighbors=max_init_neighbors,
        compute_effective_weights=return_details,
    )

    if key_added is not None:
        store_in_query_adata(resolved_query_adata, projected, key_added)

    if not return_details:
        return projected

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
            "kernel": valid_kernel,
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
