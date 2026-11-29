"""2D-geometry-aware non-linear reweighting (Cauchy / Mean-Shift / UMAP / L1 IRLS)."""

from __future__ import annotations

import time
from typing import Literal, cast, overload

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
    MatrixLike,
    RefInputLike,
    SeedLike,
    SourceLike,
)
from .io import (
    ProjectionResult,
    _as_canonical_csr,
    _validate_ref_coords,
    compute_projection_diagnostics,
    estimate_umap_scale,
    extract_bipartite_inputs,
    iter_adaptive_csr_batches,
    linear_weighted_average,
    log_progress,
    mask_empty_rows_nan,
    pack_csr_batch,
    require_non_negative,
    require_non_negative_int,
    require_positive,
    require_positive_int,
    resolve_query_obsm_init,
    store_in_query_adata,
    validate_query_adata_for_write,
)

_VALID_KERNELS: frozenset[str] = frozenset({"cauchy", "gaussian", "umap", "l1"})
_VALID_BASE_INITS: frozenset[str] = frozenset(
    {"kde_mode", "medoid", "top_neighbor", "weighted_mean"}
)
_MAX_PAIRWISE_ELEMENTS = 4_000_000
_UMAP_SMOOTH_REL = 0.01
_BACKTRACK_MAX_HALVINGS = 8
_BACKTRACK_IMPROVE_TOL = 1e-12


def _validate_kernel(kernel: str) -> KernelType:
    if kernel not in _VALID_KERNELS:
        raise ValueError(
            f"Unknown kernel='{kernel}'. Expected one of 'cauchy', 'gaussian', "
            "'umap', 'l1'."
        )
    return cast(KernelType, kernel)


def _validate_base_init_str(init: str, *, allowed_extra: tuple[str, ...] = ()) -> None:
    allowed = _VALID_BASE_INITS | set(allowed_extra)
    if init not in allowed:
        opts = ", ".join(sorted(f"'{k}'" for k in allowed))
        raise ValueError(
            f"Unknown init='{init}'. Expected one of {opts}, or an array-like."
        )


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
    """Compute pairwise squared distances ``(m, k, k)`` without a 4D array.

    Mean-centering each neighborhood before forming ``||x||^2 + ||y||^2 - 2 x.y``
    prevents catastrophic cancellation when UMAP coordinates carry large offsets.
    """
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
    ref_coords: FloatArray,
    *,
    init: str,
    sigma: float | None,
    kernel: KernelType,
    max_init_neighbors: int = 256,
) -> FloatArray:
    """Initialize projected coordinates for a packed batch of query cells."""
    batch_size = inds.shape[0]
    n_dims = ref_coords.shape[1]
    out: FloatArray = np.full((batch_size, n_dims), np.nan, dtype=np.float64)

    if inds.shape[1] == 0 or not np.any(valid):
        return out

    v_inds = inds[valid]
    v_wts = wts[valid]

    if init == "top_neighbor":
        best = np.argmax(v_wts, axis=1)
        chosen = v_inds[np.arange(v_inds.shape[0]), best]
        out[valid] = ref_coords[chosen]
        return out

    # Cap k and sub-chunk so m * k^2 stays bounded in memory (~130 MB peak at k=256)
    capped_inds, capped_wts = _select_top_k_per_row(v_inds, v_wts, max_init_neighbors)
    m, k = capped_inds.shape
    sub_batch = max(1, _MAX_PAIRWISE_ELEMENTS // max(k * k, 1))
    chosen_all = np.empty(m, dtype=np.int64)
    inv_sigma_sq = (1.0 / (sigma * sigma)) if sigma is not None else 1.0

    for s in range(0, m, sub_batch):
        e = min(s + sub_batch, m)
        sub_inds = capped_inds[s:e]
        sub_wts = capped_wts[s:e]
        coords = ref_coords[sub_inds]  # (sub_m, k, D)
        dist_sq = _pairwise_dist_sq_batched(coords)  # (sub_m, k, k)
        row_arange = np.arange(e - s)

        if init == "medoid":
            dist = np.sqrt(dist_sq)
            cost = np.einsum("mjk,mk->mj", dist, sub_wts)
            cost = np.where(sub_wts > 0.0, cost, np.inf)
            best = np.argmin(cost, axis=1)
        else:
            # init == "kde_mode": pick neighbor with highest weighted 2D kernel density
            if kernel == "gaussian":
                K = np.exp(-0.5 * dist_sq * inv_sigma_sq)
            else:
                K = 1.0 / (1.0 + dist_sq * inv_sigma_sq)
            density = np.einsum("mjk,mk->mj", K, sub_wts)
            density = np.where(sub_wts > 0.0, density, -np.inf)
            best = np.argmax(density, axis=1)

        chosen_all[s:e] = sub_inds[row_arange, best]

    out[valid] = ref_coords[chosen_all]
    return out


def initialize_query_embedding(
    W: MatrixLike,
    ref_umap: FloatArray,
    *,
    init: BaseInitType = "kde_mode",
    sigma: float | None = None,
    kernel: KernelType = "cauchy",
    batch_size: int = 2048,
    max_init_neighbors: int = 256,
    random_state: SeedLike = 0,
) -> FloatArray:
    """Compute initial embedding coordinates for query cells from a bipartite graph.

    Parameters
    ----------
    W : MatrixLike
        Bipartite weighted adjacency matrix of shape ``(n_query, n_ref)``.
    ref_umap : FloatArray
        Reference embedding of shape ``(n_ref, n_dims)``.
    init : {"kde_mode", "medoid", "top_neighbor", "weighted_mean"} | CoordsLike
        Initialization strategy or explicit ``(n_query, n_dims)`` coordinate array.
    sigma : float | None, default=None
        Bandwidth for ``"kde_mode"``. Estimated automatically only when needed.
    kernel : {"cauchy", "gaussian", "umap", "l1"}, default="cauchy"
        Kernel family used by ``"kde_mode"``.
    batch_size : int, default=2048
        Maximum number of query cells processed per vectorized batch.
    max_init_neighbors : int, default=256
        Maximum neighbors per cell used in O(k^2) pairwise mode search.
    random_state : int | np.random.Generator | None, default=0
        Seed used if ``sigma`` is estimated automatically for ``"kde_mode"``.

    Returns
    -------
    FloatArray
        Initial coordinates of shape ``(n_query, n_dims)`` with ``NaN`` on
        zero-degree rows.
    """
    valid_kernel = _validate_kernel(kernel)
    batch_cap = require_positive_int("batch_size", batch_size)
    nbr_cap = require_positive_int("max_init_neighbors", max_init_neighbors)
    if sigma is not None:
        require_positive("sigma", sigma)

    ref_coords = _validate_ref_coords(ref_umap)
    W_csr = _as_canonical_csr(W, n_ref=ref_coords.shape[0])
    n_query = W_csr.shape[0]
    n_dims = ref_coords.shape[1]

    if not isinstance(init, str):
        arr = np.asarray(init, dtype=np.float64)
        if arr.shape != (n_query, n_dims):
            raise ValueError(
                f"Custom `init` array must have shape {(n_query, n_dims)}, "
                f"got {arr.shape}."
            )
        non_empty = np.diff(W_csr.indptr) > 0
        if np.any(non_empty) and not np.all(np.isfinite(arr[non_empty])):
            raise ValueError(
                "Custom `init` array contains NaN or infinite values for query "
                "cells with positive-weight neighbors."
            )
        out = arr.copy()
        mask_empty_rows_nan(W_csr, out)
        return out

    _validate_base_init_str(init)

    if init == "weighted_mean":
        return linear_weighted_average(W_csr, ref_coords)

    # Only estimate sigma when init == "kde_mode" (medoid/top_neighbor don't use it)
    sigma_val: float | None = None
    if init == "kde_mode":
        sigma_val = (
            float(sigma)
            if sigma is not None
            else estimate_umap_scale(ref_coords, W_csr, random_state=random_state)
        )

    out = np.full((n_query, n_dims), np.nan, dtype=np.float64)
    for start, end in iter_adaptive_csr_batches(W_csr, max_batch_rows=batch_cap):
        inds, wts, valid = pack_csr_batch(W_csr, start, end)
        out[start:end] = _init_batch(
            inds,
            wts,
            valid,
            ref_coords,
            init=init,
            sigma=sigma_val,
            kernel=valid_kernel,
            max_init_neighbors=nbr_cap,
        )
    return out


def _normalize_weights_safe(eff: FloatArray, fallback_wts: FloatArray) -> FloatArray:
    """Row-normalize ``eff`` while guarding against zero or non-finite denominators."""
    denom = np.sum(eff, axis=1, keepdims=True)
    ok = np.isfinite(denom) & (denom > 0.0)
    normed = np.divide(eff, denom, out=np.zeros_like(eff), where=ok)
    if np.all(ok):
        return normed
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
    """Compute row-normalized IRLS weights for smooth redescending kernels."""
    pos_mask = wts > 0.0

    if kernel == "cauchy":
        # Minimizes sum_j w_j * log(1 + d_j^2 / sigma^2)  [t-UMAP attractive loss]
        inv_sigma_sq = 1.0 / (sigma * sigma)
        eff = np.where(pos_mask, wts / (1.0 + dist_sq * inv_sigma_sq), 0.0)
        return _normalize_weights_safe(eff, wts)

    if kernel == "gaussian":
        # Weighted Mean-Shift with log-sum-exp stabilization against d >> sigma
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

    # kernel == "umap": minimizes sum_j w_j * log(1 + a * d_j^(2b));
    # IRLS weight ~ d^(2(b-1)) / (1 + a * d^(2b)). For b < 1, add a scale-invariant
    # floor (0.01 * sigma)^2 to avoid the d^(2(b-1)) singularity at d = 0.
    smooth_sq = (_UMAP_SMOOTH_REL * sigma) ** 2 if b < 1.0 else 0.0
    d2_safe = dist_sq + smooth_sq
    denom_term = 1.0 + a * np.power(d2_safe, b)
    if b == 1.0:
        mult = 1.0 / denom_term
    else:
        pos_d2 = d2_safe > 0.0
        safe_base = np.where(pos_d2, d2_safe, 1.0)
        mult = np.where(pos_d2, np.power(safe_base, b - 1.0) / denom_term, 0.0)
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

    Partitions neighbors into coinciding points ``S0`` (total weight ``eta``) and
    non-coinciding points ``S+``. Standard Weiszfeld gives ``t_y = T(y)`` and
    subgradient ``R(y) = sum_{S+} w_j (y_j - y) / ||y_j - y||``.
    If ``||R(y)|| <= eta``, ``y`` is the exact global geometric median; otherwise
    ``gamma = eta / ||R(y)||`` (Vardi & Zhang 2000 Eq. 2.6) shrinks the step so
    ``y_next = (1 - gamma) * T(y) + gamma * y`` provably decreases the L1 loss.
    """
    pos_mask = wts > 0.0
    diff = nbr_coords - y_curr[:, None, :]  # (m, k, D)
    dist = np.linalg.norm(diff, axis=2)  # (m, k)
    coincide_tol = 1e-10 * sigma

    at_pt = pos_mask & (dist <= coincide_tol)
    off_pt = pos_mask & (~at_pt)

    eta = np.sum(np.where(at_pt, wts, 0.0), axis=1)
    inv_d = np.where(off_pt, wts / np.where(off_pt, dist, 1.0), 0.0)
    denom = np.sum(inv_d, axis=1)

    safe_denom = np.where(denom > 0.0, denom, 1.0)
    t_y = np.einsum("mk,mkd->md", inv_d, nbr_coords) / safe_denom[:, None]
    r_vec = np.einsum("mk,mkd->md", inv_d, diff)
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

    # Effective weights satisfy y_next = sum_j eff_w_j * y_j
    at_norm = _normalize_weights_safe(np.where(at_pt, wts, 0.0), wts)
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
    undamped IRLS can oscillate on symmetric configurations. Trying ``step = 1.0``
    first and halving along the descent direction ``y_irls - y_curr`` guarantees
    monotonic decrease of the exact UMAP attractive loss without sacrificing speed.
    """
    diff = nbr_coords - y_curr[:, None, :]
    dist_sq = np.sum(diff * diff, axis=2)
    curr_loss = _umap_attractive_loss(wts, dist_sq, a, b)

    eff_w = _compute_smooth_irls_weights(
        wts, dist_sq, kernel="umap", sigma=sigma, a=a, b=b
    )
    direction = np.einsum("mk,mkd->md", eff_w, nbr_coords) - y_curr

    y_best = y_curr.copy()
    improved = np.zeros(y_curr.shape[0], dtype=bool)
    step = 1.0
    for _ in range(_BACKTRACK_MAX_HALVINGS):
        active = ~improved
        if not np.any(active):
            break
        cand = y_curr[active] + step * direction[active]
        cand_diff = nbr_coords[active] - cand[:, None, :]
        cand_d2 = np.sum(cand_diff * cand_diff, axis=2)
        cand_loss = _umap_attractive_loss(wts[active], cand_d2, a, b)
        # Relative tolerance preserves invariance to global weight scaling
        accepted = cand_loss < curr_loss[active] * (1.0 - _BACKTRACK_IMPROVE_TOL)
        if np.any(accepted):
            active_idx = np.flatnonzero(active)
            acc_idx = active_idx[accepted]
            y_best[acc_idx] = cand[accepted]
            improved[acc_idx] = True
        step *= 0.5

    return y_best


def _compute_final_eff_weights(
    y_curr: FloatArray,
    nbr_coords: FloatArray,
    wts: FloatArray,
    *,
    kernel: KernelType,
    sigma: float,
    a: float,
    b: float,
) -> FloatArray:
    """Compute final normalized neighbor weights at converged coordinates ``y_curr``."""
    if kernel == "l1":
        _, eff_w = _step_l1_vardi_zhang(y_curr, nbr_coords, wts, sigma)
        return eff_w
    diff = nbr_coords - y_curr[:, None, :]
    dist_sq = np.sum(diff * diff, axis=2)
    return _compute_smooth_irls_weights(
        wts, dist_sq, kernel=kernel, sigma=sigma, a=a, b=b
    )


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
    random_state: SeedLike = 0,
    verbose: bool = False,
    start_time: float | None = None,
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
        random_state=random_state,
    )
    log_progress(
        f"Initialized {n_query:,} query coordinates",
        verbose=verbose,
        start_time=start_time,
    )
    projected = y_init.copy()

    eff_data: FloatArray | None = (
        np.zeros(W.data.shape, dtype=np.float64) if compute_effective_weights else None
    )

    batches = list(iter_adaptive_csr_batches(W, max_batch_rows=batch_size))
    n_batches = len(batches)
    log_every = max(1, n_batches // 5) if n_batches > 1 else 1

    for batch_idx, (start, end) in enumerate(batches, start=1):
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
                eff_w = _compute_final_eff_weights(
                    y_curr,
                    nbr_coords,
                    v_wts,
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
            final_eff_w = _compute_final_eff_weights(
                y_curr,
                nbr_coords,
                v_wts,
                kernel=kernel,
                sigma=sigma_val,
                a=a_val,
                b=b_val,
            )
            s_nnz = int(W.indptr[start])
            e_nnz = int(W.indptr[end])
            # W has eliminated all zeros after weight_power, so v_wts > 0 matches W.data
            eff_data[s_nnz:e_nnz] = final_eff_w[v_wts > 0.0]

        proj_slice[valid] = y_curr

        if (
            verbose
            and n_batches > 1
            and (batch_idx % log_every == 0 or batch_idx == n_batches)
        ):
            pct = 100.0 * end / max(n_query, 1)
            log_progress(
                f"  IRLS batch {batch_idx}/{n_batches} "
                f"({end:,}/{n_query:,} cells, {pct:.1f}%)",
                verbose=True,
                start_time=start_time,
            )

    mask_empty_rows_nan(W, projected)

    if eff_data is None:
        return projected, None

    eff_matrix = sparse.csr_matrix(
        (eff_data, W.indices.copy(), W.indptr.copy()),
        shape=(n_query, n_ref),
    )
    eff_matrix.eliminate_zeros()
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
    random_state: SeedLike = 0,
    verbose: bool = False,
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
    random_state: SeedLike = 0,
    verbose: bool = False,
) -> ProjectionResult: ...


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
    return_details: bool = ...,
    random_state: SeedLike = 0,
    verbose: bool = False,
) -> FloatArray | ProjectionResult: ...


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
    random_state: SeedLike = 0,
    verbose: bool = False,
) -> FloatArray | ProjectionResult:
    """Project query cells onto a reference UMAP via 2D-aware IRLS.

    Minimizes a robust redescending objective (Cauchy / t-UMAP, Gaussian Mean-Shift,
    UMAP attractive energy, or L1 geometric median) over each query cell's reference
    neighbors in embedding space. Unlike linear weighted averaging, distant 2D
    outlier neighbors have their effective weights smoothly driven toward zero.

    Parameters
    ----------
    source : MatrixLike | CellMapperLike
        A ``(n_query, n_ref)`` bipartite weighted adjacency matrix (or optionally a
        fitted ``CellMapper``-like object).
    ref_umap : CoordsLike | AnnDataLike | None, default=None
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
    init : str | CoordsLike, default="kde_mode"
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
        If provided, writes a copy of projected coordinates to
        ``query_adata.obsm[key_added]``.
    return_details : bool, default=False
        If ``True``, return a :class:`ProjectionResult` including the final
        2D-reweighted sparse matrix ``effective_weights`` and per-cell diagnostics.
    random_state : int | np.random.Generator | None, default=0
        Random seed or Generator used during subsampled scale estimation.
    verbose : bool, default=False
        If ``True``, print timestamped progress messages to stdout.

    Returns
    -------
    FloatArray | ProjectionResult
        Projected query coordinates of shape ``(n_query, n_dims)``, or a
        :class:`ProjectionResult` when ``return_details=True``.
    """
    t0 = time.perf_counter()
    valid_kernel = _validate_kernel(kernel)
    if isinstance(init, str):
        _validate_base_init_str(init, allowed_extra=("query_obsm",))
    max_it = require_non_negative_int("max_iter", max_iter)
    tol_val = require_non_negative("tol", tol)
    batch_cap = require_positive_int("batch_size", batch_size)
    nbr_cap = require_positive_int("max_init_neighbors", max_init_neighbors)
    mult_val = require_positive("sigma_mult", sigma_mult)
    sigma_opt = require_positive("sigma", sigma) if sigma is not None else None
    a_opt = require_positive("a", a) if a is not None else None
    b_opt = require_positive("b", b) if b is not None else None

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

    init_resolved, init_label = resolve_query_obsm_init(
        init,
        default_init="kde_mode",
        init_obsm_key=init_obsm_key,
        query_adata=resolved_query_adata,
        obsm_key=obsm_key,
    )

    log_progress(
        f"Starting project_umap_irls (kernel='{valid_kernel}', init='{init_label}', "
        f"n_query={W.shape[0]:,}, n_ref={ref_coords.shape[0]:,}, nnz={W.nnz:,})",
        verbose=verbose,
        start_time=t0,
    )

    sigma_val = (
        sigma_opt
        if sigma_opt is not None
        else estimate_umap_scale(
            ref_coords,
            W,
            sigma_mult=mult_val,
            random_state=random_state,
        )
    )
    sigma_src = "user-supplied" if sigma_opt is not None else "auto-estimated"
    log_progress(
        f"Using sigma={sigma_val:.4g} ({sigma_src})",
        verbose=verbose,
        start_time=t0,
    )

    b_val = 0.9 if b_opt is None else b_opt
    if a_opt is not None:
        a_val = a_opt
    elif valid_kernel == "umap":
        a_val = 1.0 / (sigma_val ** (2.0 * b_val))
    else:
        a_val = 1.0

    projected, eff_matrix = _run_irls_core(
        W,
        ref_coords,
        kernel=valid_kernel,
        sigma_val=sigma_val,
        a_val=a_val,
        b_val=b_val,
        init=init_resolved,
        max_iter=max_it,
        tol=tol_val,
        batch_size=batch_cap,
        max_init_neighbors=nbr_cap,
        compute_effective_weights=return_details,
        random_state=random_state,
        verbose=verbose,
        start_time=t0,
    )

    if key_added is not None:
        store_in_query_adata(resolved_query_adata, projected, key_added)

    if not return_details:
        log_progress("Finished project_umap_irls", verbose=verbose, start_time=t0)
        return projected

    log_progress("Computing projection diagnostics", verbose=verbose, start_time=t0)
    diagnostics = compute_projection_diagnostics(
        W,
        ref_coords,
        projected,
        sigma=sigma_val,
        effective_weights=eff_matrix,
        batch_size=batch_cap,
    )
    log_progress("Finished project_umap_irls", verbose=verbose, start_time=t0)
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
            "init": init_label,
            "max_iter": max_it,
            "tol": tol_val,
            "weight_power": weight_power,
        },
        diagnostics=diagnostics,
    )
