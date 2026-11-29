"""Direct bipartite UMAP SGD layout optimization (uwot / umap-learn style)."""

from __future__ import annotations

import functools
import inspect
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast, overload

import numpy as np
from scipy import sparse
from scipy.optimize import curve_fit

from ._types import (
    AnnDataLike,
    BackendType,
    BaseInitType,
    FloatArray,
    IntArray,
    KernelType,
    RefInputLike,
    SeedLike,
    SGDInitType,
    SourceLike,
    WeightNormType,
)
from .io import (
    ProjectionResult,
    compute_projection_diagnostics,
    estimate_umap_scale,
    extract_bipartite_inputs,
    iter_adaptive_csr_batches,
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
from .irls import (
    _run_irls_core,
    _validate_base_init_str,
    _validate_kernel,
    initialize_query_embedding,
)

_DEFAULT_UMAP_B = 0.9
_SGD_INIT_IRLS_MAX_ITER = 10
_DEFAULT_SIGMA_MULT = 2.0
_UMAP_REPULSION_EPS = 0.001  # umap-learn repulsion denominator stabilizer
_SCALE_WARN_LOW = 0.05
_SCALE_WARN_HIGH = 20.0

_NumbaKernelFn = Callable[
    [
        FloatArray,
        FloatArray,
        IntArray,
        IntArray,
        FloatArray,
        int,
        float,
        float,
        float,
        float,
        float,
        float,
        int,
    ],
    FloatArray,
]


@dataclass(frozen=True, slots=True)
class _SGDParams:
    """Validated internal bundle of bipartite SGD optimization hyperparameters."""

    n_epochs: int
    a: float
    b: float
    gamma: float
    learning_rate: float
    negative_sample_rate: float
    clip_value: float
    normalize_schedule: bool
    batch_size: int
    random_state: SeedLike
    verbose: bool = False
    start_time: float | None = None

    def __post_init__(self) -> None:
        require_non_negative_int("n_epochs", self.n_epochs)
        require_positive("a", self.a)
        require_positive("b", self.b)
        require_non_negative("repulsion_strength", self.gamma)
        require_non_negative("learning_rate", self.learning_rate)
        require_positive("negative_sample_rate", self.negative_sample_rate)
        require_positive("clip_value", self.clip_value)
        require_positive_int("batch_size", self.batch_size)


@functools.lru_cache(maxsize=64)
def _fit_ab_cached(spread: float, min_dist: float) -> tuple[float, float]:
    def curve(x: FloatArray, a: float, b: float) -> FloatArray:
        return 1.0 / (1.0 + a * np.power(x, 2.0 * b))

    xv: FloatArray = np.linspace(0.0, spread * 3.0, 300, dtype=np.float64)
    yv: FloatArray = np.zeros(xv.shape, dtype=np.float64)
    yv[xv < min_dist] = 1.0
    yv[xv >= min_dist] = np.exp(-(xv[xv >= min_dist] - min_dist) / spread)
    params, _ = curve_fit(curve, xv, yv, p0=(1.0, 1.0), bounds=(0.0, np.inf))
    return float(params[0]), float(params[1])


def find_ab_params(spread: float = 1.0, min_dist: float = 0.1) -> tuple[float, float]:
    """Fit UMAP curve parameters ``(a, b)`` for ``q(d) = 1 / (1 + a * d^(2b))``.

    Matches the curve-fitting procedure used in ``umap-learn`` and ``uwot``.
    Common defaults:
    - ``umap-learn`` / ``uwot``: ``spread=1.0, min_dist=0.1`` -> ``(a≈1.577, b≈0.895)``
    - ``scanpy.tl.umap``: ``spread=1.0, min_dist=0.5`` -> ``(a≈0.583, b≈1.334)``

    Parameters
    ----------
    spread : float, default=1.0
        Effective scale of embedded points.
    min_dist : float, default=0.1
        Minimum distance between embedded points (``0 <= min_dist < 3 * spread``).

    Returns
    -------
    tuple[float, float]
        Fitted ``(a, b)`` curve parameters.
    """
    sp = require_positive("spread", spread)
    md = require_non_negative("min_dist", min_dist)
    if md >= 3.0 * sp:
        raise ValueError(
            f"`min_dist` ({md}) must be strictly smaller than 3 * spread ({3.0 * sp})."
        )
    return _fit_ab_cached(sp, md)


def make_epochs_per_sample(
    weights: FloatArray,
    n_epochs: int,
    *,
    normalize: bool = True,
    max_weight: float | None = None,
) -> FloatArray:
    """Convert positive edge weights into UMAP's ``epochs_per_sample`` schedule.

    Edges with ``n_samples = n_epochs * scaled_weight < 1.0`` would fire fewer
    than once over ``n_epochs`` (including subnormal underflows) and are marked
    inactive with ``-1.0``.

    Parameters
    ----------
    weights : FloatArray
        Non-negative edge weights.
    n_epochs : int
        Total number of optimization epochs.
    normalize : bool, default=True
        If ``True``, scales weights by ``max_weight`` (or ``max(weights)``) so the
        strongest edge fires once per epoch. If ``False``, treats weights as already
        in ``(0, 1]`` (clamped at ``1.0``) without rescaling by the global maximum.
    max_weight : float | None, default=None
        Optional global maximum weight used when computing schedules batch by batch.

    Returns
    -------
    FloatArray
        Per-edge ``epochs_per_sample`` array with ``-1.0`` marking inactive edges.
    """
    n_ep = require_non_negative_int("n_epochs", n_epochs)
    result: FloatArray = np.full(weights.shape, -1.0, dtype=np.float64)
    if weights.size == 0 or n_ep == 0:
        return result

    if normalize:
        max_w = float(np.max(weights)) if max_weight is None else float(max_weight)
        if not np.isfinite(max_w) or max_w <= 0.0:
            return result
        scaled = weights / max_w
    else:
        scaled = np.minimum(weights, 1.0)

    n_samples = float(n_ep) * scaled
    is_active = n_samples >= 1.0
    result[is_active] = float(n_ep) / n_samples[is_active]
    return result


def _normalize_bipartite_weights(
    W: sparse.csr_matrix,
    weight_norm: WeightNormType,
) -> tuple[sparse.csr_matrix, bool]:
    """Normalize bipartite weights and return ``(W_norm, should_global_normalize)``."""
    W_out = W.copy()
    if W_out.nnz == 0:
        return W_out, False

    if weight_norm == "none":
        return W_out, False

    if weight_norm == "row_max":
        row_max = np.asarray(W_out.max(axis=1).toarray(), dtype=np.float64).ravel()
        inv = np.zeros_like(row_max)
        pos = row_max > 0.0
        inv[pos] = 1.0 / row_max[pos]
        W_out = (sparse.diags(inv) @ W_out).tocsr()
        return W_out, True

    if weight_norm == "global_max":
        max_w = float(W_out.data.max())
        if max_w > 0.0:
            W_out.data = W_out.data / max_w
        return W_out, True

    raise ValueError(
        f"Unknown weight_norm='{weight_norm}'. "
        "Expected 'row_max', 'global_max', or 'none'."
    )


def _count_active_edges(
    W: sparse.csr_matrix,
    n_epochs: int,
    *,
    normalize_schedule: bool,
) -> int:
    """Count how many edges in ``W`` will fire at least once over ``n_epochs``."""
    if W.nnz == 0 or n_epochs <= 0:
        return 0
    ep = make_epochs_per_sample(
        np.asarray(W.data, dtype=np.float64),
        n_epochs,
        normalize=normalize_schedule,
    )
    return int(np.sum(ep > 0.0))


# ---------------------------------------------------------------------------
# Pure-NumPy vectorized bipartite SGD backend
# ---------------------------------------------------------------------------


def _apply_attractive_step(
    y_batch: FloatArray,
    ref_coords: FloatArray,
    active_idx: IntArray,
    ref_neighbors: IntArray,
    *,
    alpha: float,
    a: float,
    b: float,
    clip_value: float,
) -> None:
    """Apply UMAP attractive update: g = -2ab d^(2b-2) / (1 + a d^(2b)) * (y - y_j)."""
    diff = y_batch[active_idx] - ref_coords[ref_neighbors]
    dist_sq = np.sum(diff * diff, axis=1)
    has_pos_dist = dist_sq > 0.0
    if not np.any(has_pos_dist):
        return
    d2 = dist_sq[has_pos_dist]
    grad_coeff = (-2.0 * a * b * np.power(d2, b - 1.0)) / (1.0 + a * np.power(d2, b))
    delta = np.clip(grad_coeff[:, None] * diff[has_pos_dist], -clip_value, clip_value)
    y_batch[active_idx[has_pos_dist]] += alpha * delta


def _apply_repulsive_steps(
    y_batch: FloatArray,
    ref_coords: FloatArray,
    active_idx: IntArray,
    n_neg_per_cell: IntArray,
    *,
    alpha: float,
    a: float,
    b: float,
    gamma: float,
    clip_value: float,
    rng: np.random.Generator,
) -> None:
    """Apply UMAP repulsive step: 2*gamma*b / ((0.001 + d^2)(1 + a d^(2b))) * diff."""
    max_neg = int(n_neg_per_cell.max()) if n_neg_per_cell.size > 0 else 0
    if max_neg <= 0:
        return
    n_ref = ref_coords.shape[0]
    two_gamma_b = 2.0 * gamma * b

    for step_idx in range(max_neg):
        sub_idx = active_idx[step_idx < n_neg_per_cell]
        neg_ref = rng.integers(0, n_ref, size=sub_idx.size)
        diff_neg = y_batch[sub_idx] - ref_coords[neg_ref]
        neg_dist_sq = np.sum(diff_neg * diff_neg, axis=1)
        has_pos_dist = neg_dist_sq > 0.0
        if not np.any(has_pos_dist):
            continue
        d2 = neg_dist_sq[has_pos_dist]
        repulsive_coeff = two_gamma_b / (
            (_UMAP_REPULSION_EPS + d2) * (1.0 + a * np.power(d2, b))
        )
        repulsive_delta = np.clip(
            repulsive_coeff[:, None] * diff_neg[has_pos_dist],
            -clip_value,
            clip_value,
        )
        y_batch[sub_idx[has_pos_dist]] += alpha * repulsive_delta


def _optimize_bipartite_numpy(
    query_embedding: FloatArray,
    ref_coords: FloatArray,
    W: sparse.csr_matrix,
    params: _SGDParams,
) -> FloatArray:
    """Fixed-reference bipartite UMAP SGD vectorized across query cells in pure NumPy.

    Because ``ref_coords`` is held fixed, every query cell evolves independently.
    Uses 1-indexed epochs ``1 .. n_epochs`` with ``next_sample = epochs_per_sample``
    and ``next_neg = 0`` so ``n_epochs=1`` executes a full update pass and
    ``negative_sample_rate < 1`` stays non-negative.
    """
    n_query = query_embedding.shape[0]
    n_ref = ref_coords.shape[0]
    embedding = query_embedding.astype(np.float64, copy=True)

    if n_query == 0 or n_ref == 0 or params.n_epochs <= 0 or W.nnz == 0:
        return embedding

    rng = np.random.default_rng(params.random_state)
    global_max_w = float(W.data.max())
    if global_max_w <= 0.0:
        return embedding

    batches = list(iter_adaptive_csr_batches(W, max_batch_rows=params.batch_size))
    n_batches = len(batches)
    batch_log_every = max(1, n_batches // 10) if n_batches > 1 else 1
    epoch_log_every = max(1, params.n_epochs // 5) if params.n_epochs >= 5 else 1

    for batch_idx, (start, end) in enumerate(batches, start=1):
        inds, wts, valid = pack_csr_batch(W, start, end)
        k_batch = inds.shape[1]
        if k_batch == 0 or not np.any(valid):
            continue

        epochs_per_sample = make_epochs_per_sample(
            wts,
            params.n_epochs,
            normalize=params.normalize_schedule,
            max_weight=global_max_w,
        )
        epochs_per_neg = epochs_per_sample / params.negative_sample_rate
        next_sample = epochs_per_sample.copy()
        next_neg = np.zeros_like(epochs_per_sample)

        y_batch = embedding[start:end]

        for epoch in range(1, params.n_epochs + 1):
            alpha = params.learning_rate * (
                1.0 - float(epoch - 1) / float(params.n_epochs)
            )
            for slot in rng.permutation(k_batch):
                ep_sample_slot = epochs_per_sample[:, slot]
                active_mask = (ep_sample_slot > 0.0) & (next_sample[:, slot] <= epoch)
                if not np.any(active_mask):
                    continue

                active_idx = np.flatnonzero(active_mask)
                _apply_attractive_step(
                    y_batch,
                    ref_coords,
                    active_idx,
                    inds[active_idx, slot],
                    alpha=alpha,
                    a=params.a,
                    b=params.b,
                    clip_value=params.clip_value,
                )

                ep_neg_slot = epochs_per_neg[active_idx, slot]
                n_neg = np.floor(
                    (float(epoch) - next_neg[active_idx, slot]) / ep_neg_slot
                ).astype(np.int64)
                n_neg = np.maximum(n_neg, 0)
                _apply_repulsive_steps(
                    y_batch,
                    ref_coords,
                    active_idx,
                    n_neg,
                    alpha=alpha,
                    a=params.a,
                    b=params.b,
                    gamma=params.gamma,
                    clip_value=params.clip_value,
                    rng=rng,
                )

                next_sample[active_idx, slot] += ep_sample_slot[active_idx]
                next_neg[active_idx, slot] += n_neg * ep_neg_slot

            if (
                params.verbose
                and n_batches == 1
                and (epoch % epoch_log_every == 0 or epoch == params.n_epochs)
            ):
                pct = 100.0 * epoch / params.n_epochs
                log_progress(
                    f"  SGD epoch {epoch}/{params.n_epochs} ({pct:.0f}%)",
                    verbose=True,
                    start_time=params.start_time,
                )

        embedding[start:end] = y_batch

        if (
            params.verbose
            and n_batches > 1
            and (batch_idx % batch_log_every == 0 or batch_idx == n_batches)
        ):
            pct = 100.0 * end / max(n_query, 1)
            log_progress(
                f"  SGD batch {batch_idx}/{n_batches} "
                f"({end:,}/{n_query:,} cells, {pct:.1f}%)",
                verbose=True,
                start_time=params.start_time,
            )

    return embedding


# ---------------------------------------------------------------------------
# Optional Numba & umap-learn backends
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _get_numba_sgd_kernel() -> _NumbaKernelFn | None:
    """Compile and cache the Numba bipartite SGD kernel once per process."""
    try:
        import numba
    except ImportError:
        return None

    def _sgd_kernel(
        query_emb: FloatArray,
        ref_emb: FloatArray,
        head: IntArray,
        tail: IntArray,
        epochs_per_sample: FloatArray,
        n_epochs: int,
        a: float,
        b: float,
        gamma: float,
        learning_rate: float,
        negative_sample_rate: float,
        clip_value: float,
        seed: int,
    ) -> FloatArray:
        np.random.seed(seed)  # noqa: NPY002
        n_edges = head.shape[0]
        n_ref = ref_emb.shape[0]
        dim = query_emb.shape[1]

        epochs_per_neg = epochs_per_sample / negative_sample_rate
        epoch_next_sample = epochs_per_sample.copy()
        epoch_next_neg = np.zeros_like(epochs_per_neg)

        for epoch in range(1, n_epochs + 1):
            alpha = learning_rate * (1.0 - float(epoch - 1) / float(n_epochs))
            edge_order = np.random.permutation(n_edges)  # noqa: NPY002
            for idx in range(n_edges):
                edge = edge_order[idx]
                if epochs_per_sample[edge] <= 0.0 or epoch_next_sample[edge] > epoch:
                    continue

                i = head[edge]
                j = tail[edge]

                dist_sq = 0.0
                for d in range(dim):
                    diff = query_emb[i, d] - ref_emb[j, d]
                    dist_sq += diff * diff

                if dist_sq > 0.0:
                    grad_coeff = (-2.0 * a * b * (dist_sq ** (b - 1.0))) / (
                        1.0 + a * (dist_sq**b)
                    )
                    for d in range(dim):
                        g = grad_coeff * (query_emb[i, d] - ref_emb[j, d])
                        if g > clip_value:
                            g = clip_value
                        elif g < -clip_value:
                            g = -clip_value
                        query_emb[i, d] += g * alpha

                epoch_next_sample[edge] += epochs_per_sample[edge]

                n_neg = int(
                    (float(epoch) - epoch_next_neg[edge]) / epochs_per_neg[edge]
                )
                if n_neg <= 0:
                    continue

                for _ in range(n_neg):
                    k = np.random.randint(0, n_ref)  # noqa: NPY002
                    dist_sq_n = 0.0
                    for d in range(dim):
                        diff_n = query_emb[i, d] - ref_emb[k, d]
                        dist_sq_n += diff_n * diff_n
                    if dist_sq_n > 0.0:
                        grad_coeff_n = (2.0 * gamma * b) / (
                            (0.001 + dist_sq_n) * (1.0 + a * (dist_sq_n**b))
                        )
                        for d in range(dim):
                            g_n = grad_coeff_n * (query_emb[i, d] - ref_emb[k, d])
                            if g_n > clip_value:
                                g_n = clip_value
                            elif g_n < -clip_value:
                                g_n = -clip_value
                            query_emb[i, d] += g_n * alpha

                epoch_next_neg[edge] += n_neg * epochs_per_neg[edge]

        return query_emb

    try:
        compiled = numba.njit(cache=True)(_sgd_kernel)
    except RuntimeError:
        compiled = numba.njit(_sgd_kernel)
    return cast(_NumbaKernelFn, compiled)


def _prepare_active_edges(
    W: sparse.csr_matrix,
    n_epochs: int,
    *,
    normalize_schedule: bool,
) -> tuple[IntArray, IntArray, FloatArray]:
    """Extract active COO edges with ``epochs_per_sample`` in ``(0, n_epochs]``."""
    coo = W.tocoo()
    if coo.nnz == 0 or n_epochs <= 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    ep = make_epochs_per_sample(
        np.asarray(coo.data, dtype=np.float64),
        n_epochs,
        normalize=normalize_schedule,
    )
    active = (ep > 0.0) & (ep <= float(n_epochs))
    return (
        coo.row[active].astype(np.int64, copy=False),
        coo.col[active].astype(np.int64, copy=False),
        ep[active],
    )


def _try_optimize_bipartite_numba(
    query_embedding: FloatArray,
    ref_coords: FloatArray,
    W: sparse.csr_matrix,
    params: _SGDParams,
) -> FloatArray | None:
    """Run cached Numba-accelerated bipartite UMAP SGD if numba is installed."""
    kernel = _get_numba_sgd_kernel()
    if kernel is None:
        return None

    head, tail, epochs_per_sample = _prepare_active_edges(
        W, params.n_epochs, normalize_schedule=params.normalize_schedule
    )
    if head.size == 0:
        return query_embedding.astype(np.float64, copy=True)

    rng = np.random.default_rng(params.random_state)
    seed = int(rng.integers(0, 0x7FFFFFFF))

    return kernel(
        query_embedding.astype(np.float64, copy=True),
        ref_coords.astype(np.float64, copy=False),
        head,
        tail,
        epochs_per_sample,
        params.n_epochs,
        params.a,
        params.b,
        params.gamma,
        params.learning_rate,
        params.negative_sample_rate,
        params.clip_value,
        seed,
    )


def _try_optimize_bipartite_umap(
    query_embedding: FloatArray,
    ref_coords: FloatArray,
    W: sparse.csr_matrix,
    params: _SGDParams,
) -> FloatArray | None:
    """Delegate to ``umap.layouts.optimize_layout_euclidean`` (``move_other=False``)."""
    try:
        from umap.layouts import optimize_layout_euclidean
    except ImportError:
        return None

    # Require explicit `move_other` support so fixed-reference semantics are guaranteed
    sig = inspect.signature(optimize_layout_euclidean)
    if "move_other" not in sig.parameters:
        return None

    if params.clip_value != 4.0:
        warnings.warn(
            "backend='umap' uses umap-learn's hardcoded gradient clip of 4.0; "
            f"`clip_value={params.clip_value}` will be ignored.",
            UserWarning,
            stacklevel=4,
        )

    head, tail, epochs_per_sample = _prepare_active_edges(
        W, params.n_epochs, normalize_schedule=params.normalize_schedule
    )
    if head.size == 0:
        return query_embedding.astype(np.float64, copy=True)

    rng = np.random.default_rng(params.random_state)
    rng_state = rng.integers(
        np.iinfo(np.int64).min,
        np.iinfo(np.int64).max,
        size=3,
        dtype=np.int64,
    )

    # umap-learn terminology: head = query points to update, tail = fixed reference
    out = optimize_layout_euclidean(
        query_embedding.astype(np.float32, copy=True),
        ref_coords.astype(np.float32, copy=True),
        head.astype(np.int32),
        tail.astype(np.int32),
        params.n_epochs,
        int(ref_coords.shape[0]),
        epochs_per_sample,
        params.a,
        params.b,
        rng_state,
        gamma=params.gamma,
        initial_alpha=params.learning_rate,
        negative_sample_rate=params.negative_sample_rate,
        parallel=False,
        verbose=params.verbose,
        move_other=False,
    )
    return np.asarray(out, dtype=np.float64)


def _dispatch_sgd_backend(
    query_init: FloatArray,
    ref_work: FloatArray,
    W_sgd: sparse.csr_matrix,
    params: _SGDParams,
    *,
    backend: BackendType,
) -> tuple[FloatArray, str]:
    """Dispatch bipartite SGD to the requested or fastest available backend."""
    if backend not in ("auto", "numpy", "numba", "umap"):
        raise ValueError(
            f"Unknown backend='{backend}'. "
            "Expected 'auto', 'numpy', 'numba', or 'umap'."
        )

    if params.n_epochs == 0 or W_sgd.nnz == 0:
        return query_init.copy(), "numpy" if backend == "auto" else backend

    if backend in ("auto", "numba"):
        emb = _try_optimize_bipartite_numba(query_init, ref_work, W_sgd, params)
        if emb is not None:
            return emb, "numba"
        if backend == "numba":
            raise ImportError(
                "backend='numba' requested, but `numba` is not installed."
            )

    if backend == "umap":
        emb = _try_optimize_bipartite_umap(query_init, ref_work, W_sgd, params)
        if emb is not None:
            return emb, "umap"
        raise ImportError(
            "backend='umap' requested, but a compatible `umap-learn` installation "
            "with `move_other=False` support was not found."
        )

    emb = _optimize_bipartite_numpy(query_init, ref_work, W_sgd, params)
    return emb, "numpy"


# ---------------------------------------------------------------------------
# Initialization & scaling helpers for project_umap_sgd
# ---------------------------------------------------------------------------


def _resolve_ab_params(
    spread: float,
    min_dist: float,
    a: float | None,
    b: float | None,
) -> tuple[float, float, float]:
    """Validate ``spread`` and resolve explicit ``(a, b)`` or fit from ``min_dist``."""
    spread_val = require_positive("spread", spread)
    a_opt = require_positive("a", a) if a is not None else None
    b_opt = require_positive("b", b) if b is not None else None
    if a_opt is not None and b_opt is not None:
        return spread_val, a_opt, b_opt
    a_fit, b_fit = find_ab_params(spread=spread_val, min_dist=min_dist)
    return (
        spread_val,
        (a_fit if a_opt is None else a_opt),
        (b_fit if b_opt is None else b_opt),
    )


def _resolve_scale_and_init(
    W: sparse.csr_matrix,
    ref_coords: FloatArray,
    *,
    init_resolved: Any,
    init_sigma: float | None,
    init_kernel: KernelType,
    auto_scale: bool,
    spread: float,
    n_epochs: int,
    a_explicit: bool,
    b_explicit: bool,
    return_details: bool,
    batch_size: int,
    random_state: SeedLike,
) -> tuple[FloatArray, float | None, float]:
    """Compute initial query coordinates, bandwidth ``sigma``, and ``coord_scale``."""
    needs_base_scale = (
        auto_scale
        or (return_details and init_sigma is None)
        or (
            isinstance(init_resolved, str)
            and init_resolved in ("irls", "kde_mode")
            and init_sigma is None
        )
        or (n_epochs > 0 and W.nnz > 0 and not (a_explicit and b_explicit))
    )
    base_scale: float | None = (
        estimate_umap_scale(ref_coords, W, sigma_mult=1.0, random_state=random_state)
        if needs_base_scale
        else None
    )

    sigma_val: float | None = None
    if init_sigma is not None:
        sigma_val = init_sigma
    elif base_scale is not None:
        sigma_val = _DEFAULT_SIGMA_MULT * base_scale

    init_batch_size = min(batch_size, 2048)
    if isinstance(init_resolved, str) and init_resolved == "irls":
        irls_sigma = (
            sigma_val
            if sigma_val is not None
            else _DEFAULT_SIGMA_MULT
            * estimate_umap_scale(
                ref_coords, W, sigma_mult=1.0, random_state=random_state
            )
        )
        init_a = (
            1.0 / (irls_sigma ** (2.0 * _DEFAULT_UMAP_B))
            if init_kernel == "umap"
            else 1.0
        )
        y_init, _ = _run_irls_core(
            W,
            ref_coords,
            kernel=init_kernel,
            sigma_val=irls_sigma,
            a_val=init_a,
            b_val=_DEFAULT_UMAP_B,
            init="kde_mode",
            max_iter=_SGD_INIT_IRLS_MAX_ITER,
            tol=1e-4,
            batch_size=init_batch_size,
            max_init_neighbors=256,
            compute_effective_weights=False,
            random_state=random_state,
        )
    else:
        y_init = initialize_query_embedding(
            W,
            ref_coords,
            init=cast(BaseInitType, init_resolved),
            sigma=sigma_val,
            kernel=init_kernel,
            batch_size=init_batch_size,
            random_state=random_state,
        )

    # Map typical intra-neighborhood radius to ~0.5 * spread in native UMAP units
    coord_scale = 1.0
    if auto_scale and base_scale is not None:
        coord_scale = max(base_scale / (0.5 * spread), 1e-12)
    elif (
        not auto_scale
        and base_scale is not None
        and n_epochs > 0
        and W.nnz > 0
        and not (a_explicit and b_explicit)
    ):
        scale_ratio = base_scale / (0.5 * spread)
        if scale_ratio < _SCALE_WARN_LOW or scale_ratio > _SCALE_WARN_HIGH:
            warnings.warn(
                f"Reference UMAP local scale ({base_scale:.3g}) differs strongly "
                f"from `spread={spread}` (ratio={scale_ratio:.3g}). Consider "
                "passing `auto_scale=True` or setting `(a, b)` explicitly.",
                UserWarning,
                stacklevel=3,
            )

    return y_init, sigma_val, coord_scale


# ---------------------------------------------------------------------------
# Public API: project_umap_sgd
# ---------------------------------------------------------------------------


@overload
def project_umap_sgd(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    min_dist: float = 0.1,
    spread: float = 1.0,
    a: float | None = None,
    b: float | None = None,
    auto_scale: bool = False,
    n_epochs: int = 100,
    learning_rate: float = 1.0,
    repulsion_strength: float = 1.0,
    negative_sample_rate: float = 5.0,
    clip_value: float = 4.0,
    init: SGDInitType = "irls",
    init_obsm_key: str | None = None,
    init_sigma: float | None = None,
    init_kernel: KernelType = "cauchy",
    weight_norm: WeightNormType = "row_max",
    weight_power: float = 1.0,
    backend: BackendType = "auto",
    batch_size: int = 4096,
    obsm_key: str = "X_umap",
    matrix_attr: str | None = None,
    key_added: str | None = None,
    return_details: Literal[False] = False,
    random_state: SeedLike = 0,
    verbose: bool = False,
) -> FloatArray: ...


@overload
def project_umap_sgd(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    min_dist: float = 0.1,
    spread: float = 1.0,
    a: float | None = None,
    b: float | None = None,
    auto_scale: bool = False,
    n_epochs: int = 100,
    learning_rate: float = 1.0,
    repulsion_strength: float = 1.0,
    negative_sample_rate: float = 5.0,
    clip_value: float = 4.0,
    init: SGDInitType = "irls",
    init_obsm_key: str | None = None,
    init_sigma: float | None = None,
    init_kernel: KernelType = "cauchy",
    weight_norm: WeightNormType = "row_max",
    weight_power: float = 1.0,
    backend: BackendType = "auto",
    batch_size: int = 4096,
    obsm_key: str = "X_umap",
    matrix_attr: str | None = None,
    key_added: str | None = None,
    return_details: Literal[True],
    random_state: SeedLike = 0,
    verbose: bool = False,
) -> ProjectionResult: ...


@overload
def project_umap_sgd(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    min_dist: float = 0.1,
    spread: float = 1.0,
    a: float | None = None,
    b: float | None = None,
    auto_scale: bool = False,
    n_epochs: int = 100,
    learning_rate: float = 1.0,
    repulsion_strength: float = 1.0,
    negative_sample_rate: float = 5.0,
    clip_value: float = 4.0,
    init: SGDInitType = "irls",
    init_obsm_key: str | None = None,
    init_sigma: float | None = None,
    init_kernel: KernelType = "cauchy",
    weight_norm: WeightNormType = "row_max",
    weight_power: float = 1.0,
    backend: BackendType = "auto",
    batch_size: int = 4096,
    obsm_key: str = "X_umap",
    matrix_attr: str | None = None,
    key_added: str | None = None,
    return_details: bool = ...,
    random_state: SeedLike = 0,
    verbose: bool = False,
) -> FloatArray | ProjectionResult: ...


def project_umap_sgd(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    min_dist: float = 0.1,
    spread: float = 1.0,
    a: float | None = None,
    b: float | None = None,
    auto_scale: bool = False,
    n_epochs: int = 100,
    learning_rate: float = 1.0,
    repulsion_strength: float = 1.0,
    negative_sample_rate: float = 5.0,
    clip_value: float = 4.0,
    init: SGDInitType = "irls",
    init_obsm_key: str | None = None,
    init_sigma: float | None = None,
    init_kernel: KernelType = "cauchy",
    weight_norm: WeightNormType = "row_max",
    weight_power: float = 1.0,
    backend: BackendType = "auto",
    batch_size: int = 4096,
    obsm_key: str = "X_umap",
    matrix_attr: str | None = None,
    key_added: str | None = None,
    return_details: bool = False,
    random_state: SeedLike = 0,
    verbose: bool = False,
) -> FloatArray | ProjectionResult:
    """Project query cells onto a reference UMAP via fixed-reference bipartite SGD.

    Adapts the out-of-sample layout optimization of ``uwot::umap_transform()`` and
    ``umap-learn``'s ``.transform()`` to operate directly on a precomputed bipartite
    weighted adjacency matrix and fixed reference UMAP coordinates (passed as arrays,
    ``AnnData`` objects, or optionally a ``CellMapper`` object) — without requiring
    raw latent vectors or a saved UMAP model.

    Note on reproducibility: ``backend="auto"`` prefers Numba when installed and
    falls back to the pure-NumPy backend. Because backends differ in edge shuffling
    and RNG consumption (and NumPy batching depends on ``batch_size``), pass an
    explicit ``backend`` and fixed ``batch_size`` / ``random_state`` for bit-exact
    reproducibility across environments.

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
        Query ``AnnData`` object used for shape checks, ``init="query_obsm"`` /
        ``init_obsm_key``, and writing results into ``query_adata.obsm[key_added]``.
    min_dist : float, default=0.1
        UMAP ``min_dist`` parameter used to fit ``(a, b)``. Match the reference UMAP
        setting (typically ``0.1`` for ``uwot``/``umap-learn``, ``0.5`` for Scanpy).
    spread : float, default=1.0
        UMAP ``spread`` parameter used to fit ``(a, b)``.
    a, b : float | None, default=None
        Explicit UMAP curve parameters; overrides ``(spread, min_dist)`` when provided.
    auto_scale : bool, default=False
        If ``True``, temporarily rescales coordinates so the local 2D neighborhood
        scale of ``ref_umap`` matches native UMAP scale during SGD, then scales back.
    n_epochs : int, default=100
        Number of SGD optimization epochs.
    learning_rate : float, default=1.0
        Initial SGD learning rate ``alpha`` (decays linearly to 0 over ``n_epochs``).
    repulsion_strength : float, default=1.0
        Weight ``gamma`` on repulsive (negative-sampling) updates.
    negative_sample_rate : float, default=5.0
        Number of random reference negative samples per positive edge sample.
    clip_value : float, default=4.0
        Per-coordinate gradient clipping bound (UMAP default is ``4.0``).
    init : str | CoordsLike, default="irls"
        One of ``{"irls", "kde_mode", "medoid", "top_neighbor", "weighted_mean",
        "query_obsm"}`` or a custom ``(n_query, n_dims)`` array.
    init_obsm_key : str | None, default=None
        Key in ``query_adata.obsm`` containing initial query coordinates.
    init_sigma : float | None, default=None
        Spatial bandwidth used for ``init="irls"`` or ``init="kde_mode"``.
    init_kernel : {"cauchy", "gaussian", "umap", "l1"}, default="cauchy"
        Kernel used by ``init="irls"`` or ``init="kde_mode"``.
    weight_norm : {"row_max", "global_max", "none"}, default="row_max"
        Edge weight normalization before computing ``epochs_per_sample``.
    weight_power : float, default=1.0
        Optional exponent applied to input bipartite weights.
    backend : {"auto", "numpy", "numba", "umap"}, default="auto"
        SGD execution backend. ``"auto"`` selects ``"numba"`` if installed, else
        ``"numpy"``. Pass ``"umap"`` explicitly to use ``umap-learn`` (float32).
    batch_size : int, default=4096
        Maximum query batch size used by the pure-NumPy backend and initialization.
    obsm_key : str, default="X_umap"
        Key in ``ref_adata.obsm`` (and default key in ``query_adata.obsm`` when
        ``init="query_obsm"``).
    matrix_attr : str | None, default=None
        Explicit attribute name when extracting the matrix from a wrapper object.
    key_added : str | None, default=None
        If provided, writes a copy of projected coordinates to
        ``query_adata.obsm[key_added]``.
    return_details : bool, default=False
        If ``True``, return a :class:`ProjectionResult` with diagnostics.
    random_state : int | np.random.Generator | None, default=0
        Random seed or Generator for reproducible negative sampling and scale
        estimation.
    verbose : bool, default=False
        If ``True``, print timestamped progress messages to stdout.

    Returns
    -------
    FloatArray | ProjectionResult
        Projected query coordinates of shape ``(n_query, n_dims)``, or a
        :class:`ProjectionResult` when ``return_details=True``.
    """
    t0 = time.perf_counter()
    valid_init_kernel = _validate_kernel(init_kernel)
    if backend not in ("auto", "numpy", "numba", "umap"):
        raise ValueError(
            f"Unknown backend='{backend}'. "
            "Expected 'auto', 'numpy', 'numba', or 'umap'."
        )
    if isinstance(init, str):
        _validate_base_init_str(init, allowed_extra=("irls", "query_obsm"))
    init_sigma_opt = (
        require_positive("init_sigma", init_sigma) if init_sigma is not None else None
    )
    spread_val, a_val, b_val = _resolve_ab_params(spread, min_dist, a, b)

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

    W_sgd, normalize_schedule = _normalize_bipartite_weights(W, weight_norm=weight_norm)
    sgd_params = _SGDParams(
        n_epochs=n_epochs,
        a=a_val,
        b=b_val,
        gamma=repulsion_strength,
        learning_rate=learning_rate,
        negative_sample_rate=negative_sample_rate,
        clip_value=clip_value,
        normalize_schedule=normalize_schedule,
        batch_size=batch_size,
        random_state=random_state,
        verbose=verbose,
        start_time=t0,
    )

    init_resolved, init_label = resolve_query_obsm_init(
        init,
        default_init="irls",
        init_obsm_key=init_obsm_key,
        query_adata=resolved_query_adata,
        obsm_key=obsm_key,
    )

    log_progress(
        f"Starting project_umap_sgd (n_query={W.shape[0]:,}, "
        f"n_ref={ref_coords.shape[0]:,}, nnz={W.nnz:,}, "
        f"n_epochs={sgd_params.n_epochs}, init='{init_label}')",
        verbose=verbose,
        start_time=t0,
    )

    y_init, sigma_val, coord_scale = _resolve_scale_and_init(
        W,
        ref_coords,
        init_resolved=init_resolved,
        init_sigma=init_sigma_opt,
        init_kernel=valid_init_kernel,
        auto_scale=auto_scale,
        spread=spread_val,
        n_epochs=sgd_params.n_epochs,
        a_explicit=a is not None,
        b_explicit=b is not None,
        return_details=return_details,
        batch_size=sgd_params.batch_size,
        random_state=random_state,
    )
    log_progress(
        f"Initialized query coordinates (a={a_val:.3f}, b={b_val:.3f}, "
        f"coord_scale={coord_scale:.4g})",
        verbose=verbose,
        start_time=t0,
    )

    n_active_edges = _count_active_edges(
        W_sgd, sgd_params.n_epochs, normalize_schedule=normalize_schedule
    )
    if sgd_params.n_epochs > 0 and W_sgd.nnz > 0 and n_active_edges == 0:
        warnings.warn(
            f"No bipartite edges are active over `n_epochs={sgd_params.n_epochs}` "
            f"(weight_norm='{weight_norm}'); returning initial coordinates unchanged. "
            "Use `weight_norm='row_max'` or increase `n_epochs`.",
            UserWarning,
            stacklevel=2,
        )

    # Avoid extra copies when coord_scale == 1.0
    if auto_scale:
        ref_work = ref_coords / coord_scale
        init_work = y_init / coord_scale
    else:
        ref_work = ref_coords
        init_work = y_init

    chosen_backend: str
    if n_active_edges == 0:
        emb_work = init_work.copy()
        chosen_backend = "numpy" if backend == "auto" else backend
        log_progress(
            "Skipping SGD (0 active edges)",
            verbose=verbose,
            start_time=t0,
        )
    else:
        log_progress(
            f"Running bipartite SGD (backend='{backend}', "
            f"n_epochs={sgd_params.n_epochs}, "
            f"active_edges={n_active_edges:,}/{W_sgd.nnz:,})",
            verbose=verbose,
            start_time=t0,
        )
        emb_work, chosen_backend = _dispatch_sgd_backend(
            init_work, ref_work, W_sgd, sgd_params, backend=backend
        )
        log_progress(
            f"Completed bipartite SGD (backend='{chosen_backend}')",
            verbose=verbose,
            start_time=t0,
        )

    projected = emb_work * coord_scale if auto_scale else emb_work
    mask_empty_rows_nan(W, projected)

    if key_added is not None:
        store_in_query_adata(resolved_query_adata, projected, key_added)

    if not return_details:
        log_progress("Finished project_umap_sgd", verbose=verbose, start_time=t0)
        return projected

    log_progress("Computing projection diagnostics", verbose=verbose, start_time=t0)
    diagnostics = compute_projection_diagnostics(
        W,
        ref_coords,
        projected,
        sigma=sigma_val,
        batch_size=sgd_params.batch_size,
    )
    log_progress("Finished project_umap_sgd", verbose=verbose, start_time=t0)
    return ProjectionResult(
        embedding=projected,
        method="sgd",
        effective_weights=None,
        sigma=diagnostics["sigma"],
        params={
            "a": a_val,
            "b": b_val,
            "min_dist": min_dist,
            "spread": spread,
            "auto_scale": auto_scale,
            "coord_scale": coord_scale,
            "n_epochs": sgd_params.n_epochs,
            "n_active_edges": n_active_edges,
            "learning_rate": sgd_params.learning_rate,
            "repulsion_strength": sgd_params.gamma,
            "negative_sample_rate": sgd_params.negative_sample_rate,
            "clip_value": sgd_params.clip_value,
            "weight_norm": weight_norm,
            "weight_power": weight_power,
            "init": init_label,
            "init_sigma": sigma_val,
            "init_kernel": valid_init_kernel,
            "backend": chosen_backend,
        },
        diagnostics=diagnostics,
    )
