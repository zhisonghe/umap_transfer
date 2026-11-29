"""Option 1: Direct bipartite UMAP SGD layout optimization (uwot / umap-learn style)."""

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Callable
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
    pack_csr_batch,
    resolve_query_obsm_init,
    store_in_query_adata,
    validate_query_adata_for_write,
)
from .irls import _run_irls_core, _validate_kernel, initialize_query_embedding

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
    if spread <= 0.0:
        raise ValueError(f"`spread` must be positive, got {spread}.")
    if min_dist < 0.0:
        raise ValueError(f"`min_dist` must be non-negative, got {min_dist}.")
    if min_dist >= 3.0 * spread:
        raise ValueError(
            f"`min_dist` ({min_dist}) must be strictly smaller than "
            f"3 * spread ({3.0 * spread})."
        )

    def curve(x: FloatArray, a: float, b: float) -> FloatArray:
        return 1.0 / (1.0 + a * np.power(x, 2.0 * b))

    xv: FloatArray = np.linspace(0.0, spread * 3.0, 300, dtype=np.float64)
    yv: FloatArray = np.zeros(xv.shape, dtype=np.float64)
    yv[xv < min_dist] = 1.0
    yv[xv >= min_dist] = np.exp(-(xv[xv >= min_dist] - min_dist) / spread)
    params, _ = curve_fit(curve, xv, yv, p0=(1.0, 1.0), bounds=(0.0, np.inf))
    return float(params[0]), float(params[1])


def make_epochs_per_sample(
    weights: FloatArray,
    n_epochs: int,
    *,
    normalize: bool = True,
) -> FloatArray:
    """Convert positive edge weights into UMAP's ``epochs_per_sample`` schedule.

    Parameters
    ----------
    weights : FloatArray
        Non-negative edge weights.
    n_epochs : int
        Total number of optimization epochs.
    normalize : bool, default=True
        If ``True``, scales weights by ``max(weights)`` so the strongest edge fires
        once per epoch. If ``False``, treats weights as already in ``(0, 1]``
        (clamped at ``1.0``) without rescaling by the global maximum.

    Returns
    -------
    FloatArray
        Per-edge ``epochs_per_sample`` array with ``-1.0`` marking inactive edges.
    """
    result: FloatArray = np.full(weights.shape, -1.0, dtype=np.float64)
    if weights.size == 0 or n_epochs <= 0:
        return result

    if normalize:
        max_w = float(np.max(weights))
        if max_w <= 0.0:
            return result
        scaled = weights / max_w
    else:
        scaled = np.minimum(weights, 1.0)

    n_samples = float(n_epochs) * scaled
    pos = n_samples >= 1.0
    result[pos] = float(n_epochs) / n_samples[pos]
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
        # Safe for csr_matrix; row_max per query cell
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


def _optimize_bipartite_numpy(
    head_embedding: FloatArray,
    tail_embedding: FloatArray,
    W: sparse.csr_matrix,
    *,
    n_epochs: int,
    a: float,
    b: float,
    gamma: float,
    initial_alpha: float,
    negative_sample_rate: float,
    clip_value: float,
    normalize_schedule: bool,
    batch_size: int,
    random_state: int | None,
) -> FloatArray:
    """Fixed-reference bipartite UMAP SGD vectorized across query cells in pure NumPy.

    Because ``tail_embedding`` (the reference UMAP) is held fixed, every query cell
    evolves independently. Uses 1-indexed epochs ``1 .. n_epochs`` so ``n_epochs=1``
    performs one full pass and ``negative_sample_rate < 1`` stays non-negative.
    """
    n_query = head_embedding.shape[0]
    n_ref = tail_embedding.shape[0]
    embedding = head_embedding.astype(np.float64, copy=True)

    if n_query == 0 or n_ref == 0 or n_epochs <= 0 or W.nnz == 0:
        return embedding

    rng = np.random.default_rng(random_state)
    global_max_w = float(W.data.max())
    if global_max_w <= 0.0:
        return embedding

    two_a_b = 2.0 * a * b
    two_gamma_b = 2.0 * gamma * b

    for start, end in iter_adaptive_csr_batches(W, max_batch_rows=batch_size):
        inds, wts, valid = pack_csr_batch(W, start, end)
        k_batch = inds.shape[1]
        if k_batch == 0 or not np.any(valid):
            continue

        scaled = (wts / global_max_w) if normalize_schedule else np.minimum(wts, 1.0)
        n_samples = float(n_epochs) * scaled
        pos_s = n_samples >= 1.0
        eps = np.where(
            pos_s,
            float(n_epochs) / np.where(pos_s, n_samples, 1.0),
            -1.0,
        )
        eps_neg = eps / float(negative_sample_rate)
        next_sample = eps.copy()
        next_neg = np.zeros_like(eps)

        y_batch = embedding[start:end]

        for epoch in range(1, n_epochs + 1):
            alpha = initial_alpha * (1.0 - float(epoch - 1) / float(n_epochs))
            slot_order = rng.permutation(k_batch)

            for slot in slot_order:
                eps_s = eps[:, slot]
                active_mask = (eps_s > 0.0) & (next_sample[:, slot] <= epoch)
                if not np.any(active_mask):
                    continue

                active_idx = np.flatnonzero(active_mask)
                ref_j = inds[active_idx, slot]

                # --- Attractive update (moving only query point) ---
                diff = y_batch[active_idx] - tail_embedding[ref_j]
                dist_sq = np.sum(diff * diff, axis=1)
                pos_d = dist_sq > 0.0
                if np.any(pos_d):
                    d2 = dist_sq[pos_d]
                    grad_coeff = (-two_a_b * np.power(d2, b - 1.0)) / (
                        1.0 + a * np.power(d2, b)
                    )
                    delta = np.clip(
                        grad_coeff[:, None] * diff[pos_d], -clip_value, clip_value
                    )
                    y_batch[active_idx[pos_d]] += alpha * delta

                # --- Repulsive updates (negative sampling against fixed reference) ---
                eps_neg_s = eps_neg[active_idx, slot]
                n_neg = np.floor(
                    (float(epoch) - next_neg[active_idx, slot]) / eps_neg_s
                ).astype(np.int64)
                n_neg = np.maximum(n_neg, 0)
                max_neg = int(n_neg.max()) if n_neg.size > 0 else 0

                for r in range(max_neg):
                    sub_mask = r < n_neg
                    sub_idx = active_idx[sub_mask]
                    neg_ref = rng.integers(0, n_ref, size=sub_idx.size)
                    diff_neg = y_batch[sub_idx] - tail_embedding[neg_ref]
                    dist_sq_neg = np.sum(diff_neg * diff_neg, axis=1)
                    pos_dn = dist_sq_neg > 0.0
                    if np.any(pos_dn):
                        d2n = dist_sq_neg[pos_dn]
                        grad_coeff_n = two_gamma_b / (
                            (0.001 + d2n) * (1.0 + a * np.power(d2n, b))
                        )
                        delta_n = np.clip(
                            grad_coeff_n[:, None] * diff_neg[pos_dn],
                            -clip_value,
                            clip_value,
                        )
                        y_batch[sub_idx[pos_dn]] += alpha * delta_n

                next_sample[active_idx, slot] += eps_s[active_idx]
                next_neg[active_idx, slot] += n_neg * eps_neg_s

        embedding[start:end] = y_batch

    return embedding


@functools.lru_cache(maxsize=1)
def _get_numba_sgd_kernel() -> _NumbaKernelFn | None:
    """Compile and cache the Numba bipartite SGD kernel once per process."""
    try:
        import numba
    except ImportError:
        return None

    def _sgd_kernel(
        head_emb: FloatArray,
        tail_emb: FloatArray,
        head: IntArray,
        tail: IntArray,
        epochs_per_sample: FloatArray,
        n_epochs_: int,
        a_: float,
        b_: float,
        gamma_: float,
        init_alpha_: float,
        neg_rate_: float,
        clip_val_: float,
        seed_: int,
    ) -> FloatArray:
        np.random.seed(seed_)  # noqa: NPY002
        n_edges = head.shape[0]
        n_ref = tail_emb.shape[0]
        dim = head_emb.shape[1]

        epochs_per_neg = epochs_per_sample / neg_rate_
        epoch_next_sample = epochs_per_sample.copy()
        epoch_next_neg = np.zeros_like(epochs_per_neg)

        for epoch in range(1, n_epochs_ + 1):
            alpha = init_alpha_ * (1.0 - float(epoch - 1) / float(n_epochs_))
            edge_order = np.random.permutation(n_edges)  # noqa: NPY002
            for idx in range(n_edges):
                edge = edge_order[idx]
                if epochs_per_sample[edge] <= 0.0:
                    continue
                if epoch_next_sample[edge] <= epoch:
                    i = head[edge]
                    j = tail[edge]

                    dist_sq = 0.0
                    for d in range(dim):
                        diff = head_emb[i, d] - tail_emb[j, d]
                        dist_sq += diff * diff

                    if dist_sq > 0.0:
                        grad_coeff = (-2.0 * a_ * b_ * (dist_sq ** (b_ - 1.0))) / (
                            1.0 + a_ * (dist_sq**b_)
                        )
                        for d in range(dim):
                            g = grad_coeff * (head_emb[i, d] - tail_emb[j, d])
                            if g > clip_val_:
                                g = clip_val_
                            elif g < -clip_val_:
                                g = -clip_val_
                            head_emb[i, d] += g * alpha

                    epoch_next_sample[edge] += epochs_per_sample[edge]

                    n_neg = int(
                        (float(epoch) - epoch_next_neg[edge]) / epochs_per_neg[edge]
                    )
                    if n_neg > 0:
                        for _ in range(n_neg):
                            k = np.random.randint(0, n_ref)  # noqa: NPY002
                            dist_sq_n = 0.0
                            for d in range(dim):
                                diff_n = head_emb[i, d] - tail_emb[k, d]
                                dist_sq_n += diff_n * diff_n
                            if dist_sq_n > 0.0:
                                grad_coeff_n = (2.0 * gamma_ * b_) / (
                                    (0.001 + dist_sq_n) * (1.0 + a_ * (dist_sq_n**b_))
                                )
                                for d in range(dim):
                                    g_n = grad_coeff_n * (
                                        head_emb[i, d] - tail_emb[k, d]
                                    )
                                    if g_n > clip_val_:
                                        g_n = clip_val_
                                    elif g_n < -clip_val_:
                                        g_n = -clip_val_
                                    head_emb[i, d] += g_n * alpha

                        epoch_next_neg[edge] += n_neg * epochs_per_neg[edge]

        return head_emb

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
    eps = make_epochs_per_sample(
        np.asarray(coo.data, dtype=np.float64),
        n_epochs,
        normalize=normalize_schedule,
    )
    active = (eps > 0.0) & (eps <= float(n_epochs))
    return (
        coo.row[active].astype(np.int64, copy=False),
        coo.col[active].astype(np.int64, copy=False),
        eps[active],
    )


def _try_optimize_bipartite_numba(
    head_embedding: FloatArray,
    tail_embedding: FloatArray,
    W: sparse.csr_matrix,
    *,
    n_epochs: int,
    a: float,
    b: float,
    gamma: float,
    initial_alpha: float,
    negative_sample_rate: float,
    clip_value: float,
    normalize_schedule: bool,
    random_state: int | None,
) -> FloatArray | None:
    """Run cached Numba-accelerated bipartite UMAP SGD if numba is installed."""
    kernel = _get_numba_sgd_kernel()
    if kernel is None:
        return None

    head, tail, eps = _prepare_active_edges(
        W, n_epochs, normalize_schedule=normalize_schedule
    )
    if head.size == 0:
        return head_embedding.astype(np.float64, copy=True)

    rng = np.random.default_rng(random_state)
    seed = int(rng.integers(0, 0x7FFFFFFF))

    return kernel(
        head_embedding.astype(np.float64, copy=True),
        tail_embedding.astype(np.float64, copy=False),
        head,
        tail,
        eps,
        int(n_epochs),
        float(a),
        float(b),
        float(gamma),
        float(initial_alpha),
        float(negative_sample_rate),
        float(clip_value),
        seed,
    )


def _try_optimize_bipartite_umap(
    head_embedding: FloatArray,
    tail_embedding: FloatArray,
    W: sparse.csr_matrix,
    *,
    n_epochs: int,
    a: float,
    b: float,
    gamma: float,
    initial_alpha: float,
    negative_sample_rate: float,
    clip_value: float,
    normalize_schedule: bool,
    random_state: int | None,
) -> FloatArray | None:
    """Delegate to ``umap.layouts.optimize_layout_euclidean`` (``move_other=False``)."""
    try:
        from umap.layouts import optimize_layout_euclidean
    except ImportError:
        return None

    sig = inspect.signature(optimize_layout_euclidean)
    supports_move_other = "move_other" in sig.parameters
    if not supports_move_other and head_embedding.shape[0] == tail_embedding.shape[0]:
        return None

    if clip_value != 4.0:
        warnings.warn(
            "backend='umap' uses umap-learn's hardcoded gradient clip of 4.0; "
            f"`clip_value={clip_value}` will be ignored.",
            UserWarning,
            stacklevel=3,
        )

    head, tail, eps = _prepare_active_edges(
        W, n_epochs, normalize_schedule=normalize_schedule
    )
    if head.size == 0:
        return head_embedding.astype(np.float64, copy=True)

    rng = np.random.default_rng(random_state)
    rng_state = rng.integers(
        np.iinfo(np.int64).min,
        np.iinfo(np.int64).max,
        size=3,
        dtype=np.int64,
    )

    kwargs: dict[str, Any] = {
        "gamma": float(gamma),
        "initial_alpha": float(initial_alpha),
        "negative_sample_rate": float(negative_sample_rate),
        "parallel": False,
        "verbose": False,
    }
    if supports_move_other:
        kwargs["move_other"] = False

    out = optimize_layout_euclidean(
        head_embedding.astype(np.float32, copy=True),
        tail_embedding.astype(np.float32, copy=True),
        head.astype(np.int32),
        tail.astype(np.int32),
        int(n_epochs),
        int(tail_embedding.shape[0]),
        eps,
        float(a),
        float(b),
        rng_state,
        **kwargs,
    )
    return np.asarray(out, dtype=np.float64)


def _dispatch_sgd_backend(
    init_work: FloatArray,
    ref_work: FloatArray,
    W_sgd: sparse.csr_matrix,
    *,
    backend: BackendType,
    n_epochs: int,
    a: float,
    b: float,
    gamma: float,
    initial_alpha: float,
    negative_sample_rate: float,
    clip_value: float,
    normalize_schedule: bool,
    batch_size: int,
    random_state: int | None,
) -> tuple[FloatArray, str]:
    """Dispatch bipartite SGD to the requested or fastest available backend."""
    if backend not in ("auto", "numpy", "numba", "umap"):
        raise ValueError(
            f"Unknown backend='{backend}'. "
            "Expected 'auto', 'numpy', 'numba', or 'umap'."
        )

    if n_epochs == 0 or W_sgd.nnz == 0:
        return init_work.copy(), "numpy" if backend == "auto" else backend

    if backend in ("auto", "numba"):
        emb = _try_optimize_bipartite_numba(
            init_work,
            ref_work,
            W_sgd,
            n_epochs=n_epochs,
            a=a,
            b=b,
            gamma=gamma,
            initial_alpha=initial_alpha,
            negative_sample_rate=negative_sample_rate,
            clip_value=clip_value,
            normalize_schedule=normalize_schedule,
            random_state=random_state,
        )
        if emb is not None:
            return emb, "numba"
        if backend == "numba":
            raise ImportError(
                "backend='numba' requested, but `numba` is not installed."
            )

    if backend in ("auto", "umap"):
        emb = _try_optimize_bipartite_umap(
            init_work,
            ref_work,
            W_sgd,
            n_epochs=n_epochs,
            a=a,
            b=b,
            gamma=gamma,
            initial_alpha=initial_alpha,
            negative_sample_rate=negative_sample_rate,
            clip_value=clip_value,
            normalize_schedule=normalize_schedule,
            random_state=random_state,
        )
        if emb is not None:
            return emb, "umap"
        if backend == "umap":
            raise ImportError(
                "backend='umap' requested, but a compatible `umap-learn` installation "
                "was not found (or `move_other=False` is unsupported when "
                "n_query == n_ref)."
            )

    emb = _optimize_bipartite_numpy(
        init_work,
        ref_work,
        W_sgd,
        n_epochs=n_epochs,
        a=a,
        b=b,
        gamma=gamma,
        initial_alpha=initial_alpha,
        negative_sample_rate=negative_sample_rate,
        clip_value=clip_value,
        normalize_schedule=normalize_schedule,
        batch_size=batch_size,
        random_state=random_state,
    )
    return emb, "numpy"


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
    random_state: int | None = 0,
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
    random_state: int | None = 0,
) -> ProjectionResult: ...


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
    random_state: int | None = 0,
) -> FloatArray | ProjectionResult:
    """Project query cells onto a reference UMAP via fixed-reference SGD (Option 1).

    Adapts the out-of-sample layout optimization of ``uwot::umap_transform()`` and
    ``umap-learn``'s ``.transform()`` to operate directly on a precomputed bipartite
    weighted adjacency matrix and fixed reference UMAP coordinates (passed as arrays,
    ``AnnData`` objects, or optionally a ``CellMapper`` object) — without requiring
    raw latent vectors or a saved UMAP model.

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
    init : str | ArrayLike, default="irls"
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
        SGD execution backend.
    batch_size : int, default=4096
        Maximum query batch size used by the pure-NumPy backend and initialization.
    obsm_key : str, default="X_umap"
        Key in ``ref_adata.obsm`` (and default key in ``query_adata.obsm`` when
        ``init="query_obsm"``).
    matrix_attr : str | None, default=None
        Explicit attribute name when extracting the matrix from a wrapper object.
    key_added : str | None, default=None
        If provided, writes projected coordinates to ``query_adata.obsm[key_added]``.
    return_details : bool, default=False
        If ``True``, return a :class:`ProjectionResult` with diagnostics.
    random_state : int | None, default=0
        Random seed for reproducible negative sampling and scale estimation.

    Returns
    -------
    FloatArray | ProjectionResult
        Projected query coordinates of shape ``(n_query, n_dims)``, or a
        :class:`ProjectionResult` when ``return_details=True``.
    """
    valid_init_kernel = _validate_kernel(init_kernel)
    if n_epochs < 0:
        raise ValueError(f"`n_epochs` must be non-negative, got {n_epochs}.")
    if learning_rate < 0.0:
        raise ValueError(f"`learning_rate` must be non-negative, got {learning_rate}.")
    if repulsion_strength < 0.0:
        raise ValueError(
            f"`repulsion_strength` must be non-negative, got {repulsion_strength}."
        )
    if negative_sample_rate <= 0.0:
        raise ValueError(
            f"`negative_sample_rate` must be positive, got {negative_sample_rate}."
        )
    if clip_value <= 0.0:
        raise ValueError(f"`clip_value` must be positive, got {clip_value}.")
    if batch_size <= 0:
        raise ValueError(f"`batch_size` must be positive, got {batch_size}.")
    if init_sigma is not None and init_sigma <= 0.0:
        raise ValueError(f"`init_sigma` must be positive, got {init_sigma}.")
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

    if a is None or b is None:
        a_fit, b_fit = find_ab_params(spread=spread, min_dist=min_dist)
        a_val = a_fit if a is None else float(a)
        b_val = b_fit if b is None else float(b)
    else:
        a_val, b_val = float(a), float(b)

    init_resolved: Any = resolve_query_obsm_init(
        init,
        default_init="irls",
        init_obsm_key=init_obsm_key,
        query_adata=resolved_query_adata,
        obsm_key=obsm_key,
    )

    # Lazily compute base_scale at most once when needed by init, auto_scale, or details
    needs_sigma = (
        isinstance(init_resolved, str) and init_resolved in ("irls", "kde_mode")
    ) or return_details
    base_scale: float | None = None
    if auto_scale or (needs_sigma and init_sigma is None):
        base_scale = estimate_umap_scale(
            ref_coords, W, sigma_mult=1.0, random_state=random_state
        )

    sigma_val: float | None = None
    if init_sigma is not None:
        sigma_val = float(init_sigma)
    elif base_scale is not None:
        sigma_val = 2.0 * base_scale

    # 1. Initialize query coordinates (call _run_irls_core to skip re-validation)
    init_batch_size = min(batch_size, 2048)
    if isinstance(init_resolved, str) and init_resolved == "irls":
        assert sigma_val is not None
        init_b = 0.9
        init_a = 1.0 / (sigma_val ** (2.0 * init_b))
        y_init, _ = _run_irls_core(
            W,
            ref_coords,
            kernel=valid_init_kernel,
            sigma_val=sigma_val,
            a_val=init_a,
            b_val=init_b,
            init="kde_mode",
            max_iter=10,
            tol=1e-4,
            batch_size=init_batch_size,
            max_init_neighbors=256,
            compute_effective_weights=False,
        )
    else:
        y_init = initialize_query_embedding(
            W,
            ref_coords,
            init=cast(BaseInitType, init_resolved),
            sigma=sigma_val,
            kernel=valid_init_kernel,
            batch_size=init_batch_size,
        )

    # 2. Optional rescaling for non-standard UMAP units (avoid copy when scale == 1)
    coord_scale = 1.0
    if auto_scale:
        assert base_scale is not None
        coord_scale = max(base_scale / (0.5 * spread), 1e-12)
        ref_work = ref_coords / coord_scale
        init_work = y_init / coord_scale
    else:
        ref_work = ref_coords
        init_work = y_init

    # 3. Normalize edge weights and run fixed-reference bipartite SGD
    W_sgd, normalize_schedule = _normalize_bipartite_weights(W, weight_norm=weight_norm)
    emb_work, chosen_backend = _dispatch_sgd_backend(
        init_work,
        ref_work,
        W_sgd,
        backend=backend,
        n_epochs=n_epochs,
        a=a_val,
        b=b_val,
        gamma=repulsion_strength,
        initial_alpha=learning_rate,
        negative_sample_rate=negative_sample_rate,
        clip_value=clip_value,
        normalize_schedule=normalize_schedule,
        batch_size=batch_size,
        random_state=random_state,
    )

    projected = emb_work * coord_scale if auto_scale else emb_work

    # Preserve NaN for zero-degree query cells
    empty_rows = np.diff(W.indptr) == 0
    if np.any(empty_rows):
        projected[empty_rows] = np.nan

    if key_added is not None:
        store_in_query_adata(resolved_query_adata, projected, key_added)

    if not return_details:
        return projected

    diagnostics = compute_projection_diagnostics(
        W,
        ref_coords,
        projected,
        sigma=sigma_val,
        batch_size=batch_size,
    )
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
            "n_epochs": n_epochs,
            "learning_rate": learning_rate,
            "repulsion_strength": repulsion_strength,
            "negative_sample_rate": negative_sample_rate,
            "clip_value": clip_value,
            "weight_norm": weight_norm,
            "weight_power": weight_power,
            "init": init if isinstance(init, str) else "custom",
            "init_kernel": valid_init_kernel,
            "backend": chosen_backend,
        },
        diagnostics=diagnostics,
    )
