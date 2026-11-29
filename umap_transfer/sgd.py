"""Option 1: Direct bipartite UMAP SGD layout optimization (adapted from uwot/umap-learn)."""

from __future__ import annotations

import inspect
from typing import Any, Literal, Optional, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.optimize import curve_fit

from .io import (
    ProjectionResult,
    compute_projection_diagnostics,
    estimate_umap_scale,
    extract_bipartite_inputs,
    extract_query_embedding_from_adata,
    pack_csr_batch,
    store_in_query_adata,
)
from .irls import initialize_query_embedding, project_umap_irls


BackendType = Literal["auto", "numpy", "numba", "umap"]
WeightNormType = Literal["row_max", "global_max", "none"]
SGDInitType = Union[
    Literal["irls", "kde_mode", "medoid", "top_neighbor", "weighted_mean", "query_obsm"],
    np.ndarray,
]


def find_ab_params(spread: float = 1.0, min_dist: float = 0.1) -> Tuple[float, float]:
    """Fit UMAP curve parameters ``(a, b)`` for ``q(d) = 1 / (1 + a * d^(2b))``.

    Matches the exact curve-fitting procedure used in ``umap-learn`` and ``uwot``.
    Common defaults:
    - ``umap-learn`` / ``uwot``: ``spread=1.0, min_dist=0.1`` -> ``(a≈1.577, b≈0.895)``
    - ``scanpy.tl.umap``: ``spread=1.0, min_dist=0.5`` -> ``(a≈0.583, b≈1.334)``
    """
    if spread <= 0:
        raise ValueError(f"`spread` must be positive, got {spread}.")
    if min_dist < 0:
        raise ValueError(f"`min_dist` must be non-negative, got {min_dist}.")

    def curve(x: np.ndarray, a: float, b: float) -> np.ndarray:
        return 1.0 / (1.0 + a * np.power(x, 2.0 * b))

    xv = np.linspace(0.0, spread * 3.0, 300)
    yv = np.zeros(xv.shape, dtype=np.float64)
    yv[xv < min_dist] = 1.0
    yv[xv >= min_dist] = np.exp(-(xv[xv >= min_dist] - min_dist) / spread)
    params, _ = curve_fit(curve, xv, yv)
    return float(params[0]), float(params[1])


def make_epochs_per_sample(weights: np.ndarray, n_epochs: int) -> np.ndarray:
    """Convert positive edge weights into UMAP's ``epochs_per_sample`` schedule."""
    result = np.full(weights.shape, -1.0, dtype=np.float64)
    if weights.size == 0:
        return result
    max_w = float(np.max(weights))
    if max_w <= 0.0:
        return result
    n_samples = n_epochs * (weights / max_w)
    pos = n_samples > 0.0
    result[pos] = float(n_epochs) / n_samples[pos]
    return result


def _normalize_bipartite_weights(
    W: sparse.csr_matrix,
    weight_norm: WeightNormType,
) -> sparse.csr_matrix:
    """Normalize bipartite weights prior to computing ``epochs_per_sample``."""
    W_out = W.copy()
    if W_out.nnz == 0 or weight_norm == "none":
        return W_out

    if weight_norm == "row_max":
        row_max = np.asarray(W_out.max(axis=1).toarray()).ravel()
        inv = np.zeros_like(row_max)
        pos = row_max > 0.0
        inv[pos] = 1.0 / row_max[pos]
        W_out = (sparse.diags(inv) @ W_out).tocsr()
        return W_out

    if weight_norm == "global_max":
        max_w = float(W_out.data.max())
        if max_w > 0.0:
            W_out.data = W_out.data / max_w
        return W_out

    raise ValueError(
        f"Unknown weight_norm='{weight_norm}'. Expected 'row_max', 'global_max', or 'none'."
    )


def _optimize_bipartite_numpy(
    head_embedding: np.ndarray,
    tail_embedding: np.ndarray,
    W: sparse.csr_matrix,
    *,
    n_epochs: int,
    a: float,
    b: float,
    gamma: float,
    initial_alpha: float,
    negative_sample_rate: float,
    clip_value: float,
    batch_size: int,
    random_state: Optional[int],
) -> np.ndarray:
    """Exact fixed-reference bipartite UMAP SGD vectorized across query cells in pure NumPy.

    Because ``tail_embedding`` (the reference UMAP) is held fixed, every query cell
    evolves independently. Processing neighbor slots ``0 .. k_batch - 1`` in shuffled
    order updates all active query cells in parallel with zero race conditions and
    exact per-cell sequential SGD semantics.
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

    for start in range(0, n_query, batch_size):
        end = min(start + batch_size, n_query)
        inds, wts, valid = pack_csr_batch(W, start, end)
        k_batch = inds.shape[1]
        if k_batch == 0 or not np.any(valid):
            continue

        # Convert packed weights to epochs_per_sample using the global maximum weight
        n_samples = n_epochs * (wts / global_max_w)
        eps = np.where(n_samples > 0.0, float(n_epochs) / np.where(n_samples > 0.0, n_samples, 1.0), -1.0)
        eps_neg = eps / float(negative_sample_rate)
        next_sample = eps.copy()
        next_neg = eps_neg.copy()

        y_batch = embedding[start:end]

        for epoch in range(n_epochs):
            alpha = initial_alpha * (1.0 - float(epoch) / float(n_epochs))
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
                    grad_coeff = (-two_a_b * np.power(d2, b - 1.0)) / (1.0 + a * np.power(d2, b))
                    delta = np.clip(grad_coeff[:, None] * diff[pos_d], -clip_value, clip_value)
                    y_batch[active_idx[pos_d]] += alpha * delta

                # --- Repulsive updates (negative sampling against fixed reference) ---
                eps_neg_s = eps_neg[active_idx, slot]
                n_neg = np.floor((epoch - next_neg[active_idx, slot]) / eps_neg_s).astype(np.int64)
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
                        grad_coeff_n = two_gamma_b / ((0.001 + d2n) * (1.0 + a * np.power(d2n, b)))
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


def _try_optimize_bipartite_numba(
    head_embedding: np.ndarray,
    tail_embedding: np.ndarray,
    W: sparse.csr_matrix,
    *,
    n_epochs: int,
    a: float,
    b: float,
    gamma: float,
    initial_alpha: float,
    negative_sample_rate: float,
    clip_value: float,
    random_state: Optional[int],
) -> Optional[np.ndarray]:
    """Run Numba-accelerated exact fixed-reference bipartite UMAP SGD if numba is available."""
    try:
        import numba  # type: ignore
    except ImportError:
        return None

    @numba.njit(fastmath=True)
    def _sgd_kernel(
        head_emb: np.ndarray,
        tail_emb: np.ndarray,
        head: np.ndarray,
        tail: np.ndarray,
        epochs_per_sample: np.ndarray,
        n_epochs_: int,
        a_: float,
        b_: float,
        gamma_: float,
        init_alpha_: float,
        neg_rate_: float,
        clip_val_: float,
        seed_: int,
    ) -> np.ndarray:
        np.random.seed(seed_)
        n_edges = head.shape[0]
        n_ref = tail_emb.shape[0]
        dim = head_emb.shape[1]

        epochs_per_neg = epochs_per_sample / neg_rate_
        epoch_next_sample = epochs_per_sample.copy()
        epoch_next_neg = epochs_per_neg.copy()

        for epoch in range(n_epochs_):
            alpha = init_alpha_ * (1.0 - float(epoch) / float(n_epochs_))
            for edge in range(n_edges):
                if epoch_next_sample[edge] <= epoch:
                    i = head[edge]
                    j = tail[edge]

                    dist_sq = 0.0
                    for d in range(dim):
                        diff = head_emb[i, d] - tail_emb[j, d]
                        dist_sq += diff * diff

                    if dist_sq > 0.0:
                        grad_coeff = (-2.0 * a_ * b_ * (dist_sq ** (b_ - 1.0))) / (
                            1.0 + a_ * (dist_sq ** b_)
                        )
                        for d in range(dim):
                            g = grad_coeff * (head_emb[i, d] - tail_emb[j, d])
                            if g > clip_val_:
                                g = clip_val_
                            elif g < -clip_val_:
                                g = -clip_val_
                            head_emb[i, d] += g * alpha

                    epoch_next_sample[edge] += epochs_per_sample[edge]

                    n_neg = int((epoch - epoch_next_neg[edge]) / epochs_per_neg[edge])
                    for _ in range(n_neg):
                        k = np.random.randint(0, n_ref)
                        dist_sq_n = 0.0
                        for d in range(dim):
                            diff_n = head_emb[i, d] - tail_emb[k, d]
                            dist_sq_n += diff_n * diff_n
                        if dist_sq_n > 0.0:
                            grad_coeff_n = (2.0 * gamma_ * b_) / (
                                (0.001 + dist_sq_n) * (1.0 + a_ * (dist_sq_n ** b_))
                            )
                            for d in range(dim):
                                g_n = grad_coeff_n * (head_emb[i, d] - tail_emb[k, d])
                                if g_n > clip_val_:
                                    g_n = clip_val_
                                elif g_n < -clip_val_:
                                    g_n = -clip_val_
                                head_emb[i, d] += g_n * alpha

                    epoch_next_neg[edge] += n_neg * epochs_per_neg[edge]

        return head_emb

    coo = W.tocoo()
    if coo.nnz == 0:
        return head_embedding.astype(np.float64, copy=True)

    epochs_per_sample = make_epochs_per_sample(coo.data, n_epochs)
    seed = 0 if random_state is None else int(random_state) & 0x7FFFFFFF

    return _sgd_kernel(
        head_embedding.astype(np.float64, copy=True),
        tail_embedding.astype(np.float64, copy=False),
        coo.row.astype(np.int64),
        coo.col.astype(np.int64),
        epochs_per_sample,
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
    head_embedding: np.ndarray,
    tail_embedding: np.ndarray,
    W: sparse.csr_matrix,
    *,
    n_epochs: int,
    a: float,
    b: float,
    gamma: float,
    initial_alpha: float,
    negative_sample_rate: float,
    random_state: Optional[int],
) -> Optional[np.ndarray]:
    """Delegate to ``umap.layouts.optimize_layout_euclidean`` with ``move_other=False``."""
    try:
        from umap.layouts import optimize_layout_euclidean  # type: ignore
    except ImportError:
        return None

    sig = inspect.signature(optimize_layout_euclidean)
    supports_move_other = "move_other" in sig.parameters
    # Guard against older umap-learn inferring move_other = (n_query == n_ref)
    if not supports_move_other and head_embedding.shape[0] == tail_embedding.shape[0]:
        return None

    coo = W.tocoo()
    if coo.nnz == 0:
        return head_embedding.astype(np.float64, copy=True)

    epochs_per_sample = make_epochs_per_sample(coo.data, n_epochs)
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
        coo.row.astype(np.int32),
        coo.col.astype(np.int32),
        int(n_epochs),
        int(tail_embedding.shape[0]),
        epochs_per_sample,
        float(a),
        float(b),
        rng_state,
        **kwargs,
    )
    return np.asarray(out, dtype=np.float64)


def project_umap_sgd(
    source: Any,
    ref_umap: Optional[Any] = None,
    *,
    ref_adata: Optional[Any] = None,
    query_adata: Optional[Any] = None,
    min_dist: float = 0.1,
    spread: float = 1.0,
    a: Optional[float] = None,
    b: Optional[float] = None,
    auto_scale: bool = False,
    n_epochs: int = 100,
    learning_rate: float = 1.0,
    repulsion_strength: float = 1.0,
    negative_sample_rate: float = 5.0,
    clip_value: float = 4.0,
    init: SGDInitType = "irls",
    init_obsm_key: Optional[str] = None,
    init_sigma: Optional[float] = None,
    init_kernel: Literal["cauchy", "gaussian", "umap", "l1"] = "cauchy",
    weight_norm: WeightNormType = "row_max",
    weight_power: float = 1.0,
    backend: BackendType = "auto",
    batch_size: int = 4096,
    obsm_key: str = "X_umap",
    matrix_attr: Optional[str] = None,
    key_added: Optional[str] = None,
    return_details: bool = False,
    random_state: Optional[int] = 0,
) -> Union[np.ndarray, ProjectionResult]:
    """Project query cells onto a reference UMAP via fixed-reference UMAP SGD (Option 1).

    Adapts the out-of-sample layout optimization of ``uwot::umap_transform()`` and
    ``umap-learn``'s ``.transform()`` to operate directly on a precomputed bipartite
    weighted adjacency matrix and fixed reference UMAP coordinates (passed as arrays,
    ``AnnData`` objects, or optionally a ``CellMapper`` object) — without requiring
    raw latent vectors or a saved UMAP model.

    Compared to stock ``umap_transform``, defaults to robust mode-seeking initialization
    (``init="irls"`` or ``"kde_mode"``) so query cells with outlier or split neighbors
    start inside their dominant 2D cluster rather than in empty space.

    Parameters
    ----------
    source : scipy.sparse.spmatrix or np.ndarray or CellMapper
        A ``(n_query, n_ref)`` bipartite weighted adjacency matrix (or optionally a
        fitted ``CellMapper``-like object).
    ref_umap : np.ndarray or AnnData, optional
        Reference UMAP coordinates of shape ``(n_ref, n_dims)``, or a reference
        ``AnnData`` object (reads ``.obsm[obsm_key]``). Alternative to ``ref_adata``.
    ref_adata : AnnData, optional
        Reference ``AnnData`` object containing ``.obsm[obsm_key]``.
    query_adata : AnnData, optional
        Query ``AnnData`` object. Used for validating ``n_obs``, reading initial
        coordinates when ``init="query_obsm"`` or ``init_obsm_key`` is set, and
        storing results in ``query_adata.obsm[key_added]``.
    min_dist : float, default=0.1
        UMAP ``min_dist`` parameter used to fit ``(a, b)``. Match the reference UMAP
        setting (typically ``0.1`` for ``uwot``/``umap-learn``, ``0.5`` for Scanpy).
    spread : float, default=1.0
        UMAP ``spread`` parameter used to fit ``(a, b)``.
    a, b : float, optional
        Explicit UMAP curve parameters; overrides ``(spread, min_dist)`` when provided.
    auto_scale : bool, default=False
        If ``True``, temporarily rescales coordinates so the local 2D neighborhood
        scale of ``ref_umap`` matches native UMAP unit scale during SGD, then scales
        back. Useful when ``ref_umap`` has been rescaled to non-standard units
        (e.g., ``[0, 1]`` or ``[-100, 100]``).
    n_epochs : int, default=100
        Number of SGD optimization epochs (``uwot::umap_transform`` typically uses
        ~1/3 of training epochs, i.e., 60–100).
    learning_rate : float, default=1.0
        Initial SGD learning rate ``alpha`` (decays linearly to 0 over ``n_epochs``).
    repulsion_strength : float, default=1.0
        Weight ``gamma`` on repulsive (negative-sampling) updates.
    negative_sample_rate : float, default=5.0
        Number of random reference negative samples per positive edge sample.
    clip_value : float, default=4.0
        Per-coordinate gradient clipping bound (UMAP default is ``4.0``).
    init : {"irls", "kde_mode", "medoid", "top_neighbor", "weighted_mean", "query_obsm"} or array-like, default="irls"
        Initialization strategy before SGD refinement. ``"query_obsm"`` reads initial
        coordinates from ``query_adata.obsm[init_obsm_key or obsm_key]``.
    init_obsm_key : str, optional
        Key in ``query_adata.obsm`` containing initial query coordinates (e.g., an
        existing linear projection). Setting this automatically initializes from
        ``query_adata.obsm[init_obsm_key]`` unless an array is passed to ``init``.
    init_sigma : float, optional
        Spatial bandwidth used for ``init="irls"`` or ``init="kde_mode"``. Estimated
        automatically if ``None``.
    init_kernel : {"cauchy", "gaussian", "umap", "l1"}, default="cauchy"
        Kernel used by ``init="irls"`` or ``init="kde_mode"``.
    weight_norm : {"row_max", "global_max", "none"}, default="row_max"
        Edge weight normalization before computing ``epochs_per_sample``.
        ``"row_max"`` sets each query cell's strongest neighbor weight to ``1.0``,
        matching UMAP's fuzzy simplicial set scaling.
    weight_power : float, default=1.0
        Optional exponent applied to input bipartite weights.
    backend : {"auto", "numpy", "numba", "umap"}, default="auto"
        SGD execution backend. ``"auto"`` uses ``"numba"`` if installed, else
        ``"umap"`` if compatible, else the vectorized pure-NumPy backend.
    batch_size : int, default=4096
        Query batch size used by the pure-NumPy backend and initialization.
    obsm_key : str, default="X_umap"
        Key in ``ref_adata.obsm`` (and default key in ``query_adata.obsm`` when
        ``init="query_obsm"``).
    matrix_attr : str, optional
        Explicit attribute name when extracting the matrix from a wrapper object.
    key_added : str, optional
        If provided, writes projected coordinates to ``query_adata.obsm[key_added]``.
    return_details : bool, default=False
        If ``True``, return a :class:`ProjectionResult` with diagnostics.
    random_state : int, optional
        Random seed for reproducible negative sampling and scale estimation.

    Returns
    -------
    np.ndarray or ProjectionResult
        Projected query coordinates of shape ``(n_query, n_dims)``, or a
        :class:`ProjectionResult` when ``return_details=True``.
    """
    if n_epochs < 0:
        raise ValueError(f"`n_epochs` must be non-negative, got {n_epochs}.")
    if negative_sample_rate <= 0:
        raise ValueError(
            f"`negative_sample_rate` must be positive, got {negative_sample_rate}."
        )

    W, ref_coords, resolved_query_adata = extract_bipartite_inputs(
        source,
        ref_umap,
        ref_adata=ref_adata,
        query_adata=query_adata,
        obsm_key=obsm_key,
        matrix_attr=matrix_attr,
        weight_power=weight_power,
    )
    if key_added is not None and resolved_query_adata is None:
        raise ValueError(
            f"`key_added='{key_added}'` requires `query_adata` (or a CellMapper object with `.query`)."
        )

    sigma_val = (
        float(init_sigma)
        if init_sigma is not None
        else estimate_umap_scale(ref_coords, W, random_state=random_state)
    )

    if a is None or b is None:
        a_fit, b_fit = find_ab_params(spread=spread, min_dist=min_dist)
        a_val = a_fit if a is None else float(a)
        b_val = b_fit if b is None else float(b)
    else:
        a_val, b_val = float(a), float(b)

    # 1. Initialize query coordinates
    use_query_obsm = (isinstance(init, str) and init == "query_obsm") or (
        init_obsm_key is not None and isinstance(init, str)
    )
    if use_query_obsm:
        q_key = init_obsm_key if init_obsm_key is not None else obsm_key
        init_resolved = extract_query_embedding_from_adata(
            resolved_query_adata, obsm_key=q_key
        )
        y_init = initialize_query_embedding(
            W,
            ref_coords,
            init=init_resolved,
            sigma=sigma_val,
            kernel=init_kernel,
            batch_size=min(batch_size, 2048),
        )
    elif isinstance(init, str) and init == "irls":
        y_init = project_umap_irls(
            W,
            ref_coords,
            kernel=init_kernel,
            sigma=sigma_val,
            init="kde_mode",
            max_iter=10,
            batch_size=min(batch_size, 2048),
            return_details=False,
            random_state=random_state,
        )
    else:
        y_init = initialize_query_embedding(
            W,
            ref_coords,
            init=init,
            sigma=sigma_val,
            kernel=init_kernel,
            batch_size=min(batch_size, 2048),
        )

    # 2. Optional rescaling for non-standard UMAP coordinate units
    coord_scale = 1.0
    if auto_scale:
        local_r = estimate_umap_scale(
            ref_coords, W, sigma_mult=1.0, random_state=random_state
        )
        # Map typical intra-neighborhood radius to ~0.5 in native spread=1.0 UMAP units
        coord_scale = max(local_r / 0.5, 1e-12)

    ref_work = ref_coords / coord_scale
    init_work = y_init / coord_scale

    # 3. Normalize edge weights for balanced per-cell SGD sampling
    W_sgd = _normalize_bipartite_weights(W, weight_norm=weight_norm)

    # 4. Run fixed-reference bipartite SGD
    chosen_backend = backend
    emb_work: Optional[np.ndarray] = None

    if backend == "auto":
        emb_work = _try_optimize_bipartite_numba(
            init_work,
            ref_work,
            W_sgd,
            n_epochs=n_epochs,
            a=a_val,
            b=b_val,
            gamma=repulsion_strength,
            initial_alpha=learning_rate,
            negative_sample_rate=negative_sample_rate,
            clip_value=clip_value,
            random_state=random_state,
        )
        if emb_work is not None:
            chosen_backend = "numba"
        else:
            emb_work = _try_optimize_bipartite_umap(
                init_work,
                ref_work,
                W_sgd,
                n_epochs=n_epochs,
                a=a_val,
                b=b_val,
                gamma=repulsion_strength,
                initial_alpha=learning_rate,
                negative_sample_rate=negative_sample_rate,
                random_state=random_state,
            )
            if emb_work is not None:
                chosen_backend = "umap"
            else:
                chosen_backend = "numpy"
                emb_work = _optimize_bipartite_numpy(
                    init_work,
                    ref_work,
                    W_sgd,
                    n_epochs=n_epochs,
                    a=a_val,
                    b=b_val,
                    gamma=repulsion_strength,
                    initial_alpha=learning_rate,
                    negative_sample_rate=negative_sample_rate,
                    clip_value=clip_value,
                    batch_size=batch_size,
                    random_state=random_state,
                )
    elif backend == "numba":
        emb_work = _try_optimize_bipartite_numba(
            init_work,
            ref_work,
            W_sgd,
            n_epochs=n_epochs,
            a=a_val,
            b=b_val,
            gamma=repulsion_strength,
            initial_alpha=learning_rate,
            negative_sample_rate=negative_sample_rate,
            clip_value=clip_value,
            random_state=random_state,
        )
        if emb_work is None:
            raise ImportError(
                "backend='numba' requested, but `numba` is not installed."
            )
    elif backend == "umap":
        emb_work = _try_optimize_bipartite_umap(
            init_work,
            ref_work,
            W_sgd,
            n_epochs=n_epochs,
            a=a_val,
            b=b_val,
            gamma=repulsion_strength,
            initial_alpha=learning_rate,
            negative_sample_rate=negative_sample_rate,
            random_state=random_state,
        )
        if emb_work is None:
            raise ImportError(
                "backend='umap' requested, but a compatible `umap-learn` installation "
                "was not found (or `move_other=False` is unsupported with n_query == n_ref)."
            )
    elif backend == "numpy":
        emb_work = _optimize_bipartite_numpy(
            init_work,
            ref_work,
            W_sgd,
            n_epochs=n_epochs,
            a=a_val,
            b=b_val,
            gamma=repulsion_strength,
            initial_alpha=learning_rate,
            negative_sample_rate=negative_sample_rate,
            clip_value=clip_value,
            batch_size=batch_size,
            random_state=random_state,
        )
    else:
        raise ValueError(
            f"Unknown backend='{backend}'. Expected 'auto', 'numpy', 'numba', or 'umap'."
        )

    projected = emb_work * coord_scale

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
        sigma=sigma_val,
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
            "weight_norm": weight_norm,
            "weight_power": weight_power,
            "init": init if isinstance(init, str) else "custom",
            "backend": chosen_backend,
        },
        diagnostics=diagnostics,
    )
