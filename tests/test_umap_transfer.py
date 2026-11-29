"""Pytest test suite for umap_transfer (Option 1 SGD and Option 2 IRLS)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import sparse

from umap_transfer import (
    ProjectionResult,
    compute_projection_diagnostics,
    estimate_umap_scale,
    extract_bipartite_inputs,
    find_ab_params,
    initialize_query_embedding,
    linear_weighted_average,
    make_epochs_per_sample,
    project_umap,
    project_umap_irls,
    project_umap_sgd,
)

FloatArray = NDArray[np.float64]


@dataclass
class MockAnnData:
    """Lightweight typed AnnData-like container for testing."""

    n_obs: int
    obsm: dict[str, Any] = field(default_factory=dict)


@dataclass
class MockMappingOperator:
    matrix: sparse.csr_matrix


@dataclass
class MockCellMapperDirect:
    mapping_matrix: sparse.csr_matrix
    reference: MockAnnData | None
    query: MockAnnData


@dataclass
class MockCellMapperOperator:
    mapping_operator: MockMappingOperator
    reference: MockAnnData | None
    query: MockAnnData


def _make_two_cluster_outlier_case(
    seed: int = 42,
) -> tuple[sparse.csr_matrix, FloatArray]:
    """Build two separated reference clusters with clean and outlier query cells."""
    rng = np.random.default_rng(seed)
    n_per_cluster = 150
    c1 = rng.normal(loc=[-8.0, 0.0], scale=0.6, size=(n_per_cluster, 2))
    c2 = rng.normal(loc=[8.0, 0.0], scale=0.6, size=(n_per_cluster, 2))
    ref_umap = np.vstack([c1, c2]).astype(np.float64)

    n_query = 40
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for i in range(n_query):
        if i < 20:
            nbrs = rng.choice(n_per_cluster, size=15, replace=False)
            wts = np.linspace(1.0, 0.3, 15)
        else:
            inliers = rng.choice(n_per_cluster, size=12, replace=False)
            outliers = n_per_cluster + rng.choice(n_per_cluster, size=3, replace=False)
            nbrs = np.concatenate([inliers, outliers])
            wts = np.full(15, 1.0)
        wts = wts / wts.sum()
        rows.extend([i] * len(nbrs))
        cols.extend(nbrs.tolist())
        data.extend(wts.tolist())

    W = sparse.csr_matrix((data, (rows, cols)), shape=(n_query, ref_umap.shape[0]))
    return W, ref_umap


@pytest.fixture
def two_cluster_case() -> tuple[sparse.csr_matrix, FloatArray]:
    return _make_two_cluster_outlier_case(seed=42)


# ---------------------------------------------------------------------------
# Input Extraction, AnnData & CellMapper API
# ---------------------------------------------------------------------------


def test_matrix_and_cellmapper_equivalence(
    two_cluster_case: tuple[sparse.csr_matrix, FloatArray],
) -> None:
    W, ref_umap = two_cluster_case

    emb_mat = project_umap_irls(W, ref_umap, kernel="cauchy")

    ref_ad = MockAnnData(ref_umap.shape[0], {"X_umap": ref_umap.copy()})
    q_ad1 = MockAnnData(W.shape[0])
    cmap1 = MockCellMapperDirect(mapping_matrix=W, reference=ref_ad, query=q_ad1)
    emb_cm1 = project_umap_irls(cmap1, kernel="cauchy", key_added="X_umap_irls")
    np.testing.assert_allclose(emb_mat, emb_cm1)
    np.testing.assert_allclose(q_ad1.obsm["X_umap_irls"], emb_mat)

    q_ad2 = MockAnnData(W.shape[0])
    cmap2 = MockCellMapperOperator(
        mapping_operator=MockMappingOperator(matrix=W),
        reference=ref_ad,
        query=q_ad2,
    )
    emb_cm2 = project_umap_irls(cmap2, kernel="cauchy")
    np.testing.assert_allclose(emb_mat, emb_cm2)

    emb_dense = project_umap_irls(W.toarray(), ref_umap, kernel="cauchy")
    np.testing.assert_allclose(emb_mat, emb_dense)


def test_self_mapping_cellmapper() -> None:
    rng = np.random.default_rng(0)
    ref_umap = rng.normal(size=(30, 2)).astype(np.float64)
    W = sparse.eye(30, format="csr")
    ad = MockAnnData(30, {"X_umap": ref_umap.copy()})
    cmap = MockCellMapperDirect(mapping_matrix=W, reference=None, query=ad)
    emb = project_umap_irls(cmap)
    np.testing.assert_allclose(emb, ref_umap)


def test_anndata_plus_bipartite_matrix_api() -> None:
    W, ref_umap = _make_two_cluster_outlier_case(seed=13)
    y_linear = linear_weighted_average(W, ref_umap)
    ref_adata = MockAnnData(ref_umap.shape[0], {"X_umap": ref_umap.copy()})
    query_adata = MockAnnData(W.shape[0], {"X_umap_linear": y_linear.copy()})

    emb_irls_raw = project_umap_irls(W, ref_umap, kernel="cauchy")
    emb_sgd_raw = project_umap_sgd(W, ref_umap, n_epochs=60, random_state=7)

    emb_irls_ad = project_umap_irls(
        W,
        ref_adata=ref_adata,
        query_adata=query_adata,
        obsm_key="X_umap",
        key_added="X_umap_irls",
    )
    np.testing.assert_allclose(emb_irls_ad, emb_irls_raw)
    np.testing.assert_allclose(query_adata.obsm["X_umap_irls"], emb_irls_raw)

    emb_sgd_ad = project_umap_sgd(
        W,
        ref_adata,
        query_adata=query_adata,
        obsm_key="X_umap",
        n_epochs=60,
        key_added="X_umap_sgd",
        random_state=7,
    )
    np.testing.assert_allclose(emb_sgd_ad, emb_sgd_raw)
    np.testing.assert_allclose(query_adata.obsm["X_umap_sgd"], emb_sgd_raw)

    emb_sgd_init = project_umap(
        W,
        ref_adata=ref_adata,
        query_adata=query_adata,
        method="sgd",
        obsm_key="X_umap",
        init_obsm_key="X_umap_linear",
        n_epochs=60,
        key_added="X_umap_sgd_from_lin",
        random_state=7,
    )
    emb_sgd_init_raw = project_umap_sgd(
        W, ref_umap, init=y_linear, n_epochs=60, random_state=7
    )
    np.testing.assert_allclose(emb_sgd_init, emb_sgd_init_raw)
    np.testing.assert_allclose(
        query_adata.obsm["X_umap_sgd_from_lin"], emb_sgd_init_raw
    )


def test_sparse_formats_and_duplicate_deduplication() -> None:
    """csr_array, csc_matrix, coo_matrix, and duplicate entries behave identically."""
    rng = np.random.default_rng(19)
    ref_umap = rng.normal(size=(40, 2)).astype(np.float64)

    # Non-canonical CSR with duplicate (0, 5) edges: 0.4 + 0.6 = 1.0
    W_dup = sparse.csr_matrix(
        ([0.4, 0.6, 0.5, 0.5], ([0, 0, 0, 1], [5, 5, 6, 7])),
        shape=(2, 40),
    )
    W_clean = sparse.csr_matrix(
        ([1.0, 0.5, 0.5], ([0, 0, 1], [5, 6, 7])),
        shape=(2, 40),
    )

    # weight_power=2.0 must see (0.4 + 0.6)^2 = 1.0, NOT 0.4^2 + 0.6^2 = 0.52
    emb_dup = project_umap_irls(W_dup, ref_umap, weight_power=2.0)
    emb_clean = project_umap_irls(W_clean, ref_umap, weight_power=2.0)
    np.testing.assert_allclose(emb_dup, emb_clean)

    # Modern SciPy sparse arrays (csr_array / csc_array) must work with SGD too
    W_arr = sparse.csr_array(W_clean)
    W_csc = W_clean.tocsc()
    W_coo = W_clean.tocoo()
    ref_sgd = project_umap_sgd(W_clean, ref_umap, n_epochs=20, random_state=3)
    np.testing.assert_allclose(
        project_umap_sgd(W_arr, ref_umap, n_epochs=20, random_state=3), ref_sgd
    )
    np.testing.assert_allclose(
        project_umap_sgd(W_csc, ref_umap, n_epochs=20, random_state=3), ref_sgd
    )
    np.testing.assert_allclose(
        project_umap_sgd(W_coo, ref_umap, n_epochs=20, random_state=3), ref_sgd
    )


def test_variable_k_and_zero_degree_rows_single_warning() -> None:
    rng = np.random.default_rng(1)
    ref_umap = rng.normal(size=(50, 2)).astype(np.float64)
    rows = [0, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3]
    cols = [5, 0, 1, 2, 3, 4, 5, 6, 10, 11, 12]
    data = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.5, 0.3, 0.2]
    W = sparse.csr_matrix((data, (rows, cols)), shape=(4, 50))

    with pytest.warns(
        UserWarning, match="no positive-weight reference neighbors"
    ) as rec1:
        res_irls = project_umap_irls(W, ref_umap, return_details=True)
    assert len(rec1) == 1

    # Default init="irls" in SGD must NOT emit duplicate warnings
    with pytest.warns(
        UserWarning, match="no positive-weight reference neighbors"
    ) as rec2:
        res_sgd = project_umap_sgd(W, ref_umap, n_epochs=40, return_details=True)
    assert len(rec2) == 1

    assert np.all(np.isnan(res_irls.embedding[1]))
    assert np.all(np.isnan(res_sgd.embedding[1]))
    assert np.all(np.isfinite(res_irls.embedding[[0, 2, 3]]))
    assert np.all(np.isfinite(res_sgd.embedding[[0, 2, 3]]))
    np.testing.assert_allclose(res_irls.embedding[0], ref_umap[5])

    # Custom init on zero-degree row must STILL yield NaN in both IRLS and SGD
    custom_init = np.zeros((4, 2), dtype=np.float64)
    with pytest.warns(UserWarning):
        y_irls_c = project_umap_irls(W, ref_umap, init=custom_init)
    with pytest.warns(UserWarning):
        y_sgd_c = project_umap_sgd(W, ref_umap, init=custom_init, n_epochs=10)
    assert np.all(np.isnan(y_irls_c[1]))
    assert np.all(np.isnan(y_sgd_c[1]))


def test_empty_query_and_3d_embeddings() -> None:
    rng = np.random.default_rng(5)
    ref_3d = rng.normal(size=(30, 3)).astype(np.float64)

    # Empty query (n_query == 0)
    W_empty = sparse.csr_matrix((0, 30), dtype=np.float64)
    assert project_umap_irls(W_empty, ref_3d).shape == (0, 3)
    assert project_umap_sgd(W_empty, ref_3d, n_epochs=10).shape == (0, 3)

    # Valid 3D projection
    W_3d = sparse.csr_matrix(
        ([0.6, 0.4, 0.5, 0.5], ([0, 0, 1, 1], [0, 1, 2, 3])),
        shape=(2, 30),
    )
    y_irls = project_umap_irls(W_3d, ref_3d, kernel="cauchy")
    y_sgd = project_umap_sgd(W_3d, ref_3d, n_epochs=20, random_state=0)
    assert y_irls.shape == (2, 3)
    assert y_sgd.shape == (2, 3)
    assert np.all(np.isfinite(y_irls))
    assert np.all(np.isfinite(y_sgd))


# ---------------------------------------------------------------------------
# Algorithmic & Numerical Correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["cauchy", "gaussian", "umap", "l1"])
def test_outlier_rejection_across_all_kernels(
    two_cluster_case: tuple[sparse.csr_matrix, FloatArray],
    kernel: Literal["cauchy", "gaussian", "umap", "l1"],
) -> None:
    W, ref_umap = two_cluster_case
    y_lin = linear_weighted_average(W, ref_umap)
    assert float(np.mean(y_lin[20:, 0])) > -5.5

    res = project_umap_irls(W, ref_umap, kernel=kernel, return_details=True)
    assert float(np.mean(res.embedding[20:, 0])) < -7.2
    assert res.effective_weights is not None
    row_sums = np.asarray(res.effective_weights.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)


def test_l1_converges_to_true_geometric_median() -> None:
    """Vardi-Zhang Weiszfeld must escape the initial vertex and hit the Fermat point."""
    # Equilateral triangle of side 1; true geometric median is centroid (0.5, sqrt(3)/6)
    ref_umap = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]],
        dtype=np.float64,
    )
    W = sparse.csr_matrix([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]])
    res = project_umap_irls(
        W,
        ref_umap,
        kernel="l1",
        sigma=1.0,
        init="kde_mode",
        max_iter=50,
        return_details=True,
    )
    expected = ref_umap.mean(axis=0)
    np.testing.assert_allclose(res.embedding[0], expected, atol=1e-4)
    assert float(res.diagnostics["effective_n_neighbors"][0]) > 2.5

    # Dominant weight >= 0.5 on vertex 0: true geometric median IS vertex 0
    W_dom = sparse.csr_matrix([[0.6, 0.2, 0.2]])
    y_dom = project_umap_irls(W_dom, ref_umap, kernel="l1", sigma=1.0, init="kde_mode")
    np.testing.assert_allclose(y_dom[0], ref_umap[0], atol=1e-6)


@pytest.mark.parametrize("b_val", [0.5, 0.9, 1.334])
def test_umap_kernel_converges_across_b_regimes(b_val: float) -> None:
    """kernel='umap' must converge cleanly without oscillating across b regimes."""
    ref_umap = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    W = sparse.csr_matrix([[0.5, 0.5]])
    a_val = 1.0 / (1.0 ** (2.0 * b_val))

    # Starting directly on vertex 0 (d=0), b > 1 previously oscillated 0 <-> 1
    y = project_umap_irls(
        W,
        ref_umap,
        kernel="umap",
        sigma=1.0,
        a=a_val,
        b=b_val,
        init=np.array([[0.0, 0.0]]),
        max_iter=50,
    )
    if b_val >= 0.9:
        np.testing.assert_allclose(y[0], [0.5, 0.0], atol=1e-2)
    else:
        assert np.all(np.isfinite(y))
        assert 0.0 <= y[0, 0] <= 1.0


def test_split_cluster_55_45_snaps_to_dominant_mode() -> None:
    rng = np.random.default_rng(7)
    c1 = rng.normal(loc=[-10.0, 0.0], scale=0.6, size=(100, 2))
    c2 = rng.normal(loc=[10.0, 0.0], scale=0.6, size=(100, 2))
    bg = np.vstack(
        [
            rng.normal(loc=[0.0, 10.0 + 4.0 * k], scale=0.6, size=(100, 2))
            for k in range(8)
        ]
    )
    ref_umap = np.vstack([c1, c2, bg])

    cols = list(range(11)) + list(range(100, 109))
    data = [0.55 / 11] * 11 + [0.45 / 9] * 9
    W = sparse.csr_matrix((data, ([0] * 20, cols)), shape=(1, ref_umap.shape[0]))

    assert float(linear_weighted_average(W, ref_umap)[0, 0]) > -2.5
    y_irls = project_umap_irls(W, ref_umap, kernel="cauchy", sigma=1.5)
    y_sgd = project_umap_sgd(W, ref_umap, n_epochs=80, init_sigma=1.5, random_state=0)
    assert float(y_irls[0, 0]) < -9.0
    assert float(y_sgd[0, 0]) < -9.0


@pytest.mark.parametrize("scale", [0.01, 100.0])
def test_scale_invariance(
    two_cluster_case: tuple[sparse.csr_matrix, FloatArray],
    scale: float,
) -> None:
    W, ref_umap = two_cluster_case
    base_irls = project_umap_irls(W, ref_umap, kernel="cauchy", random_state=0)
    base_umap = project_umap_irls(W, ref_umap, kernel="umap", random_state=0)
    base_sgd = project_umap_sgd(
        W, ref_umap, auto_scale=True, n_epochs=60, random_state=0
    )

    scaled_irls = project_umap_irls(
        W, ref_umap * scale, kernel="cauchy", random_state=0
    )
    scaled_umap = project_umap_irls(W, ref_umap * scale, kernel="umap", random_state=0)
    scaled_sgd = project_umap_sgd(
        W, ref_umap * scale, auto_scale=True, n_epochs=60, random_state=0
    )

    np.testing.assert_allclose(scaled_irls / scale, base_irls, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(scaled_umap / scale, base_umap, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(scaled_sgd / scale, base_sgd, rtol=1e-3, atol=1e-3)


def test_sgd_n_epochs_1_and_weight_norm_none_and_neg_rate_lt_1() -> None:
    """Verify n_epochs=1 updates, weight_norm='none' vs global_max, and neg_rate<1."""
    rng = np.random.default_rng(21)
    ref_umap = rng.normal(scale=2.0, size=(80, 2)).astype(np.float64)
    W = sparse.csr_matrix(
        ([0.1, 0.05, 0.1, 0.05], ([0, 0, 1, 1], [0, 1, 2, 3])),
        shape=(2, 80),
    )
    y0 = np.array([[5.0, 5.0], [-5.0, -5.0]], dtype=np.float64)

    # n_epochs == 0 must be exact identity
    y_ep0 = project_umap_sgd(W, ref_umap, init=y0, n_epochs=0, backend="numpy")
    np.testing.assert_allclose(y_ep0, y0)

    # n_epochs == 1 must perform real updates (not a no-op!)
    y_ep1 = project_umap_sgd(
        W, ref_umap, init=y0, n_epochs=1, backend="numpy", random_state=0
    )
    assert not np.allclose(y_ep1, y0)

    # weight_norm='none' uses raw weights (0.1 -> ~4 updates) vs global_max (40 updates)
    y_none = project_umap_sgd(
        W,
        ref_umap,
        init=y0,
        n_epochs=40,
        weight_norm="none",
        backend="numpy",
        random_state=0,
    )
    y_gmax = project_umap_sgd(
        W,
        ref_umap,
        init=y0,
        n_epochs=40,
        weight_norm="global_max",
        backend="numpy",
        random_state=0,
    )
    assert not np.allclose(y_none, y_gmax)

    # negative_sample_rate < 1.0 must run cleanly without schedule corruption
    y_low_neg = project_umap_sgd(
        W,
        ref_umap,
        init=y0,
        n_epochs=30,
        negative_sample_rate=0.5,
        backend="numpy",
        random_state=0,
    )
    assert np.all(np.isfinite(y_low_neg))

    # Tiny underflowing edge must not blow up or fire every epoch
    W_tiny = sparse.csr_matrix(
        ([1.0, 1e-320], ([0, 0], [0, 79])),
        shape=(1, 80),
    )
    y_tiny = project_umap_sgd(W_tiny, ref_umap, n_epochs=20, random_state=0)
    assert np.all(np.isfinite(y_tiny))


def test_init_strategies_and_query_obsm(
    two_cluster_case: tuple[sparse.csr_matrix, FloatArray],
) -> None:
    W, ref_umap = two_cluster_case
    y_cm = linear_weighted_average(W, ref_umap)
    ref_ad = MockAnnData(ref_umap.shape[0], {"X_umap": ref_umap.copy()})
    q_ad = MockAnnData(W.shape[0], {"X_umap": y_cm.copy()})

    for strategy in ("kde_mode", "medoid", "top_neighbor", "weighted_mean"):
        y_init = initialize_query_embedding(
            W, ref_umap, init=strategy, max_init_neighbors=8
        )
        assert y_init.shape == (W.shape[0], 2)
        assert np.all(np.isfinite(y_init))

    # Array-like list and init="query_obsm"
    y_irls_arr = project_umap_irls(W, ref_umap, init=y_cm)
    y_irls_list = project_umap_irls(W, ref_umap, init=y_cm.tolist())
    y_irls_q = project_umap_irls(
        W, ref_adata=ref_ad, query_adata=q_ad, init="query_obsm"
    )
    np.testing.assert_allclose(y_irls_arr, y_irls_list)
    np.testing.assert_allclose(y_irls_arr, y_irls_q)


def test_multi_batch_consistency(
    two_cluster_case: tuple[sparse.csr_matrix, FloatArray],
) -> None:
    W, ref_umap = two_cluster_case
    y_one = project_umap_irls(W, ref_umap, batch_size=1024)
    y_many = project_umap_irls(W, ref_umap, batch_size=7)
    np.testing.assert_allclose(y_one, y_many)


def test_helpers_and_reproducibility(
    two_cluster_case: tuple[sparse.csr_matrix, FloatArray],
) -> None:
    W, ref_umap = two_cluster_case

    scale = estimate_umap_scale(ref_umap, W, sigma_mult=2.0, random_state=0)
    assert scale > 0.0
    assert estimate_umap_scale(ref_umap[:1], sigma_mult=3.0) == 3.0

    eps = make_epochs_per_sample(np.array([1.0, 0.5, 0.0]), 100)
    np.testing.assert_allclose(eps, [1.0, 2.0, -1.0])
    eps_raw = make_epochs_per_sample(np.array([0.5, 0.25]), 100, normalize=False)
    np.testing.assert_allclose(eps_raw, [2.0, 4.0])

    a, b = find_ab_params(spread=1.0, min_dist=0.1)
    assert a == pytest.approx(1.577, abs=1e-2)
    assert b == pytest.approx(0.895, abs=1e-2)
    a_sc, b_sc = find_ab_params(spread=1.0, min_dist=0.5)
    assert a_sc == pytest.approx(0.583, abs=1e-2)
    assert b_sc == pytest.approx(1.334, abs=1e-2)

    y1 = project_umap(W, ref_umap, method="sgd", n_epochs=40, random_state=123)
    y2 = project_umap(W, ref_umap, method="sgd", n_epochs=40, random_state=123)
    np.testing.assert_allclose(y1, y2)

    diag = compute_projection_diagnostics(W, ref_umap, y1)
    assert set(diag.keys()) == {
        "outlier_weight_fraction",
        "neighbor_spread",
        "shift_from_linear",
        "effective_n_neighbors",
        "sigma",
    }

    res = project_umap(W, ref_umap, method="irls", return_details=True)
    assert isinstance(res, ProjectionResult)
    assert res.method == "irls"


# ---------------------------------------------------------------------------
# Validation & Error Handling
# ---------------------------------------------------------------------------


def test_validation_errors(
    two_cluster_case: tuple[sparse.csr_matrix, FloatArray],
) -> None:
    W, ref_umap = two_cluster_case
    ref_ad = MockAnnData(ref_umap.shape[0], {"X_umap": ref_umap.copy()})
    q_ad = MockAnnData(W.shape[0], {"X_umap": linear_weighted_average(W, ref_umap)})

    with pytest.raises(ValueError, match="Either `ref_umap` or `ref_adata`"):
        extract_bipartite_inputs(W, None)
    with pytest.raises(ValueError, match="Pass either `ref_umap` or `ref_adata`"):
        extract_bipartite_inputs(W, ref_umap, ref_adata=ref_ad)
    with pytest.raises(ValueError, match="transposed"):
        extract_bipartite_inputs(W.T, ref_umap)
    with pytest.raises(ValueError, match="n_dims >= 1"):
        extract_bipartite_inputs(W, np.empty((ref_umap.shape[0], 0)))
    with pytest.raises(ValueError, match="Incompatible query size"):
        extract_bipartite_inputs(
            W, ref_adata=ref_ad, query_adata=MockAnnData(W.shape[0] + 1)
        )

    W_neg = W.copy()
    W_neg.data[0] = -0.5
    with pytest.raises(ValueError, match="non-negative"):
        extract_bipartite_inputs(W_neg, ref_umap)

    with pytest.raises(ValueError, match="requires `query_adata`"):
        project_umap_irls(W, ref_umap, key_added="X_umap_irls")
    with pytest.raises(ValueError, match="requires `query_adata`"):
        project_umap_sgd(W, ref_umap, key_added="X_umap_sgd")
    with pytest.raises(ValueError, match="Conflicting initialization"):
        project_umap_irls(
            W, ref_adata=ref_ad, query_adata=q_ad, init="medoid", init_obsm_key="X_umap"
        )
    with pytest.raises(ValueError, match="NaN or infinite"):
        bad_init = np.zeros((W.shape[0], 2))
        bad_init[0, 0] = np.nan
        project_umap_irls(W, ref_umap, init=bad_init)
    with pytest.raises(ValueError, match="Unknown kernel"):
        project_umap_irls(W, ref_umap, kernel="bogus", max_iter=0)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="`batch_size` must be positive"):
        project_umap_irls(W, ref_umap, batch_size=0)
    with pytest.raises(ValueError, match="`clip_value` must be positive"):
        project_umap_sgd(W, ref_umap, clip_value=-1.0)
    with pytest.raises(ValueError, match="strictly smaller than 3 \\* spread"):
        find_ab_params(spread=1.0, min_dist=3.0)
    with pytest.raises(KeyError, match="does not contain"):
        extract_bipartite_inputs(W, ref_adata=ref_ad, obsm_key="missing_key")
