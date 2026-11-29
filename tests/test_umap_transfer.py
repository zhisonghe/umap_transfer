"""Pytest test suite for umap_transfer (Bipartite UMAP SGD and 2D-aware IRLS)."""

from __future__ import annotations

import re
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pytest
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
from umap_transfer._types import FloatArray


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


@dataclass(frozen=True)
class TwoClusterFixture:
    """Self-documenting two-cluster dataset with clean and outlier query rows."""

    W: sparse.csr_matrix
    ref_umap: FloatArray
    clean_slice: slice
    outlier_slice: slice
    cluster1_x: float
    cluster2_x: float


def _make_two_cluster_fixture(seed: int = 42) -> TwoClusterFixture:
    """Build clusters at x=-8 and x=+8 with 20 clean and 20 outlier query cells."""
    rng = np.random.default_rng(seed)
    n_per_cluster = 150
    c1 = rng.normal(loc=[-8.0, 0.0], scale=0.6, size=(n_per_cluster, 2))
    c2 = rng.normal(loc=[8.0, 0.0], scale=0.6, size=(n_per_cluster, 2))
    ref_umap = np.vstack([c1, c2]).astype(np.float64)

    n_clean, n_outlier = 20, 20
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for i in range(n_clean + n_outlier):
        if i < n_clean:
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

    W = sparse.csr_matrix(
        (data, (rows, cols)), shape=(n_clean + n_outlier, ref_umap.shape[0])
    )
    return TwoClusterFixture(
        W=W,
        ref_umap=ref_umap,
        clean_slice=slice(0, n_clean),
        outlier_slice=slice(n_clean, n_clean + n_outlier),
        cluster1_x=-8.0,
        cluster2_x=8.0,
    )


@pytest.fixture
def two_cluster() -> TwoClusterFixture:
    return _make_two_cluster_fixture(seed=42)


# ---------------------------------------------------------------------------
# Input Extraction, AnnData & CellMapper API
# ---------------------------------------------------------------------------


def test_matrix_and_cellmapper_equivalence(two_cluster: TwoClusterFixture) -> None:
    W, ref_umap = two_cluster.W, two_cluster.ref_umap
    emb_mat = project_umap_irls(W, ref_umap, kernel="cauchy")

    ref_ad = MockAnnData(ref_umap.shape[0], {"X_umap": ref_umap.copy()})
    q_ad1 = MockAnnData(W.shape[0])
    cmap1 = MockCellMapperDirect(mapping_matrix=W, reference=ref_ad, query=q_ad1)
    emb_cm1 = project_umap_irls(cmap1, kernel="cauchy", key_added="X_umap_irls")
    np.testing.assert_allclose(emb_mat, emb_cm1)
    np.testing.assert_allclose(q_ad1.obsm["X_umap_irls"], emb_mat)
    # Stored copy must not alias the returned array
    assert q_ad1.obsm["X_umap_irls"] is not emb_cm1

    q_ad2 = MockAnnData(W.shape[0])
    cmap2 = MockCellMapperOperator(
        mapping_operator=MockMappingOperator(matrix=W),
        reference=ref_ad,
        query=q_ad2,
    )
    np.testing.assert_allclose(project_umap_irls(cmap2, kernel="cauchy"), emb_mat)
    np.testing.assert_allclose(
        project_umap_irls(W.toarray(), ref_umap, kernel="cauchy"), emb_mat
    )


def test_self_mapping_cellmapper() -> None:
    rng = np.random.default_rng(0)
    ref_umap = rng.normal(size=(30, 2)).astype(np.float64)
    W = sparse.eye(30, format="csr")
    ad = MockAnnData(30, {"X_umap": ref_umap.copy()})
    cmap = MockCellMapperDirect(mapping_matrix=W, reference=None, query=ad)
    np.testing.assert_allclose(project_umap_irls(cmap), ref_umap)


def test_anndata_plus_bipartite_matrix_api() -> None:
    fx = _make_two_cluster_fixture(seed=13)
    W, ref_umap = fx.W, fx.ref_umap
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
    assert query_adata.obsm["X_umap_irls"] is not emb_irls_ad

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

    res_init = project_umap(
        W,
        ref_adata=ref_adata,
        query_adata=query_adata,
        method="sgd",
        obsm_key="X_umap",
        init_obsm_key="X_umap_linear",
        n_epochs=60,
        key_added="X_umap_sgd_from_lin",
        return_details=True,
        random_state=7,
    )
    emb_sgd_init_raw = project_umap_sgd(
        W, ref_umap, init=y_linear, n_epochs=60, random_state=7
    )
    np.testing.assert_allclose(res_init.embedding, emb_sgd_init_raw)
    assert res_init.params["init"] == "query_obsm:X_umap_linear"


def test_dynamic_bool_return_details_overload(two_cluster: TwoClusterFixture) -> None:
    """Passing a dynamic bool to return_details works cleanly under mypy --strict."""
    W, ref_umap = two_cluster.W, two_cluster.ref_umap
    for flag in (False, True):
        out_irls = project_umap_irls(W, ref_umap, return_details=flag)
        out_sgd = project_umap_sgd(W, ref_umap, n_epochs=10, return_details=flag)
        out_uni = project_umap(W, ref_umap, method="irls", return_details=flag)
        if flag:
            assert isinstance(out_irls, ProjectionResult)
            assert isinstance(out_sgd, ProjectionResult)
            assert isinstance(out_uni, ProjectionResult)
        else:
            assert isinstance(out_irls, np.ndarray)
            assert isinstance(out_sgd, np.ndarray)
            assert isinstance(out_uni, np.ndarray)


def test_sparse_formats_and_duplicate_deduplication() -> None:
    """csr_array, csc_matrix, coo_matrix, and duplicate entries behave identically."""
    rng = np.random.default_rng(19)
    ref_umap = rng.normal(size=(40, 2)).astype(np.float64)

    # Duplicate (0, 5) edges: 0.4 + 0.6 = 1.0 -> weight_power=2.0 must see 1.0^2 = 1.0
    W_dup = sparse.csr_matrix(
        ([0.4, 0.6, 0.5, 0.5], ([0, 0, 0, 1], [5, 5, 6, 7])),
        shape=(2, 40),
    )
    W_clean = sparse.csr_matrix(
        ([1.0, 0.5, 0.5], ([0, 0, 1], [5, 6, 7])),
        shape=(2, 40),
    )
    np.testing.assert_allclose(
        project_umap_irls(W_dup, ref_umap, weight_power=2.0),
        project_umap_irls(W_clean, ref_umap, weight_power=2.0),
    )

    ref_sgd = project_umap_sgd(W_clean, ref_umap, n_epochs=20, random_state=3)
    for fmt_mat in (sparse.csr_array(W_clean), W_clean.tocsc(), W_clean.tocoo()):
        np.testing.assert_allclose(
            project_umap_sgd(fmt_mat, ref_umap, n_epochs=20, random_state=3), ref_sgd
        )

    # Standalone helpers accept non-CSR inputs (e.g., coo_matrix)
    W_coo = W_clean.tocoo()
    y_lin = linear_weighted_average(W_coo, ref_umap)
    y_init = initialize_query_embedding(W_coo, ref_umap, init="medoid")
    diag = compute_projection_diagnostics(W_coo, ref_umap, y_lin)
    assert y_init.shape == (2, 2)
    assert diag["sigma"] > 0.0


def test_weight_power_underflow_and_overflow() -> None:
    """Regression for M1: post-power zero elimination and overflow detection."""
    ref_umap = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float64)

    # Partial row underflow (1e-200 ** 2 == 0.0) must not crash return_details=True
    W_partial = sparse.csr_matrix([[1.0, 1e-200, 0.0]])
    res = project_umap_irls(W_partial, ref_umap, weight_power=2.0, return_details=True)
    np.testing.assert_allclose(res.embedding[0], [0.0, 0.0])
    assert res.effective_weights is not None
    assert res.effective_weights.nnz == 1

    # Entire row underflow -> treated as empty row (NaN + UserWarning), not [0, 0]
    W_all_underflow = sparse.csr_matrix([[1.0, 0.0, 0.0], [1e-200, 1e-200, 0.0]])
    with pytest.warns(UserWarning, match="no positive-weight reference neighbors"):
        y_uf = project_umap_irls(W_all_underflow, ref_umap, weight_power=2.0)
    assert np.all(np.isfinite(y_uf[0]))
    assert np.all(np.isnan(y_uf[1]))

    # Overflow under weight_power raises ValueError
    W_big = sparse.csr_matrix([[1e200, 1.0, 0.0]])
    with pytest.raises(ValueError, match="non-finite weights"):
        project_umap_irls(W_big, ref_umap, weight_power=2.0)

    # Non-canonical CSR with un-summed duplicates whose sum overflows raises ValueError
    W_dup_of = sparse.csr_matrix(
        (np.array([1e308, 1e308]), np.array([0, 0]), np.array([0, 2])),
        shape=(1, 3),
    )
    with pytest.raises(ValueError, match="overflowed"):
        extract_bipartite_inputs(W_dup_of, ref_umap)


def test_variable_k_zero_degree_and_ragged_batch_eff_weights() -> None:
    rng = np.random.default_rng(1)
    ref_umap = rng.normal(size=(50, 2)).astype(np.float64)
    # Row degrees: [1, 0, 7, 3]
    rows = [0, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3]
    cols = [5, 0, 1, 2, 3, 4, 5, 6, 10, 11, 12]
    data = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.5, 0.3, 0.2]
    W = sparse.csr_matrix((data, (rows, cols)), shape=(4, 50))

    with pytest.warns(
        UserWarning, match="no positive-weight reference neighbors"
    ) as rec1:
        res_irls = project_umap_irls(W, ref_umap, batch_size=2, return_details=True)
    assert len(rec1) == 1

    with pytest.warns(
        UserWarning, match="no positive-weight reference neighbors"
    ) as rec2:
        res_sgd = project_umap_sgd(W, ref_umap, n_epochs=40, return_details=True)
    assert len(rec2) == 1

    assert np.all(np.isnan(res_irls.embedding[1]))
    assert np.all(np.isnan(res_sgd.embedding[1]))
    assert np.all(np.isfinite(res_irls.embedding[[0, 2, 3]]))
    np.testing.assert_allclose(res_irls.embedding[0], ref_umap[5])
    assert res_irls.effective_weights is not None
    row_sums = np.asarray(res_irls.effective_weights.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums[[0, 2, 3]], 1.0, atol=1e-6)
    assert row_sums[1] == 0.0

    # Custom init on zero-degree row yields NaN in initialize_query_embedding, IRLS, SGD
    custom_init = np.zeros((4, 2), dtype=np.float64)
    assert np.all(
        np.isnan(initialize_query_embedding(W, ref_umap, init=custom_init)[1])
    )
    with pytest.warns(UserWarning):
        assert np.all(np.isnan(project_umap_irls(W, ref_umap, init=custom_init)[1]))
    with pytest.warns(UserWarning):
        assert np.all(
            np.isnan(project_umap_sgd(W, ref_umap, init=custom_init, n_epochs=10)[1])
        )


def test_empty_query_and_3d_embeddings() -> None:
    rng = np.random.default_rng(5)
    ref_3d = rng.normal(size=(30, 3)).astype(np.float64)

    W_empty = sparse.csr_matrix((0, 30), dtype=np.float64)
    assert project_umap_irls(W_empty, ref_3d).shape == (0, 3)
    assert project_umap_sgd(W_empty, ref_3d, n_epochs=10).shape == (0, 3)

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
    two_cluster: TwoClusterFixture,
    kernel: Literal["cauchy", "gaussian", "umap", "l1"],
) -> None:
    W, ref_umap = two_cluster.W, two_cluster.ref_umap
    y_lin = linear_weighted_average(W, ref_umap)
    assert float(np.mean(y_lin[two_cluster.outlier_slice, 0])) > -5.5

    res = project_umap_irls(W, ref_umap, kernel=kernel, return_details=True)
    assert float(np.mean(res.embedding[two_cluster.outlier_slice, 0])) < (
        two_cluster.cluster1_x + 0.8
    )
    assert res.effective_weights is not None
    row_sums = np.asarray(res.effective_weights.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)


@pytest.mark.parametrize(
    ("kernel", "b_val"),
    [
        ("cauchy", None),
        ("gaussian", None),
        ("umap", 0.9),
        ("umap", 1.334),
        ("l1", None),
    ],
)
def test_irls_monotone_loss_descent(
    kernel: Literal["cauchy", "gaussian", "umap", "l1"],
    b_val: float | None,
) -> None:
    """Verify each IRLS kernel monotonically decreases its objective over iterations."""
    rng = np.random.default_rng(11)
    ref_umap = rng.normal(scale=1.0, size=(20, 2)).astype(np.float64)
    wts = np.linspace(1.0, 0.2, 8)
    wts /= wts.sum()
    W = sparse.csr_matrix((wts, (np.zeros(8, dtype=int), np.arange(8))), shape=(1, 20))
    sigma = 1.5
    a_val = 1.0 / (sigma ** (2.0 * (b_val or 1.0)))

    def eval_loss(y: FloatArray) -> float:
        d2 = np.sum((ref_umap[:8] - y) ** 2, axis=1)
        if kernel == "cauchy":
            return float(np.sum(wts * np.log1p(d2 / (sigma * sigma))))
        if kernel == "gaussian":
            return float(-np.sum(wts * np.exp(-0.5 * d2 / (sigma * sigma))))
        if kernel == "umap":
            assert b_val is not None
            return float(np.sum(wts * np.log1p(a_val * np.power(d2, b_val))))
        return float(np.sum(wts * np.sqrt(d2)))

    losses: list[float] = []
    for n_it in range(0, 12):
        y = project_umap_irls(
            W,
            ref_umap,
            kernel=kernel,
            sigma=sigma,
            a=a_val if kernel == "umap" else None,
            b=b_val,
            init="kde_mode",
            max_iter=n_it,
            tol=0.0,
        )
        losses.append(eval_loss(y[0]))

    for prev, curr in zip(losses[:-1], losses[1:], strict=True):
        assert curr <= prev + 1e-10


def test_l1_converges_to_true_geometric_median() -> None:
    """Vardi-Zhang Weiszfeld escapes the initial vertex and hits the Fermat point."""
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
    np.testing.assert_allclose(res.embedding[0], ref_umap.mean(axis=0), atol=1e-4)
    assert float(res.diagnostics["effective_n_neighbors"][0]) > 2.5

    # Dominant weight >= 0.5 on vertex 0: true geometric median IS vertex 0
    W_dom = sparse.csr_matrix([[0.6, 0.2, 0.2]])
    y_dom = project_umap_irls(W_dom, ref_umap, kernel="l1", sigma=1.0, init="kde_mode")
    np.testing.assert_allclose(y_dom[0], ref_umap[0], atol=1e-6)


@pytest.mark.parametrize("b_val", [0.5, 0.9, 1.334])
def test_umap_kernel_converges_across_b_regimes(b_val: float) -> None:
    """kernel='umap' converges cleanly without oscillating across b regimes."""
    ref_umap = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    W = sparse.csr_matrix([[0.5, 0.5]])
    a_val = 1.0 / (1.0 ** (2.0 * b_val))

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
        # For b <= 0.5, log(1 + a * d) is concave on [0, 1], so the min is at a vertex
        assert y[0, 0] < 0.05

    # Weight-scale invariance for b > 1 with tiny weights (~1e-13)
    if b_val > 1.0:
        W_tiny_w = sparse.csr_matrix([[5e-13, 5e-13]])
        y_tiny_w = project_umap_irls(
            W_tiny_w,
            ref_umap,
            kernel="umap",
            sigma=1.0,
            a=a_val,
            b=b_val,
            init=np.array([[0.0, 0.0]]),
            max_iter=50,
        )
        np.testing.assert_allclose(y_tiny_w[0], [0.5, 0.0], atol=1e-2)


def test_split_cluster_55_45_snaps_to_dominant_mode() -> None:
    rng = np.random.default_rng(7)
    c1 = rng.normal(loc=[-10.0, 0.0], scale=0.6, size=(100, 2))
    c2 = rng.normal(loc=[10.0, 0.0], scale=0.6, size=(100, 2))
    # 8 background clusters mimic a realistic multi-cluster atlas for negative sampling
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
def test_scale_invariance(two_cluster: TwoClusterFixture, scale: float) -> None:
    W, ref_umap = two_cluster.W, two_cluster.ref_umap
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


def test_estimate_umap_scale_dense_huge_coords_and_non_self() -> None:
    """Verify M2 cap, huge-coordinate overflow safety, and non-self k-th neighbor."""
    # Exact 1D grid 0, 1, ..., 99: 1st non-self neighbor distance is 1.0 (not 0.0)
    grid = np.column_stack([np.arange(100, dtype=np.float64), np.zeros(100)])
    # Pass a dense matrix (k=100 > cap=64) to verify capping works cleanly
    W_dense = np.full((5, 100), 1.0 / 100.0)
    scale_dense = estimate_umap_scale(grid, W_dense, sigma_mult=1.0, random_state=0)
    assert np.isfinite(scale_dense) and scale_dense > 0.0

    # Huge finite coordinates (1e150) and asymmetric 1e308 offsets must not overflow
    huge_ref = grid * 1e150 + 1e152
    scale_huge = estimate_umap_scale(huge_ref, sigma_mult=1.0, random_state=0)
    assert np.isfinite(scale_huge) and scale_huge > 0.0

    asym_ref = np.array([[-1e307, 0.0], [-1e307, 0.0], [1e307, 0.0]], dtype=np.float64)
    scale_asym = estimate_umap_scale(asym_ref, sigma_mult=1.0, random_state=0)
    assert np.isfinite(scale_asym) and scale_asym > 0.0

    # True distance 2e308 > float64.max raises ValueError instead of crashing KDTree
    unrep_ref = np.array([[-1e308, 0.0], [-1e308, 0.0], [1e308, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="non-finite"):
        estimate_umap_scale(unrep_ref, sigma_mult=1.0, random_state=0)

    # Extreme sigma under non-UMAP kernel must not raise OverflowError in unused a_val
    W_ext = sparse.csr_matrix([[0.5, 0.5, 0.0]])
    y_ext = project_umap_irls(W_ext, asym_ref * 1e-100, kernel="cauchy")
    assert np.all(np.isfinite(y_ext))

    # Degenerate n_ref < 2 scales by sigma_mult
    assert estimate_umap_scale(grid[:1], sigma_mult=3.0) == 3.0


# ---------------------------------------------------------------------------
# SGD Schedule, Warnings, Backends & Reproducibility
# ---------------------------------------------------------------------------


def test_sgd_n_epochs_0_and_1() -> None:
    rng = np.random.default_rng(21)
    ref_umap = rng.normal(scale=2.0, size=(80, 2)).astype(np.float64)
    W = sparse.csr_matrix(
        ([0.1, 0.05, 0.1, 0.05], ([0, 0, 1, 1], [0, 1, 2, 3])),
        shape=(2, 80),
    )
    y0 = np.array([[5.0, 5.0], [-5.0, -5.0]], dtype=np.float64)

    np.testing.assert_allclose(
        project_umap_sgd(W, ref_umap, init=y0, n_epochs=0, backend="numpy"), y0
    )
    y_ep1 = project_umap_sgd(
        W, ref_umap, init=y0, n_epochs=1, backend="numpy", random_state=0
    )
    assert not np.allclose(y_ep1, y0)


def test_sgd_weight_norm_none_and_zero_active_edges_warning() -> None:
    rng = np.random.default_rng(21)
    ref_umap = rng.normal(scale=2.0, size=(80, 2)).astype(np.float64)
    W = sparse.csr_matrix(
        ([0.1, 0.05, 0.1, 0.05], ([0, 0, 1, 1], [0, 1, 2, 3])),
        shape=(2, 80),
    )
    y0 = np.array([[5.0, 5.0], [-5.0, -5.0]], dtype=np.float64)

    # weight_norm='none' uses raw weights (0.1 -> 4 updates) vs global_max (40 updates)
    y_none = project_umap_sgd(
        W, ref_umap, init=y0, n_epochs=40, weight_norm="none", backend="numpy"
    )
    y_gmax = project_umap_sgd(
        W, ref_umap, init=y0, n_epochs=40, weight_norm="global_max", backend="numpy"
    )
    assert not np.allclose(y_none, y_gmax)

    # Small row weights + weight_norm='none' + few epochs -> 0 active edges warning
    with pytest.warns(UserWarning, match="No bipartite edges are active"):
        res_inactive = project_umap_sgd(
            W,
            ref_umap,
            init=y0,
            n_epochs=5,
            weight_norm="none",
            backend="numpy",
            return_details=True,
        )
    assert res_inactive.params["n_active_edges"] == 0
    np.testing.assert_allclose(res_inactive.embedding, y0)


def test_sgd_neg_rate_lt_1_and_subnormal_edges() -> None:
    rng = np.random.default_rng(21)
    ref_umap = rng.normal(scale=2.0, size=(80, 2)).astype(np.float64)
    W = sparse.csr_matrix(([1.0, 1e-320], ([0, 0], [0, 79])), shape=(1, 80))

    y = project_umap_sgd(
        W,
        ref_umap,
        n_epochs=30,
        negative_sample_rate=0.5,
        backend="numpy",
        random_state=np.random.default_rng(99),
    )
    assert np.all(np.isfinite(y))


def test_sgd_warns_on_rescaled_reference_when_auto_scale_false(
    two_cluster: TwoClusterFixture,
) -> None:
    """Regression for M3: warn when auto_scale=False on a heavily rescaled reference."""
    with pytest.warns(UserWarning, match="auto_scale=True"):
        project_umap_sgd(
            two_cluster.W,
            two_cluster.ref_umap * 0.001,
            auto_scale=False,
            n_epochs=10,
            random_state=0,
        )


def test_sgd_rejects_legacy_umap_without_move_other(
    monkeypatch: pytest.MonkeyPatch,
    two_cluster: TwoClusterFixture,
) -> None:
    """Regression: reject legacy umap-learn without move_other even if n_q != n_ref."""
    fake_layouts = types.ModuleType("umap.layouts")

    def legacy_optimize(head_embedding: Any, tail_embedding: Any) -> Any:
        return head_embedding

    fake_layouts.optimize_layout_euclidean = legacy_optimize  # type: ignore[attr-defined]
    fake_umap = types.ModuleType("umap")
    fake_umap.layouts = fake_layouts  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "umap", fake_umap)
    monkeypatch.setitem(sys.modules, "umap.layouts", fake_layouts)

    assert two_cluster.W.shape[0] != two_cluster.W.shape[1]
    with pytest.raises(ImportError, match="move_other=False"):
        project_umap_sgd(
            two_cluster.W, two_cluster.ref_umap, n_epochs=5, backend="umap"
        )


def test_init_strategies_multi_batch_and_reproducibility(
    two_cluster: TwoClusterFixture,
) -> None:
    W, ref_umap = two_cluster.W, two_cluster.ref_umap
    y_cm = linear_weighted_average(W, ref_umap)
    ref_ad = MockAnnData(ref_umap.shape[0], {"X_umap": ref_umap.copy()})
    q_ad = MockAnnData(W.shape[0], {"X_umap": y_cm.copy()})

    for strategy in ("kde_mode", "medoid", "top_neighbor", "weighted_mean"):
        y_init = initialize_query_embedding(
            W, ref_umap, init=strategy, max_init_neighbors=8
        )
        assert y_init.shape == (W.shape[0], 2)
        assert np.all(np.isfinite(y_init))

    y_arr = project_umap_irls(W, ref_umap, init=y_cm)
    np.testing.assert_allclose(
        project_umap_irls(W, ref_umap, init=y_cm.tolist()), y_arr
    )
    np.testing.assert_allclose(
        project_umap_irls(W, ref_adata=ref_ad, query_adata=q_ad, init="query_obsm"),
        y_arr,
    )
    np.testing.assert_allclose(
        project_umap_irls(W, ref_umap, batch_size=1024),
        project_umap_irls(W, ref_umap, batch_size=7),
    )

    y1 = project_umap(W, ref_umap, method="sgd", n_epochs=40, random_state=123)
    y2 = project_umap(W, ref_umap, method="sgd", n_epochs=40, random_state=123)
    np.testing.assert_allclose(y1, y2)


def test_schedule_and_curve_fit_helpers() -> None:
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


# ---------------------------------------------------------------------------
# Focused Parametrized Validation Tests
# ---------------------------------------------------------------------------


def test_input_shape_and_anndata_errors(two_cluster: TwoClusterFixture) -> None:
    W, ref_umap = two_cluster.W, two_cluster.ref_umap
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
    with pytest.raises(KeyError, match="does not contain"):
        extract_bipartite_inputs(W, ref_adata=ref_ad, obsm_key="missing_key")
    with pytest.raises(ValueError, match="Conflicting initialization"):
        project_umap_irls(
            W, ref_adata=ref_ad, query_adata=q_ad, init="medoid", init_obsm_key="X_umap"
        )
    with pytest.raises(ValueError, match="requires `query_adata`"):
        project_umap_irls(W, ref_umap, key_added="X_umap_irls")
    with pytest.raises(ValueError, match="requires `query_adata`"):
        project_umap_sgd(W, ref_umap, key_added="X_umap_sgd")


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -1.0, 0.0])
def test_non_finite_and_non_positive_scalar_guards(
    two_cluster: TwoClusterFixture,
    bad_val: float,
) -> None:
    """Regression for Codex Major 3: NaN, Inf, and non-positive scalars rejected."""
    W, ref_umap = two_cluster.W, two_cluster.ref_umap
    with pytest.raises(ValueError, match="finite and positive"):
        project_umap_irls(W, ref_umap, sigma=bad_val)
    with pytest.raises(ValueError, match="finite and positive"):
        project_umap_irls(W, ref_umap, weight_power=bad_val)
    with pytest.raises(ValueError, match="finite and positive"):
        project_umap_sgd(W, ref_umap, clip_value=bad_val)
    with pytest.raises(ValueError, match="finite and positive"):
        project_umap_sgd(W, ref_umap, a=bad_val, b=1.0)
    with pytest.raises(ValueError, match="finite and positive"):
        # spread must be validated even when explicit (a, b) are supplied
        project_umap_sgd(W, ref_umap, a=1.0, b=1.0, spread=bad_val, auto_scale=True)
    with pytest.raises(ValueError, match="finite and positive"):
        find_ab_params(spread=bad_val, min_dist=0.1)


def test_supports_array_1arg_protocol_and_bool_float_rejection(
    two_cluster: TwoClusterFixture,
) -> None:
    """Verify 1-arg __array__(dtype=None) satisfies CoordsLike and bools fail."""

    class OneArgArrayLike:
        def __init__(self, arr: FloatArray) -> None:
            self._arr = arr

        def __array__(self, dtype: Any = None) -> FloatArray:
            return np.asarray(self._arr, dtype=dtype)

    W, ref_umap = two_cluster.W, two_cluster.ref_umap
    wrapped_ref = OneArgArrayLike(ref_umap)
    wrapped_init = OneArgArrayLike(linear_weighted_average(W, ref_umap))
    y = project_umap_irls(W, wrapped_ref, init=wrapped_init)
    assert y.shape == (W.shape[0], 2)

    with pytest.raises(ValueError, match="finite positive number"):
        project_umap_irls(W, ref_umap, sigma=True)
    with pytest.raises(ValueError, match="finite non-negative number"):
        project_umap_irls(W, ref_umap, tol=False)


def test_enum_and_edge_value_errors(two_cluster: TwoClusterFixture) -> None:
    W, ref_umap = two_cluster.W, two_cluster.ref_umap

    W_neg = W.copy()
    W_neg.data[0] = -0.5
    with pytest.raises(ValueError, match="non-negative"):
        extract_bipartite_inputs(W_neg, ref_umap)

    bad_init = np.zeros((W.shape[0], 2))
    bad_init[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        project_umap_irls(W, ref_umap, init=bad_init)

    with pytest.raises(ValueError, match="Unknown kernel"):
        project_umap_irls(W, ref_umap, kernel="bogus", max_iter=0)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="Unknown init"):
        project_umap_irls(W[:0], ref_umap, init="kdemode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown method"):
        project_umap(W, ref_umap, method="bogus")  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="`batch_size` must be positive"):
        project_umap_irls(W, ref_umap, batch_size=0)
    with pytest.raises(ValueError, match="positive integer"):
        project_umap_irls(W, ref_umap, batch_size=True)
    with pytest.raises(ValueError, match="strictly smaller than 3 \\* spread"):
        find_ab_params(spread=1.0, min_dist=3.0)
    with pytest.raises(ValueError, match="must have shape"):
        compute_projection_diagnostics(W, ref_umap, np.zeros((W.shape[0], 3)))


def test_verbose_logging_timestamps_and_silent_default(
    two_cluster: TwoClusterFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify silent default (verbose=False) and timestamped logs (verbose=True)."""
    W, ref_umap = two_cluster.W, two_cluster.ref_umap
    ts_line = re.compile(
        r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] \(\+\s*\d+\.\d{2}s\) "
        r"\[umap_transfer\] .+$"
    )

    # Default verbose=False must stay silent
    project_umap_irls(W, ref_umap)
    project_umap_sgd(W, ref_umap, n_epochs=10, backend="numpy")
    assert capsys.readouterr().out == ""

    # IRLS verbose=True with multiple batches + return_details
    project_umap_irls(W, ref_umap, batch_size=15, return_details=True, verbose=True)
    irls_lines = capsys.readouterr().out.strip().splitlines()
    assert len(irls_lines) >= 6
    assert all(ts_line.match(line) for line in irls_lines)
    irls_text = "\n".join(irls_lines)
    assert "Starting project_umap_irls" in irls_text
    assert "Using sigma=" in irls_text
    assert "IRLS batch" in irls_text
    assert "Computing projection diagnostics" in irls_text
    assert "Finished project_umap_irls" in irls_text

    # SGD verbose=True with multiple batches + return_details
    project_umap_sgd(
        W,
        ref_umap,
        n_epochs=10,
        batch_size=15,
        backend="numpy",
        return_details=True,
        verbose=True,
    )
    sgd_batch_lines = capsys.readouterr().out.strip().splitlines()
    assert len(sgd_batch_lines) >= 6
    assert all(ts_line.match(line) for line in sgd_batch_lines)
    sgd_batch_text = "\n".join(sgd_batch_lines)
    assert "Starting project_umap_sgd" in sgd_batch_text
    assert "SGD batch" in sgd_batch_text
    assert "Computing projection diagnostics" in sgd_batch_text
    assert "Finished project_umap_sgd" in sgd_batch_text

    # SGD verbose=True single batch logs epoch milestones
    project_umap_sgd(
        W,
        ref_umap,
        n_epochs=10,
        batch_size=W.shape[0],
        backend="numpy",
        verbose=True,
    )
    sgd_epoch_lines = capsys.readouterr().out.strip().splitlines()
    assert all(ts_line.match(line) for line in sgd_epoch_lines)
    assert any("SGD epoch 10/10 (100%)" in line for line in sgd_epoch_lines)

    # Unified wrapper forwards verbose=True
    project_umap(W, ref_umap, method="irls", verbose=True)
    wrapper_lines = capsys.readouterr().out.strip().splitlines()
    assert wrapper_lines
    assert all(ts_line.match(line) for line in wrapper_lines)
    assert "Starting project_umap_irls" in "\n".join(wrapper_lines)
