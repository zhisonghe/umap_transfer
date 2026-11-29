"""Unit and behavioral tests for umap_transfer (Option 1 SGD and Option 2 IRLS)."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
import warnings

import numpy as np
from scipy import sparse

from umap_transfer import (
    ProjectionResult,
    estimate_umap_scale,
    extract_bipartite_inputs,
    find_ab_params,
    linear_weighted_average,
    project_umap,
    project_umap_irls,
    project_umap_sgd,
)


def _make_mock_adata(n_obs: int, obsm: dict | None = None):
    """Create a lightweight duck-typed AnnData-like container."""
    return SimpleNamespace(n_obs=n_obs, obsm={} if obsm is None else dict(obsm))


def _make_mock_cellmapper(
    W: sparse.csr_matrix,
    ref_umap: np.ndarray,
    *,
    style: str = "mapping_matrix",
    obsm_key: str = "X_umap",
):
    """Create a duck-typed CellMapper object matching quadbio/cellmapper layouts."""
    ref_adata = _make_mock_adata(ref_umap.shape[0], {obsm_key: ref_umap.copy()})
    query_adata = _make_mock_adata(W.shape[0])
    if style == "mapping_matrix":
        return SimpleNamespace(
            mapping_matrix=W,
            reference=ref_adata,
            query=query_adata,
        )
    if style == "mapping_operator":
        return SimpleNamespace(
            mapping_operator=SimpleNamespace(matrix=W),
            reference=ref_adata,
            query=query_adata,
        )
    if style == "self_mapping":
        return SimpleNamespace(
            mapping_matrix=W,
            reference=None,
            query=ref_adata,
        )
    raise ValueError(style)


def _make_two_cluster_outlier_case(seed: int = 42):
    """Build two well-separated reference clusters plus query cells with 2D outlier edges."""
    rng = np.random.default_rng(seed)
    n_per_cluster = 150
    c1 = rng.normal(loc=[-8.0, 0.0], scale=0.6, size=(n_per_cluster, 2))
    c2 = rng.normal(loc=[8.0, 0.0], scale=0.6, size=(n_per_cluster, 2))
    ref_umap = np.vstack([c1, c2])

    # 40 query cells:
    # - 20 clean cells in cluster 1 (15 neighbors in c1)
    # - 20 outlier-contaminated cells: 12 neighbors in c1 + 3 high-weight outliers in c2
    n_query = 40
    rows, cols, data = [], [], []
    for i in range(n_query):
        if i < 20:
            nbrs = rng.choice(n_per_cluster, size=15, replace=False)
            wts = np.linspace(1.0, 0.3, 15)
        else:
            inliers = rng.choice(n_per_cluster, size=12, replace=False)
            outliers = n_per_cluster + rng.choice(n_per_cluster, size=3, replace=False)
            nbrs = np.concatenate([inliers, outliers])
            # Give outliers high weight (as in UMAP tearing where latent distance is small!)
            wts = np.concatenate([np.full(12, 1.0), np.full(3, 1.0)])
        wts = wts / wts.sum()
        rows.extend([i] * len(nbrs))
        cols.extend(nbrs.tolist())
        data.extend(wts.tolist())

    W = sparse.csr_matrix((data, (rows, cols)), shape=(n_query, ref_umap.shape[0]))
    return W, ref_umap


class TestInputExtraction(unittest.TestCase):
    def test_matrix_and_cellmapper_equivalence(self):
        W, ref_umap = _make_two_cluster_outlier_case()

        # Direct matrix input
        emb_mat = project_umap_irls(W, ref_umap, kernel="cauchy")

        # CellMapper with mapping_matrix
        cmap1 = _make_mock_cellmapper(W, ref_umap, style="mapping_matrix")
        emb_cm1 = project_umap_irls(cmap1, kernel="cauchy", key_added="X_umap_irls")
        np.testing.assert_allclose(emb_mat, emb_cm1)
        self.assertIn("X_umap_irls", cmap1.query.obsm)
        np.testing.assert_allclose(cmap1.query.obsm["X_umap_irls"], emb_mat)

        # CellMapper with mapping_operator.matrix
        cmap2 = _make_mock_cellmapper(W, ref_umap, style="mapping_operator")
        emb_cm2 = project_umap_irls(cmap2, kernel="cauchy")
        np.testing.assert_allclose(emb_mat, emb_cm2)

        # Dense matrix input
        emb_dense = project_umap_irls(W.toarray(), ref_umap, kernel="cauchy")
        np.testing.assert_allclose(emb_mat, emb_dense)

    def test_self_mapping_cellmapper(self):
        rng = np.random.default_rng(0)
        ref_umap = rng.normal(size=(30, 2))
        W = sparse.eye(30, format="csr")
        cmap = _make_mock_cellmapper(W, ref_umap, style="self_mapping")
        emb = project_umap_irls(cmap)
        np.testing.assert_allclose(emb, ref_umap)

    def test_anndata_plus_bipartite_matrix_api(self):
        """All public entry points support (W, ref_adata, query_adata) without CellMapper."""
        W, ref_umap = _make_two_cluster_outlier_case(seed=13)
        y_linear = linear_weighted_average(W, ref_umap)
        ref_adata = _make_mock_adata(ref_umap.shape[0], {"X_umap": ref_umap.copy()})
        query_adata = _make_mock_adata(W.shape[0], {"X_umap_linear": y_linear.copy()})

        # Reference baseline via raw matrix + ndarray
        emb_irls_raw = project_umap_irls(W, ref_umap, kernel="cauchy")
        emb_sgd_raw = project_umap_sgd(W, ref_umap, n_epochs=60, random_state=7)

        # 1. Keyword ref_adata + query_adata + key_added (Option 2)
        emb_irls_ad = project_umap_irls(
            W,
            ref_adata=ref_adata,
            query_adata=query_adata,
            obsm_key="X_umap",
            key_added="X_umap_irls",
        )
        np.testing.assert_allclose(emb_irls_ad, emb_irls_raw)
        self.assertIn("X_umap_irls", query_adata.obsm)
        np.testing.assert_allclose(query_adata.obsm["X_umap_irls"], emb_irls_raw)

        # 2. Positional ref_adata + query_adata + key_added (Option 1)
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

        # 3. Initializing from query_adata.obsm[init_obsm_key] via project_umap wrapper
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
        np.testing.assert_allclose(query_adata.obsm["X_umap_sgd_from_lin"], emb_sgd_init_raw)

        # 4. Option 2 via init_obsm_key on query_adata
        emb_irls_init = project_umap(
            W,
            ref_adata=ref_adata,
            query_adata=query_adata,
            method="irls",
            obsm_key="X_umap",
            init_obsm_key="X_umap_linear",
        )
        emb_irls_init_raw = project_umap_irls(W, ref_umap, init=y_linear)
        np.testing.assert_allclose(emb_irls_init, emb_irls_init_raw)

        # 5. Validation errors
        with self.assertRaises(ValueError):
            # Passing both ref_umap and ref_adata
            extract_bipartite_inputs(W, ref_umap, ref_adata=ref_adata)
        with self.assertRaises(ValueError):
            # Mismatched query_adata.n_obs
            bad_query = _make_mock_adata(W.shape[0] + 5)
            extract_bipartite_inputs(W, ref_adata=ref_adata, query_adata=bad_query)
        with self.assertRaises(ValueError):
            # key_added without query_adata
            project_umap_irls(W, ref_umap, key_added="X_umap_irls")
        with self.assertRaises(ValueError):
            # key_added without query_adata for SGD
            project_umap_sgd(W, ref_umap, key_added="X_umap_sgd")

    def test_shape_and_validation_errors(self):
        W, ref_umap = _make_two_cluster_outlier_case()
        with self.assertRaises(ValueError):
            extract_bipartite_inputs(W, None)
        with self.assertRaises(ValueError):
            # Transposed matrix
            extract_bipartite_inputs(W.T, ref_umap)
        W_neg = W.copy()
        W_neg.data[0] = -0.5
        with self.assertRaises(ValueError):
            extract_bipartite_inputs(W_neg, ref_umap)

    def test_variable_k_and_zero_degree_rows(self):
        rng = np.random.default_rng(1)
        ref_umap = rng.normal(size=(50, 2))
        # Row 0: 1 neighbor; Row 1: 0 neighbors; Row 2: 7 neighbors; Row 3: 3 neighbors
        rows = [0, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3]
        cols = [5, 0, 1, 2, 3, 4, 5, 6, 10, 11, 12]
        data = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.5, 0.3, 0.2]
        W = sparse.csr_matrix((data, (rows, cols)), shape=(4, 50))

        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            res_irls = project_umap_irls(W, ref_umap, return_details=True)
            res_sgd = project_umap_sgd(W, ref_umap, n_epochs=40, return_details=True)

        self.assertGreaterEqual(len(w_rec), 2)
        self.assertTrue(np.all(np.isnan(res_irls.embedding[1])))
        self.assertTrue(np.all(np.isnan(res_sgd.embedding[1])))
        self.assertTrue(np.all(np.isfinite(res_irls.embedding[[0, 2, 3]])))
        self.assertTrue(np.all(np.isfinite(res_sgd.embedding[[0, 2, 3]])))
        # Single-neighbor row in IRLS stays at that exact reference neighbor
        np.testing.assert_allclose(res_irls.embedding[0], ref_umap[5])


class TestOutlierAndManifoldBehavior(unittest.TestCase):
    def test_outlier_rejection_beats_linear_average(self):
        W, ref_umap = _make_two_cluster_outlier_case()

        y_lin = linear_weighted_average(W, ref_umap)
        res_irls = project_umap_irls(W, ref_umap, kernel="cauchy", return_details=True)
        res_gauss = project_umap_irls(W, ref_umap, kernel="gaussian", return_details=True)
        res_umap = project_umap_irls(W, ref_umap, kernel="umap", return_details=True)
        res_l1 = project_umap_irls(W, ref_umap, kernel="l1", return_details=True)
        res_sgd = project_umap_sgd(
            W, ref_umap, n_epochs=80, return_details=True, random_state=42
        )

        # Contaminated rows (20..39) have 12/15 weight at x~-8 and 3/15 weight at x~+8
        # Linear average gets dragged to x ~ (-8*0.8 + 8*0.2) = -4.8 (empty space!)
        lin_x = np.mean(y_lin[20:, 0])
        self.assertGreater(lin_x, -5.5)

        # Every non-linear method must stay firmly inside cluster 1 (x < -7.2)
        for name, res in [
            ("cauchy", res_irls),
            ("gaussian", res_gauss),
            ("umap_irls", res_umap),
            ("l1", res_l1),
            ("sgd", res_sgd),
        ]:
            mean_x = float(np.mean(res.embedding[20:, 0]))
            self.assertLess(
                mean_x,
                -7.2,
                msg=f"{name} was dragged too far by outliers: mean_x={mean_x:.3f}",
            )

        # Effective weights in Option 2 must suppress the 3 outlier columns (col >= 150)
        eff_W = res_irls.effective_weights
        self.assertIsNotNone(eff_W)
        row_sums = np.asarray(eff_W.sum(axis=1)).ravel()
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)
        outlier_eff_mass = float(eff_W[20:, 150:].sum() / 20.0)
        self.assertLess(outlier_eff_mass, 0.01)

        # Diagnostics flag the contaminated cells accurately
        self.assertGreater(
            float(np.mean(res_irls.diagnostics["outlier_weight_fraction"][20:])),
            0.15,
        )
        self.assertLess(
            float(np.mean(res_irls.diagnostics["outlier_weight_fraction"][:20])),
            0.05,
        )

    def test_split_cluster_55_45_snaps_to_dominant_mode(self):
        """A query cell split 55%/45% between two far islands should snap to the 55% island."""
        rng = np.random.default_rng(7)
        c1 = rng.normal(loc=[-10.0, 0.0], scale=0.6, size=(100, 2))
        c2 = rng.normal(loc=[10.0, 0.0], scale=0.6, size=(100, 2))
        # Background clusters so random negative sampling mirrors a realistic multi-cluster atlas
        bg = np.vstack(
            [rng.normal(loc=[0.0, 10.0 + 4.0 * k], scale=0.6, size=(100, 2)) for k in range(8)]
        )
        ref_umap = np.vstack([c1, c2, bg])

        # 11 neighbors in c1 (total weight 0.55), 9 neighbors in c2 (total weight 0.45)
        cols = list(range(11)) + list(range(100, 109))
        data = [0.55 / 11] * 11 + [0.45 / 9] * 9
        W = sparse.csr_matrix((data, ([0] * 20, cols)), shape=(1, ref_umap.shape[0]))

        y_lin = linear_weighted_average(W, ref_umap)
        # Linear lands near x ~ -1.0 (completely empty space)
        self.assertGreater(y_lin[0, 0], -2.5)

        y_irls = project_umap_irls(W, ref_umap, kernel="cauchy", sigma=1.5)
        y_sgd = project_umap_sgd(W, ref_umap, n_epochs=80, init_sigma=1.5, random_state=0)

        self.assertLess(y_irls[0, 0], -9.0)
        self.assertLess(y_sgd[0, 0], -9.0)

    def test_scale_invariance_across_100x_and_001x(self):
        W, ref_umap = _make_two_cluster_outlier_case(seed=11)
        base_irls = project_umap_irls(W, ref_umap, kernel="cauchy", random_state=0)
        base_sgd = project_umap_sgd(
            W, ref_umap, auto_scale=True, n_epochs=60, random_state=0
        )

        for scale in (0.01, 100.0):
            scaled_irls = project_umap_irls(
                W, ref_umap * scale, kernel="cauchy", random_state=0
            )
            np.testing.assert_allclose(scaled_irls / scale, base_irls, rtol=1e-4, atol=1e-4)

            scaled_sgd = project_umap_sgd(
                W, ref_umap * scale, auto_scale=True, n_epochs=60, random_state=0
            )
            np.testing.assert_allclose(scaled_sgd / scale, base_sgd, rtol=1e-3, atol=1e-3)

    def test_sgd_reproducibility_and_unified_wrapper(self):
        W, ref_umap = _make_two_cluster_outlier_case(seed=3)
        y1 = project_umap(W, ref_umap, method="sgd", n_epochs=50, random_state=123)
        y2 = project_umap(W, ref_umap, method="sgd", n_epochs=50, random_state=123)
        np.testing.assert_allclose(y1, y2)

        y_irls = project_umap(W, ref_umap, method="irls", return_details=True)
        self.assertIsInstance(y_irls, ProjectionResult)
        self.assertEqual(y_irls.method, "irls")

    def test_init_from_cellmapper_projected_umap(self):
        W, ref_umap = _make_two_cluster_outlier_case(seed=9)
        y_cm = linear_weighted_average(W, ref_umap)
        cmap = _make_mock_cellmapper(W, ref_umap, style="mapping_matrix")
        cmap.query.obsm["X_umap"] = y_cm.copy()

        # 1. Passing array directly via init=y_cm (and array-like list)
        y_irls_arr = project_umap_irls(W, ref_umap, init=y_cm)
        y_irls_list = project_umap_irls(W, ref_umap, init=y_cm.tolist())
        np.testing.assert_allclose(y_irls_arr, y_irls_list)

        # 2. Reading directly from cmap.query.obsm[obsm_key] via init="query_obsm"
        y_irls_cm = project_umap_irls(cmap, obsm_key="X_umap", init="query_obsm")
        np.testing.assert_allclose(y_irls_arr, y_irls_cm)

        y_sgd_arr = project_umap_sgd(W, ref_umap, init=y_cm, n_epochs=60, random_state=5)
        y_sgd_cm = project_umap_sgd(
            cmap, obsm_key="X_umap", init="query_obsm", n_epochs=60, random_state=5
        )
        np.testing.assert_allclose(y_sgd_arr, y_sgd_cm)

        # Both rescue the contaminated cells (rows 20..39) back into cluster 1 (x < -7.2)
        self.assertLess(float(np.mean(y_irls_cm[20:, 0])), -7.2)
        self.assertLess(float(np.mean(y_sgd_cm[20:, 0])), -7.2)

    def test_find_ab_params_matches_umap_reference_values(self):
        a, b = find_ab_params(spread=1.0, min_dist=0.1)
        self.assertAlmostEqual(a, 1.577, places=2)
        self.assertAlmostEqual(b, 0.895, places=2)

        a_sc, b_sc = find_ab_params(spread=1.0, min_dist=0.5)
        self.assertAlmostEqual(a_sc, 0.583, places=2)
        self.assertAlmostEqual(b_sc, 1.334, places=2)


if __name__ == "__main__":
    unittest.main()
