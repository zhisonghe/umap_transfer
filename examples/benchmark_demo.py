"""Synthetic benchmark comparing linear averaging vs Option 2 (IRLS) vs Option 1 (Bipartite UMAP SGD).

Evaluates three classic failure modes of CellMapper-style linear UMAP projection:
1. Outlier reference neighbors (e.g., UMAP tearing / noisy edges to distant islands)
2. 55%/45% split neighborhoods across disconnected clusters
3. Non-convex ring/crescent manifold + cluster spread preservation
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from umap_transfer import (
    linear_weighted_average,
    project_umap_irls,
    project_umap_sgd,
)


def _build_synthetic_atlas(seed: int = 42):
    """Build a 2D reference UMAP with 2 globular clusters + 1 crescent/ring manifold."""
    rng = np.random.default_rng(seed)

    # Cluster A: globular cluster at (-8, 0)
    n_a = 400
    cluster_a = rng.normal(loc=[-8.0, 0.0], scale=1.1, size=(n_a, 2))

    # Cluster B: globular cluster at (+8, 0)
    n_b = 400
    cluster_b = rng.normal(loc=[8.0, 0.0], scale=1.1, size=(n_b, 2))

    # Cluster C: non-convex ring centered at (0, 10) with radius 3.0
    n_c = 400
    angles = rng.uniform(0, 2 * np.pi, size=n_c)
    radii = rng.normal(loc=3.0, scale=0.22, size=n_c)
    cluster_c = np.column_stack([radii * np.cos(angles), 10.0 + radii * np.sin(angles)])

    ref_umap = np.vstack([cluster_a, cluster_b, cluster_c])
    tree_a = cKDTree(cluster_a)
    tree_c = cKDTree(cluster_c)

    rows, cols, data = [], [], []
    true_pos = []
    scenario = []
    q_idx = 0

    # Scenario 1: 150 query cells in Cluster A with 2-3 high-weight outlier neighbors in Cluster B
    for _ in range(150):
        pt = rng.normal(loc=[-8.0, 0.0], scale=1.1, size=2)
        _, local_nbrs = tree_a.query(pt, k=12)
        outliers = n_a + rng.choice(n_b, size=3, replace=False)
        nbrs = np.concatenate([local_nbrs, outliers])
        wts = np.concatenate([np.linspace(1.0, 0.5, 12), np.full(3, 0.8)])
        wts /= wts.sum()
        rows.extend([q_idx] * len(nbrs))
        cols.extend(nbrs.tolist())
        data.extend(wts.tolist())
        true_pos.append(pt)
        scenario.append("outlier_in_cluster")
        q_idx += 1

    # Scenario 2: 100 query cells split 60%/40% between Cluster A and Cluster B
    for _ in range(100):
        pt = rng.normal(loc=[-8.0, 0.0], scale=0.8, size=2)
        _, nbrs_a = tree_a.query(pt, k=9)
        nbrs_b = n_a + rng.choice(n_b, size=6, replace=False)
        nbrs = np.concatenate([nbrs_a, nbrs_b])
        wts = np.concatenate([np.full(9, 0.60 / 9), np.full(6, 0.40 / 6)])
        rows.extend([q_idx] * len(nbrs))
        cols.extend(nbrs.tolist())
        data.extend(wts.tolist())
        true_pos.append(pt)
        scenario.append("split_60_40")
        q_idx += 1

    # Scenario 3: 150 clean query cells on Cluster A (measures centroid shrinkage / spread)
    for _ in range(150):
        pt = rng.normal(loc=[-8.0, 0.0], scale=1.1, size=2)
        _, nbrs = tree_a.query(pt, k=20)
        wts = np.linspace(1.0, 0.3, 20)
        wts /= wts.sum()
        rows.extend([q_idx] * len(nbrs))
        cols.extend(nbrs.tolist())
        data.extend(wts.tolist())
        true_pos.append(pt)
        scenario.append("clean_spread")
        q_idx += 1

    # Scenario 4: 150 query cells on the non-convex ring + 2 opposite-side outlier edges
    for _ in range(150):
        ang = rng.uniform(0, 2 * np.pi)
        r = rng.normal(loc=3.0, scale=0.22)
        pt = np.array([r * np.cos(ang), 10.0 + r * np.sin(ang)])
        _, local_c = tree_c.query(pt, k=13)
        opp_pt = np.array([-r * np.cos(ang), 10.0 - r * np.sin(ang)])
        _, opp_c = tree_c.query(opp_pt, k=2)
        nbrs = (n_a + n_b) + np.concatenate([local_c, opp_c])
        wts = np.concatenate([np.linspace(1.0, 0.5, 13), np.full(2, 0.9)])
        wts /= wts.sum()
        rows.extend([q_idx] * len(nbrs))
        cols.extend(nbrs.tolist())
        data.extend(wts.tolist())
        true_pos.append(pt)
        scenario.append("ring_with_outliers")
        q_idx += 1

    W = sparse.csr_matrix((data, (rows, cols)), shape=(q_idx, ref_umap.shape[0]))
    return W, ref_umap, np.asarray(true_pos), np.asarray(scenario)


def main() -> None:
    W, ref_umap, true_pos, scenario = _build_synthetic_atlas()
    ref_tree = cKDTree(ref_umap)

    # Wrap in lightweight AnnData-like containers (works identically with real AnnData or raw arrays)
    ref_adata = SimpleNamespace(n_obs=ref_umap.shape[0], obsm={"X_umap": ref_umap})
    query_adata = SimpleNamespace(n_obs=W.shape[0], obsm={})

    methods = {}

    t0 = time.perf_counter()
    methods["Linear (weighted avg)"] = (
        linear_weighted_average(W, ref_umap),
        time.perf_counter() - t0,
    )

    t0 = time.perf_counter()
    res_cauchy = project_umap_irls(
        W,
        ref_adata=ref_adata,
        query_adata=query_adata,
        kernel="cauchy",
        key_added="X_umap_cauchy",
        return_details=True,
    )
    methods["Option 2: Cauchy IRLS"] = (res_cauchy.embedding, time.perf_counter() - t0)

    t0 = time.perf_counter()
    res_gauss = project_umap_irls(
        W,
        ref_adata=ref_adata,
        query_adata=query_adata,
        kernel="gaussian",
        key_added="X_umap_gauss",
        return_details=True,
    )
    methods["Option 2: Gaussian Mean-Shift"] = (
        res_gauss.embedding,
        time.perf_counter() - t0,
    )

    t0 = time.perf_counter()
    res_sgd = project_umap_sgd(
        W,
        ref_adata=ref_adata,
        query_adata=query_adata,
        n_epochs=100,
        min_dist=0.1,
        spread=1.0,
        key_added="X_umap_sgd",
        return_details=True,
        random_state=42,
    )
    methods["Option 1: Bipartite UMAP SGD"] = (
        res_sgd.embedding,
        time.perf_counter() - t0,
    )

    print(f"Dataset: n_ref={ref_umap.shape[0]}, n_query={W.shape[0]}, nnz={W.nnz}\n")
    header = (
        f"{'Method':<30} | {'Time(s)':>7} | "
        f"{'Outlier Err':>11} | {'Split Err':>9} | "
        f"{'Ring Off-Manif':>14} | {'Spread Ratio':>12}"
    )
    print(header)
    print("-" * len(header))

    clean_mask = scenario == "clean_spread"
    true_clean_std = float(np.mean(np.std(true_pos[clean_mask], axis=0)))

    for name, (emb, elapsed) in methods.items():
        # 1. Mean distance to ground-truth position for outlier-contaminated cells
        m_out = scenario == "outlier_in_cluster"
        out_err = float(np.mean(np.linalg.norm(emb[m_out] - true_pos[m_out], axis=1)))

        # 2. Mean distance to nearest reference cell for split 60/40 cells (0 = on manifold)
        m_split = scenario == "split_60_40"
        split_d, _ = ref_tree.query(emb[m_split], k=1)
        split_err = float(np.mean(split_d))

        # 3. Off-manifold error on ring: |r_proj - 3.0|
        m_ring = scenario == "ring_with_outliers"
        ring_r = np.linalg.norm(emb[m_ring] - np.array([0.0, 10.0]), axis=1)
        ring_err = float(np.mean(np.abs(ring_r - 3.0)))

        # 4. Spread ratio on clean Cluster A (1.0 = matches reference density/variance)
        proj_clean_std = float(np.mean(np.std(emb[clean_mask], axis=0)))
        spread_ratio = proj_clean_std / true_clean_std

        print(
            f"{name:<30} | {elapsed:>7.3f} | "
            f"{out_err:>11.3f} | {split_err:>9.3f} | "
            f"{ring_err:>14.3f} | {spread_ratio:>12.3f}"
        )


if __name__ == "__main__":
    main()
