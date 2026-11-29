# umap_transfer

Non-linear projection of query cells onto a fixed reference UMAP from either a fitted [`CellMapper`](https://github.com/quadbio/cellmapper) object or any bipartite weighted adjacency matrix `(n_query, n_ref)`.

---

## Motivation

When query and reference cells share a latent space, a common way to transfer a reference 2D UMAP (as used in `cellmapper.map_obsm`) is to take a linear weighted average of each query cell's reference neighbors:

$$y_i = \sum_{j \in \mathcal{N}(i)} M_{ij}\, y_j^{\text{ref}} = \arg\min_{y \in \mathbb{R}^2} \sum_{j \in \mathcal{N}(i)} M_{ij}\, \|y - y_j^{\text{ref}}\|_2^2$$

Because UMAP is highly non-linear, this $L_2$ barycentric projection frequently produces unnatural coordinates:
1. **Outlier drag into empty space:** A single distant 2D outlier neighbor (from noisy matches or UMAP manifold tearing) exerts a linearly growing pull and drags the query cell into the void between clusters.
2. **Non-convex manifold collapse:** On curved, crescent, or ring-shaped populations—or neighborhoods split across disconnected islands—linear averages land in empty interior space.
3. **Centroid shrinkage:** Averaging over $k$ neighbors compresses variance, pulling query cells toward cluster centers rather than matching the reference density.

`umap_transfer` implements two complementary non-linear projection methods that work directly from a **bipartite weighted kNN graph** (or `CellMapper` object) and **fixed reference UMAP coordinates**, without needing raw latent embeddings or a saved `uwot` / `umap-learn` model.

---

## Methods

### Option 1 — Bipartite UMAP SGD Layout Optimization (`project_umap_sgd`)

Adapts the out-of-sample layout optimization of `uwot::umap_transform()` and `umap-learn`'s `optimize_layout_euclidean(..., move_other=False)` to operate directly on a precomputed bipartite weighted graph $W$ and fixed reference UMAP $Y_{\text{ref}}$.

Each query cell $y_i$ minimizes UMAP's fuzzy cross-entropy while $Y_{\text{ref}}$ stays fixed:

$$\mathcal{L}(y_i) = \sum_{j \in \mathcal{N}(i)} w'_{ij} \log\!\big(1 + a\|y_i - y_j^{\text{ref}}\|_2^{2b}\big) + \gamma \sum_{k \sim \text{neg}} \log\!\left(1 + \frac{1}{a\|y_i - y_k^{\text{ref}}\|_2^{2b}}\right)$$

- **Redescending attraction:** The attractive force magnitude $\frac{2ab\,d^{2b-1}}{1 + a d^{2b}} \sim \frac{2b}{d} \to 0$ as $d \to \infty$, so distant 2D outlier neighbors naturally lose their pull.
- **Negative-sampling repulsion:** Random repulsion against fixed reference points prevents centroid collapse and preserves the local spread/density of the reference UMAP.
- **Robust initialization:** Defaults to `init="irls"` (or `"kde_mode"`) rather than linear weighted averaging so cells with split neighborhoods start inside their dominant 2D cluster; also supports initializing from an existing CellMapper-projected UMAP (`init=query_umap` or `init="query_obsm"`).
- **Row-max normalization:** By default (`weight_norm="row_max"`), each query cell's strongest edge is scaled to `1.0` before computing `epochs_per_sample`, matching UMAP's fuzzy simplicial set scaling.
- **Backends:** Automatically selects `numba` → `umap-learn` → a vectorized slot-by-slot pure-NumPy implementation (zero extra dependencies required).

### Option 2 — 2D-Aware Non-Linear Weight Reweighting via IRLS (`project_umap_irls`)

A fast, deterministic, model-free alternative that generalizes `cellmapper`'s weighted average by making the non-linear weight transformation **2D-geometry-aware**. For each query cell independently, it minimizes a robust redescending objective over its reference neighbors via Iteratively Reweighted Least Squares (IRLS):

$$y_i^{(t+1)} = \frac{\sum_{j \in \mathcal{N}(i)} \tilde{w}_{ij}^{(t)}\, y_j^{\text{ref}}}{\sum_{j \in \mathcal{N}(i)} \tilde{w}_{ij}^{(t)}}$$

Supported kernels (`kernel=...`):

| Kernel | Objective Minimized | Effective Weight Multiplier $\tilde{w}_{ij}^{(t)} / w_{ij}$ | Behavior |
| :--- | :--- | :--- | :--- |
| `"cauchy"` *(default)* | $\sum_j w_{ij} \log(1 + d_{ij}^2 / \sigma^2)$ | $(1 + d_{ij}^2 / \sigma^2)^{-1}$ | Exact *t*-UMAP attractive loss; smooth outlier rejection |
| `"gaussian"` | $-\sum_j w_{ij} \exp(-d_{ij}^2 / 2\sigma^2)$ | $\exp(-d_{ij}^2 / 2\sigma^2)$ | Weighted Gaussian Mean-Shift (log-sum-exp stabilized); sharper outlier rejection |
| `"umap"` | $\sum_j w_{ij} \log(1 + a d_{ij}^{2b})$ | $(d_{ij}^2 + \epsilon^2)^{b-1} / (1 + a(d_{ij}^2 + \epsilon^2)^b)$ | Exact UMAP attractive loss |
| `"l1"` | $\sum_j w_{ij} \|y - y_j^{\text{ref}}\|_2$ | $(d_{ij}^2 + \epsilon^2)^{-1/2}$ | Weighted geometric median (convex, parameter-free) |

- **Automatic bandwidth calibration:** When `sigma=None`, `estimate_umap_scale` automatically infers a scale-invariant $\sigma$ from the local 2D neighborhood radius of `ref_umap` and `W`.
- **Mode-seeking initialization:** Defaults to `init="kde_mode"`, selecting the reference neighbor with the highest weighted 2D kernel density among each cell's neighbors so split clusters snap cleanly to the dominant mode.
- **Cleaned weight matrix & diagnostics:** With `return_details=True`, returns the final row-stochastic 2D-reweighted sparse matrix `effective_weights` plus per-cell `outlier_weight_fraction`, `neighbor_spread`, `shift_from_linear`, and `effective_n_neighbors`.

### Choosing Between Option 1 and Option 2

| Property | Option 1 (`project_umap_sgd`) | Option 2 (`project_umap_irls`) |
| :--- | :--- | :--- |
| Eliminates 2D outlier drag | Yes | Yes |
| Handles split / non-convex clusters | Yes | Yes |
| Preserves reference cluster spread (no shrinkage) | **Yes** (negative-sampling repulsion) | Slight shrinkage toward local modes |
| Deterministic & returns cleaned sparse matrix | Stochastic (seedable via `random_state`) | **Yes** (`effective_weights`) |
| Speed (10k query × 20k ref, `k=15`, pure NumPy) | ~2.8 s (faster with `numba`/`umap-learn`) | **~0.16 s** |

---

## Installation

Requires Python 3.9+, `numpy`, and `scipy`.

```bash
pip install -e .

# Optional accelerators / extras:
pip install -e ".[fast]"   # numba JIT acceleration for Option 1
pip install -e ".[umap]"   # umap-learn layout backend
```

---

## Quick Start Examples

### 1. Standalone Runnable Example (Bipartite Weighted Adjacency Matrix)

```python
import numpy as np
from scipy import sparse
from umap_transfer import (
    linear_weighted_average,
    project_umap_irls,
    project_umap_sgd,
)

rng = np.random.default_rng(42)

# Reference UMAP with two clusters at (-8, 0) and (+8, 0)
c1 = rng.normal(loc=[-8.0, 0.0], scale=0.8, size=(300, 2))
c2 = rng.normal(loc=[8.0, 0.0], scale=0.8, size=(300, 2))
ref_umap = np.vstack([c1, c2])

# Query cell with 12 neighbors in cluster 1 and 3 high-weight outlier neighbors in cluster 2
nbrs = np.concatenate([rng.choice(300, 12, replace=False), 300 + rng.choice(300, 3, replace=False)])
weights = np.full(15, 1.0 / 15.0)
W = sparse.csr_matrix((weights, (np.zeros(15, dtype=int), nbrs)), shape=(1, 600))

y_linear = linear_weighted_average(W, ref_umap)                    # dragged to x ≈ -5.3 (empty space)
res_irls = project_umap_irls(W, ref_umap, kernel="cauchy", return_details=True)
res_sgd = project_umap_sgd(W, ref_umap, min_dist=0.1, n_epochs=100, return_details=True, random_state=42)

print("Linear average:", y_linear[0].round(2))
print("Option 2 (IRLS):", res_irls.embedding[0].round(2))
print("Option 1 (SGD): ", res_sgd.embedding[0].round(2))
print("Detected outlier weight fraction:", round(float(res_irls.diagnostics["outlier_weight_fraction"][0]), 3))
```

### 2. Using a `CellMapper` Object Directly

```python
from cellmapper import CellMapper
from umap_transfer import project_umap_sgd, project_umap_irls

# Fit CellMapper in your joint latent space
cmap = CellMapper(query=adata_query, reference=adata_ref)
cmap.compute_neighbors(use_rep="X_joint", n_neighbors=30)
cmap.compute_mapping_matrix(kernel="gauss")

# Option 1: Bipartite UMAP SGD (writes result to adata_query.obsm["X_umap_sgd"])
y_sgd = project_umap_sgd(
    cmap,
    obsm_key="X_umap",       # reference UMAP key in adata_ref.obsm
    min_dist=0.5,            # use 0.5 for Scanpy UMAPs, 0.1 for uwot/Seurat/umap-learn
    key_added="X_umap_sgd",
)

# Option 2: Fast 2D-aware Cauchy IRLS (writes result to adata_query.obsm["X_umap_irls"])
res_irls = project_umap_irls(
    cmap,
    obsm_key="X_umap",
    kernel="cauchy",
    key_added="X_umap_irls",
    return_details=True,
)
```

### 3. Initializing from an Existing CellMapper-Projected UMAP

```python
# If you already ran cmap.map_obsm("X_umap"), initialize directly from cmap.query.obsm["X_umap"]:
y_sgd = project_umap_sgd(cmap, obsm_key="X_umap", init="query_obsm", key_added="X_umap_sgd")
y_irls = project_umap_irls(cmap, obsm_key="X_umap", init="query_obsm", key_added="X_umap_irls")

# Or pass any precomputed query coordinate array directly:
y_sgd = project_umap_sgd(W, ref_umap, init=query_umap_cellmapper)
```

---

## API Reference

### `project_umap(source, ref_umap=None, *, method="sgd", **kwargs)`
Unified entry point dispatching to `project_umap_sgd` (`method="sgd"`) or `project_umap_irls` (`method="irls"`).

### `project_umap_sgd(source, ref_umap=None, ...)`
Fixed-reference bipartite UMAP SGD layout optimization (Option 1).

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `source` | *(required)* | Fitted `CellMapper` object or `(n_query, n_ref)` sparse/dense non-negative matrix. |
| `ref_umap` | `None` | `(n_ref, n_dims)` reference coordinates. Required for matrix input; read from `source.reference.obsm[obsm_key]` for `CellMapper`. |
| `min_dist`, `spread` | `0.1`, `1.0` | UMAP curve hyperparameters used to fit `(a, b)`. Use `min_dist=0.5` for Scanpy reference UMAPs. |
| `a`, `b` | `None`, `None` | Explicit UMAP curve parameters overriding `(spread, min_dist)`. |
| `auto_scale` | `False` | Temporarily rescales coordinates to native `spread=1.0` UMAP scale during SGD; useful for rescaled UMAPs (e.g., `[0, 1]` or `[-100, 100]`). |
| `n_epochs` | `100` | Number of SGD optimization epochs. |
| `learning_rate` | `1.0` | Initial learning rate $\alpha$ (linearly annealed to `0`). |
| `repulsion_strength` | `1.0` | Repulsive weight $\gamma$ on negative samples. |
| `negative_sample_rate` | `5.0` | Negative reference samples per positive edge sample. |
| `init` | `"irls"` | `"irls"`, `"kde_mode"`, `"medoid"`, `"top_neighbor"`, `"weighted_mean"`, `"query_obsm"`, or a `(n_query, n_dims)` array. |
| `weight_norm` | `"row_max"` | `"row_max"` (scales each row's max edge to `1.0`), `"global_max"`, or `"none"`. |
| `weight_power` | `1.0` | Optional exponent `w ** weight_power` applied to input weights before optimization. |
| `backend` | `"auto"` | `"auto"`, `"numba"`, `"umap"`, or `"numpy"`. |
| `obsm_key` | `"X_umap"` | Key in `reference.obsm` (and `query.obsm` when `init="query_obsm"`). |
| `key_added` | `None` | If provided with a `CellMapper` input, stores projected coordinates in `source.query.obsm[key_added]`. |
| `return_details` | `False` | Return a `ProjectionResult` with diagnostics instead of only the `np.ndarray`. |
| `random_state` | `0` | Seed for reproducible negative sampling and subsampled scale estimation. |

### `project_umap_irls(source, ref_umap=None, ...)`
2D-geometry-aware non-linear IRLS projection (Option 2).

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `source`, `ref_umap` | *(same as above)* | `CellMapper` object or `(n_query, n_ref)` matrix + `(n_ref, n_dims)` reference coordinates. |
| `kernel` | `"cauchy"` | `"cauchy"`, `"gaussian"`, `"umap"`, or `"l1"`. |
| `sigma` | `None` | 2D spatial bandwidth; automatically calibrated via `estimate_umap_scale` when `None`. |
| `sigma_mult` | `2.0` | Multiplier applied to the auto-estimated local scale when `sigma is None`. |
| `a`, `b` | `None`, `None` | Curve parameters when `kernel="umap"`. |
| `init` | `"kde_mode"` | `"kde_mode"`, `"medoid"`, `"top_neighbor"`, `"weighted_mean"`, `"query_obsm"`, or a `(n_query, n_dims)` array. |
| `max_iter`, `tol` | `25`, `1e-4` | Maximum IRLS iterations and relative convergence tolerance (`tol * sigma`). |
| `weight_power` | `1.0` | Optional exponent applied to input weights before IRLS. |
| `batch_size` | `2048` | Query cell batch size for bounded-memory vectorized execution. |
| `obsm_key`, `key_added` | `"X_umap"`, `None` | Keys for reading/writing on `CellMapper` `AnnData` objects. |
| `return_details` | `False` | Return a `ProjectionResult` including `effective_weights` and `diagnostics`. |

### `ProjectionResult`
Dataclass returned when `return_details=True`:
- `embedding` (`np.ndarray`): `(n_query, n_dims)` projected coordinates.
- `method` (`str`): `"sgd"` or `"irls"`.
- `effective_weights` (`scipy.sparse.csr_matrix | None`): Final row-stochastic 2D-reweighted bipartite matrix (for Option 2).
- `sigma` (`float | None`): Spatial bandwidth used.
- `params` (`dict`): Resolved hyperparameters and backend.
- `diagnostics` (`dict`): Per-cell arrays:
  - `outlier_weight_fraction`: Fraction of original graph weight lying at 2D distance $> 2\sigma$ from the projected coordinate.
  - `neighbor_spread`: Weighted RMS 2D distance from projected coordinate to original neighbors.
  - `shift_from_linear`: Euclidean shift relative to the standard linear weighted average.
  - `effective_n_neighbors`: Inverse Simpson index $1 / \sum_j m_{ij}^2$ of surviving weights.

### Helper Functions
- `extract_bipartite_inputs(source, ref_umap=None, ...)` — validates and normalizes a `CellMapper` or matrix input into `(W, ref_coords, cmap_obj)`.
- `estimate_umap_scale(ref_umap, W=None, ...)` — scale-invariant 2D neighborhood bandwidth estimator.
- `initialize_query_embedding(W, ref_umap, ...)` — standalone robust initializer (`"kde_mode"`, `"medoid"`, `"top_neighbor"`, `"weighted_mean"`).
- `find_ab_params(spread=1.0, min_dist=0.1)` — UMAP `(a, b)` curve fitter matching `umap-learn` and `uwot`.
- `linear_weighted_average(W, ref_umap)` — standard CellMapper-style barycentric baseline.
- `compute_projection_diagnostics(W, ref_umap, projected, ...)` — computes diagnostic metrics for any projected embedding.

---

## Running Tests & Benchmark

```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# Run synthetic failure-mode benchmark (outliers, split clusters, non-convex ring, spread preservation)
python3 examples/benchmark_demo.py
```
