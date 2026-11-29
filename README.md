# umap_transfer

Non-linear projection of query cells onto a fixed reference UMAP from a **bipartite weighted kNN adjacency matrix** paired with either **reference/query `AnnData` objects**, **raw NumPy coordinate arrays**, or (optionally) a `CellMapper` object — with no hard dependency on `cellmapper`, `anndata`, or `umap-learn`.

---

## Motivation

When query and reference cells share a latent space, a simple way to transfer a reference 2D UMAP is to compute a linear weighted average of each query cell's reference neighbors:

$$y_i = \sum_{j \in \mathcal{N}(i)} M_{ij}\, y_j^{\text{ref}} = \arg\min_{y \in \mathbb{R}^2} \sum_{j \in \mathcal{N}(i)} M_{ij}\, \|y - y_j^{\text{ref}}\|_2^2$$

Because UMAP is highly non-linear, this $L_2$ barycentric projection frequently produces unnatural coordinates:
1. **Outlier drag into empty space:** A single distant 2D outlier neighbor (from noisy matches or UMAP manifold tearing) exerts a linearly growing pull and drags the query cell into the void between clusters.
2. **Non-convex manifold collapse:** On curved, crescent, or ring-shaped populations—or neighborhoods split across disconnected islands—linear averages land in empty interior space.
3. **Centroid shrinkage:** Averaging over $k$ neighbors compresses variance, pulling query cells toward cluster centers rather than matching the reference density.

`umap_transfer` implements two complementary non-linear projection methods that operate directly on a **bipartite weighted adjacency matrix** `W` of shape `(n_query, n_ref)` and **fixed reference UMAP coordinates**, without needing raw latent embeddings or a saved `uwot` / `umap-learn` model.

---

## Installation

Requires **Python >= 3.12**, `numpy`, and `scipy` (no hard dependency on `anndata`, `cellmapper`, `numba`, or `umap-learn`).

### Using `uv` (recommended)
```bash
git clone https://github.com/zhisonghe/umap_transfer.git
cd umap_transfer

# Create a Python 3.12+ virtual environment and install
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .

# With optional extras (numba acceleration, dev tools)
uv pip install -e ".[fast,dev]"
```

### Using `conda` / `mamba`
```bash
conda create -n umap_transfer python=3.12 -y
conda activate umap_transfer
pip install -e .
```

### Using `pixi`
```bash
pixi init
pixi add python=3.12 numpy scipy
pixi add --pypi -e .
```

### Direct GitHub install
```bash
pip install "git+https://github.com/zhisonghe/umap_transfer.git"
```

### Optional extras
- `fast`: `numba>=0.60` (JIT-compiled SGD backend for Option 1)
- `umap`: `umap-learn>=0.5.6` (`umap.layouts.optimize_layout_euclidean` backend for Option 1)
- `anndata`: `anndata>=0.10` (duck-typed; works automatically if already installed)
- `dev`: `pytest`, `pytest-cov`, `mypy`, `ruff`

---

## Methods

### Option 1 — Bipartite UMAP SGD Layout Optimization (`project_umap_sgd`)

Adapts the out-of-sample layout optimization of `uwot::umap_transform()` and `umap-learn`'s `optimize_layout_euclidean(..., move_other=False)` to operate directly on a precomputed bipartite weighted adjacency matrix $W$ and fixed reference UMAP $Y_{\text{ref}}$.

Each query cell $y_i$ minimizes UMAP's fuzzy cross-entropy while $Y_{\text{ref}}$ stays fixed:

$$\mathcal{L}(y_i) = \sum_{j \in \mathcal{N}(i)} w'_{ij} \log\!\big(1 + a\|y_i - y_j^{\text{ref}}\|_2^{2b}\big) + \gamma \sum_{k \sim \text{neg}} \log\!\left(1 + \frac{1}{a\|y_i - y_k^{\text{ref}}\|_2^{2b}}\right)$$

- **Redescending attraction:** The attractive force magnitude $\frac{2ab\,d^{2b-1}}{1 + a d^{2b}} \sim \frac{2b}{d} \to 0$ as $d \to \infty$, so distant 2D outlier neighbors naturally lose their pull.
- **Negative-sampling repulsion:** Random repulsion against fixed reference points prevents centroid collapse and preserves the local spread/density of the reference UMAP.
- **Robust initialization:** Defaults to `init="irls"` (or `"kde_mode"`) so cells with split neighborhoods start inside their dominant 2D cluster rather than an empty void; also supports initializing from any precomputed query UMAP (`init=query_umap` or `init_obsm_key="X_umap"`).
- **Row-max normalization:** By default (`weight_norm="row_max"`), each query cell's strongest edge is scaled to `1.0` before computing `epochs_per_sample`, matching UMAP's fuzzy simplicial set scaling.
- **Backends:** `backend="auto"` automatically selects cached `numba` → vectorized slot-by-slot pure-NumPy SGD; `umap-learn` (`move_other=False`, float32) can be selected explicitly via `backend="umap"`.

### Option 2 — 2D-Aware Non-Linear Weight Reweighting via IRLS (`project_umap_irls`)

A fast, model-free alternative that generalizes weighted averaging by making the non-linear weight transformation **2D-geometry-aware**. For each query cell independently, it minimizes a robust redescending objective over its reference neighbors via Iteratively Reweighted Least Squares (IRLS):

$$y_i^{(t+1)} = \frac{\sum_{j \in \mathcal{N}(i)} \tilde{w}_{ij}^{(t)}\, y_j^{\text{ref}}}{\sum_{j \in \mathcal{N}(i)} \tilde{w}_{ij}^{(t)}}$$

Supported kernels (`kernel=...`):

| Kernel | Objective Minimized | Behavior |
| :--- | :--- | :--- |
| `"cauchy"` *(default)* | $\sum_j w_{ij} \log(1 + d_{ij}^2 / \sigma^2)$ | Exact *t*-UMAP attractive loss; smooth outlier rejection |
| `"gaussian"` | $-\sum_j w_{ij} \exp(-d_{ij}^2 / 2\sigma^2)$ | Weighted Gaussian Mean-Shift (log-sum-exp stabilized); sharper outlier rejection |
| `"umap"` | $\sum_j w_{ij} \log(1 + a d_{ij}^{2b})$ | UMAP attractive loss (scale-invariant smoothing for $b < 1$; monotone backtracking for $b > 1$) |
| `"l1"` | $\sum_j w_{ij} \|y - y_j^{\text{ref}}\|_2$ | Weighted geometric median via Vardi–Zhang modified Weiszfeld (only init/tol use $\sigma$) |

- **Automatic bandwidth calibration:** When `sigma=None`, `estimate_umap_scale` automatically infers a scale-invariant $\sigma$ from the local 2D neighborhood radius of `ref_umap` and `W` (using `random_state` when subsampling >5,000 cells).
- **Mode-seeking initialization:** Defaults to `init="kde_mode"`, selecting the reference neighbor with the highest weighted 2D kernel density among each cell's neighbors so split clusters snap cleanly to the dominant mode.
- **Cleaned weight matrix & diagnostics:** With `return_details=True`, returns the final row-stochastic 2D-reweighted sparse matrix `effective_weights` plus per-cell diagnostics.

### Choosing Between Option 1 and Option 2

| Property | Option 1 (`project_umap_sgd`) | Option 2 (`project_umap_irls`) |
| :--- | :--- | :--- |
| Eliminates 2D outlier drag | Yes | Yes |
| Handles split / non-convex clusters | Yes | Yes |
| Preserves reference cluster spread (no shrinkage) | **Yes** (negative-sampling repulsion) | Slight shrinkage toward local modes |
| Returns cleaned sparse weight matrix | No | **Yes** (`effective_weights`) |
| Speed (10k query × 20k ref, `k=15`, pure NumPy) | ~2.8 s (faster with `numba`/`umap-learn`) | **~0.16 s** |

---

## Quick Start Examples

### 1. Standalone Runnable Example (Bipartite Weighted Adjacency Matrix + NumPy Array)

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

### 2. Using `ref_adata`, `query_adata`, and a Bipartite Adjacency Matrix `W`

```python
from umap_transfer import project_umap_sgd, project_umap_irls

# W: scipy.sparse matrix/array (or ndarray) of shape (adata_query.n_obs, adata_ref.n_obs)
# adata_ref.obsm["X_umap"]: reference 2D UMAP coordinates

# Option 1: Bipartite UMAP SGD — stores result in adata_query.obsm["X_umap_sgd"]
y_sgd = project_umap_sgd(
    W,
    ref_adata=adata_ref,
    query_adata=adata_query,
    obsm_key="X_umap",       # key in adata_ref.obsm
    min_dist=0.5,            # use 0.5 for Scanpy UMAPs, 0.1 for uwot/Seurat/umap-learn
    key_added="X_umap_sgd",
)

# Option 2: Fast 2D-aware Cauchy IRLS — stores result in adata_query.obsm["X_umap_irls"]
res_irls = project_umap_irls(
    W,
    ref_adata=adata_ref,
    query_adata=adata_query,
    obsm_key="X_umap",
    kernel="cauchy",
    key_added="X_umap_irls",
    return_details=True,
)
```

### 3. Initializing from an Existing Projected Query UMAP

```python
# Initialize from a key already stored in adata_query.obsm (e.g., a linear projection):
y_sgd = project_umap_sgd(
    W,
    ref_adata=adata_ref,
    query_adata=adata_query,
    obsm_key="X_umap",
    init_obsm_key="X_umap_linear",
    key_added="X_umap_sgd",
)

# Or pass any precomputed query coordinate array directly:
y_sgd = project_umap_sgd(W, ref_umap, init=query_umap_init)
y_irls = project_umap_irls(W, ref_umap, init=query_umap_init)
```

### 4. Optional: Passing a `CellMapper` Object Directly

If you happen to use `cellmapper`, any `CellMapper` object can also be passed directly as `source` (duck-typed, with no `cellmapper` import required):

```python
y_sgd = project_umap_sgd(cmap, obsm_key="X_umap", key_added="X_umap_sgd")
y_irls = project_umap_irls(cmap, obsm_key="X_umap", init="query_obsm", key_added="X_umap_irls")
```

---

## API Reference

All projection functions accept three input styles interchangeably:
1. `(W, ref_umap)` — bipartite matrix `(n_query, n_ref)` + reference coordinate array `(n_ref, n_dims)`.
2. `(W, ref_adata=adata_ref, query_adata=adata_query)` (or `(W, adata_ref, query_adata=adata_query)`) — bipartite matrix + `AnnData` objects.
3. `(cmap, ...)` — optional `CellMapper`-like object.

### `project_umap(source, ref_umap=None, *, ref_adata=None, query_adata=None, method="sgd", return_details=False, verbose=False, **kwargs)`
Unified entry point dispatching to `project_umap_sgd` (`method="sgd"`) or `project_umap_irls` (`method="irls"`). Set `verbose=True` to print timestamped progress messages to stdout.

### `project_umap_sgd(source, ref_umap=None, *, ref_adata=None, query_adata=None, ...)`
Fixed-reference bipartite UMAP SGD layout optimization (Option 1).

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `source` | *(required)* | `(n_query, n_ref)` sparse/dense non-negative bipartite adjacency matrix (or optional `CellMapper` object). |
| `ref_umap` | `None` | `(n_ref, n_dims)` reference coordinates or reference `AnnData` object (reads `.obsm[obsm_key]`). |
| `ref_adata` | `None` | Reference `AnnData` object containing `.obsm[obsm_key]` (alternative to `ref_umap`). |
| `query_adata` | `None` | Query `AnnData` object (validated against `W.shape[0]`; used by `init="query_obsm"`, `init_obsm_key`, and `key_added`). |
| `min_dist`, `spread` | `0.1`, `1.0` | UMAP curve hyperparameters used to fit `(a, b)`. Use `min_dist=0.5` for Scanpy reference UMAPs. |
| `a`, `b` | `None`, `None` | Explicit UMAP curve parameters overriding `(spread, min_dist)`. |
| `auto_scale` | `False` | Temporarily rescales coordinates to native `spread` scale during SGD; useful for rescaled UMAPs (e.g., `[0, 1]` or `[-100, 100]`). |
| `n_epochs` | `100` | Number of SGD optimization epochs. |
| `learning_rate` | `1.0` | Initial learning rate $\alpha$ (linearly annealed to `0`). |
| `repulsion_strength` | `1.0` | Repulsive weight $\gamma$ on negative samples. |
| `negative_sample_rate` | `5.0` | Negative reference samples per positive edge sample. |
| `clip_value` | `4.0` | Per-coordinate gradient clipping bound (ignored with a warning under `backend="umap"`). |
| `init` | `"irls"` | `"irls"`, `"kde_mode"`, `"medoid"`, `"top_neighbor"`, `"weighted_mean"`, `"query_obsm"`, or any `(n_query, n_dims)` array-like. |
| `init_obsm_key` | `None` | Key in `query_adata.obsm` to use for initialization (mutually exclusive with explicit non-default `init`). |
| `init_sigma`, `init_kernel` | `None`, `"cauchy"` | Bandwidth and kernel used by `"irls"` or `"kde_mode"` initialization. |
| `weight_norm` | `"row_max"` | `"row_max"` (scales each row's max edge to `1.0`), `"global_max"`, or `"none"` (treats weights as raw probabilities in `(0, 1]`). |
| `weight_power` | `1.0` | Optional exponent `w ** weight_power` applied to input weights before optimization. |
| `backend` | `"auto"` | `"auto"` (`numba` → `numpy`), `"numba"`, `"umap"` (opt-in `umap-learn`), or `"numpy"`. |
| `batch_size` | `4096` | Maximum query batch size (adaptively bounded for ragged graphs). |
| `obsm_key`, `matrix_attr` | `"X_umap"`, `None` | Key in `ref_adata.obsm`, and optional matrix attribute name for wrapper objects. |
| `key_added` | `None` | Writes projected coordinates to `query_adata.obsm[key_added]` (requires `query_adata`). |
| `return_details` | `False` | Return a `ProjectionResult` with diagnostics instead of only the `np.ndarray`. |
| `random_state` | `0` | `int`, `np.random.Generator`, or `None` for negative sampling and scale estimation. |
| `verbose` | `False` | If `True`, print timestamped progress messages (`[YYYY-MM-DD HH:MM:SS] (+  X.XXs)`) to stdout. |

### `project_umap_irls(source, ref_umap=None, *, ref_adata=None, query_adata=None, ...)`
2D-geometry-aware non-linear IRLS projection (Option 2).

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `source`, `ref_umap`, `ref_adata`, `query_adata` | *(same as above)* | Bipartite matrix + reference/query inputs. |
| `kernel` | `"cauchy"` | `"cauchy"`, `"gaussian"`, `"umap"`, or `"l1"`. |
| `sigma` | `None` | 2D spatial bandwidth; automatically calibrated via `estimate_umap_scale` when `None`. |
| `sigma_mult` | `2.0` | Multiplier applied to the auto-estimated local scale when `sigma is None`. |
| `a`, `b` | `None`, `None` | Curve parameters when `kernel="umap"`. |
| `init` | `"kde_mode"` | `"kde_mode"`, `"medoid"`, `"top_neighbor"`, `"weighted_mean"`, `"query_obsm"`, or any `(n_query, n_dims)` array-like. |
| `init_obsm_key` | `None` | Key in `query_adata.obsm` to use for initialization. |
| `max_iter`, `tol` | `25`, `1e-4` | Maximum IRLS iterations and relative convergence tolerance (`tol * sigma`). |
| `weight_power` | `1.0` | Optional exponent applied to input weights before IRLS. |
| `batch_size` | `2048` | Maximum query cell batch size (adaptively bounded for ragged graphs). |
| `max_init_neighbors` | `256` | Maximum neighbors per cell used in pairwise mode search during initialization. |
| `obsm_key`, `matrix_attr`, `key_added` | `"X_umap"`, `None`, `None` | Keys for reading from `ref_adata.obsm` and writing to `query_adata.obsm`. |
| `return_details` | `False` | Return a `ProjectionResult` including `effective_weights` and `diagnostics`. |
| `random_state` | `0` | `int`, `np.random.Generator`, or `None` for subsampled scale estimation (`>5000` cells). |
| `verbose` | `False` | If `True`, print timestamped progress messages (`[YYYY-MM-DD HH:MM:SS] (+  X.XXs)`) to stdout. |

### `ProjectionResult`
Frozen dataclass (`@dataclass(frozen=True, slots=True)`) returned when `return_details=True`:
- `embedding` (`NDArray[np.float64]`): `(n_query, n_dims)` projected coordinates.
- `method` (`Literal["sgd", "irls"]`): Projection method used.
- `effective_weights` (`scipy.sparse.csr_matrix | None`): Final row-stochastic 2D-reweighted bipartite matrix (for Option 2).
- `sigma` (`float | None`): Spatial bandwidth used.
- `params` (`dict[str, Any]`): Resolved hyperparameters and backend.
- `diagnostics` (`ProjectionDiagnostics`): Typed dict containing:
  - `outlier_weight_fraction`: Fraction of original graph weight lying at 2D distance $> 2\sigma$ from the projected coordinate.
  - `neighbor_spread`: Weighted RMS 2D distance from projected coordinate to original neighbors.
  - `shift_from_linear`: Euclidean shift relative to the standard linear weighted average.
  - `effective_n_neighbors`: Inverse Simpson index $1 / \sum_j m_{ij}^2$ of surviving weights.
  - `sigma`: Bandwidth used to compute the outlier radius.

### Helper Functions
- `extract_bipartite_inputs(source, ref_umap=None, *, ref_adata=None, query_adata=None, ...)` — validates and normalizes inputs into `(W, ref_coords, query_adata)`.
- `estimate_umap_scale(ref_umap, W=None, ...)` — scale-invariant 2D neighborhood bandwidth estimator.
- `initialize_query_embedding(W, ref_umap, ...)` — standalone robust initializer (`"kde_mode"`, `"medoid"`, `"top_neighbor"`, `"weighted_mean"`).
- `find_ab_params(spread=1.0, min_dist=0.1)` — UMAP `(a, b)` curve fitter matching `umap-learn` and `uwot`.
- `make_epochs_per_sample(weights, n_epochs, *, normalize=True)` — UMAP edge-sampling schedule helper.
- `linear_weighted_average(W, ref_umap)` — standard barycentric baseline.
- `compute_projection_diagnostics(W, ref_umap, projected, ...)` — computes diagnostic metrics for any projected embedding.

---

## Development: Tests, Type Checking & Linting

```bash
# Run pytest suite with coverage
pytest --cov=umap_transfer

# Strict static type checking
mypy --strict umap_transfer tests examples

# Lint and formatting check
ruff check umap_transfer tests examples

# Run synthetic failure-mode benchmark
python examples/benchmark_demo.py
```

---

## Further Documentation

- [Principles of `umap_transfer`](docs/principles.md) — intuitive plain-language guide for analysts alongside the full mathematical and algorithmic foundations for experts.
- [Interaction Log & Implementation History](docs/interaction_and_history.md) — chronological record of the design discussion, dual-subagent code review, and commit-by-commit implementation and fixing history.

