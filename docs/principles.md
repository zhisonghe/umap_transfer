# Principles of `umap_transfer`

This document explains *why* naive UMAP projection breaks down and *how* `umap_transfer` solves it. It is organized in two parts:

- **[Part 1 — Intuitive Guide (For Analysts & Practitioners)](#part-1--intuitive-guide-for-analysts--practitioners):** Plain-language explanation with practical guidance on choosing methods, tuning parameters, and interpreting diagnostics.
- **[Part 2 — Mathematical & Algorithmic Foundations (For Experts)](#part-2--mathematical--algorithmic-foundations-for-experts):** Formal objectives, influence functions, majorization/IRLS convergence, Vardi–Zhang geometric medians, fixed-reference bipartite UMAP SGD, and scale calibration.

---

## Part 1 — Intuitive Guide (For Analysts & Practitioners)

### The Core Problem: Why Averaging UMAP Coordinates Goes Wrong

Suppose you have already built a nice 2D UMAP of a reference atlas (say, 100,000 cells organized into well-separated cell-type islands). Now you map a new query dataset into the same latent space (PCA, scVI, Harmony, scArches, etc.) and find each query cell's $k$ nearest reference neighbors along with similarity weights.

How should you place each query cell onto the reference 2D UMAP?

The simplest approach—used in tools like `cellmapper.map_obsm`—is to take the **weighted average** of the 2D UMAP coordinates of each query cell's reference neighbors. Unfortunately, UMAP is a highly curved, non-linear map of high-dimensional space, and taking a straight-line average on a curved map creates three familiar visual artifacts:

1. **Cells floating in empty space ("outlier drag"):**
   Imagine a query cell whose 15 nearest reference neighbors include 13 cells in the T-cell island on the left and 2 cells in the NK-cell island far on the right (either because of noise or because UMAP split a boundary between two similar states into separate islands). A weighted average lands somewhere in the empty white space *between* the two islands—where no real cells exist.
2. **Collapsing inside curved shapes:**
   If a reference population forms a crescent, ring (e.g., cell cycle), or U-shaped trajectory, averaging neighbors along the curve pulls projected points into the hollow center of the shape.
3. **Shrinking toward cluster centers:**
   Even when all $k$ neighbors sit inside the same clean cluster, averaging 15–30 points always pulls points inward toward the cluster's center. As a result, query cells look unnaturally "clumped" in the middle of clusters instead of filling out the boundaries like the reference cells.

### Why Simply "Sharpening" Neighbor Weights Isn't Enough

A natural first idea is: *"What if I sharpen the graph weights (for example, squaring weights or taking only the top 3 neighbors) so outliers have less influence?"*

This helps **only when** the outlier neighbor happens to be weaker in the latent space. Often, however, a reference cell is genuinely very close in the high-dimensional latent space (high weight—even one of the top 3 neighbors!), yet ended up in a faraway island on the 2D UMAP because 2D embeddings inevitably have to "tear" high-dimensional neighborhoods somewhere.

Because a weight-only formula never looks at the **2D UMAP positions** of the neighbors, it cannot tell that one high-weight neighbor is sitting 15 units away from all the others.

### How `umap_transfer` Solves This: Two Options

Both methods in `umap_transfer` look at **both** the latent-space neighbor weights **and** where those neighbors actually live on the 2D reference UMAP.

#### Option 1 — Bipartite UMAP SGD (`project_umap_sgd`)
*Think of this as "running `uwot::umap_transform()` directly on your neighbor graph."*

When you run `uwot::umap_transform()` in R or `umap.transform()` in Python, the secret to its natural look is a two-force tug-of-war while holding the reference UMAP completely frozen:

1. **Attractive pull (that ignores distant outliers):**
   Every connected reference neighbor pulls the query cell toward it—*except* UMAP's pull force peaks at short range and fades to zero at long distances. So a distant outlier neighbor automatically stops pulling.
2. **Gentle repulsion ("personal space"):**
   Randomly sampled reference cells gently push the query cell away. This stops query cells from piling up on top of cluster centers and lets them spread out to match the natural density and silhouette of the reference UMAP.

`project_umap_sgd` runs this exact UMAP layout optimization directly from your bipartite weighted graph and reference UMAP—without needing raw latent features or a saved `uwot`/`umap-learn` model—and upgrades the starting guess from linear averaging to mode-seeking initialization (described in Option 2 below) so cells never get stranded in empty space.

#### Option 2 — 2D-Aware Robust Reweighting (`project_umap_irls`)
*Think of this as "smart voting in 2D space" — a fast, deterministic alternative when you don't need full SGD.*

1. **Find the dominant 2D neighborhood first (`init="kde_mode"`):**
   Before averaging anything, look at the 2D positions of a query cell's $k$ reference neighbors and ask: *"Where is the densest concentration of my neighbor weight on the 2D map?"* Even if neighbors are split 60%/40% across two islands, the cell starts firmly inside the 60% island rather than in the empty gap between them.
2. **Automatically downweight faraway 2D outliers (IRLS):**
   Now update the cell's 2D position iteratively. At each step, any neighbor that is close in 2D keeps its full latent weight, while any neighbor that sits far away in 2D gets its weight smoothly reduced toward **zero**.
   - With `kernel="cauchy"` (default), distant outliers fade away gently and reliably (matching the attractive half of UMAP).
   - With `kernel="gaussian"` (Mean-Shift), distant outliers are cut off even more sharply.
   - With `kernel="l1"`, the cell moves to the exact 2D weighted geometric median (the objective itself has no bandwidth parameter, though `kde_mode` initialization and stopping tolerance still use $\sigma$).
3. **Result:** Fast (milliseconds for tens of thousands of cells), never drops cells into empty space, and returns the **cleaned weight matrix** (`effective_weights`) showing which neighbors actually contributed.

*Trade-off:* Because Option 2 keeps only the attractive pull (without Option 1's negative-sampling repulsion), query points can still slightly tighten toward local peaks inside dense clusters.

### Practical Guide: Which Method & Settings Should I Choose?

| Situation | Recommended Choice | Key Settings |
| :--- | :--- | :--- |
| **Publication-quality visualization** matching reference cluster shapes and spread | **Option 1 (`project_umap_sgd`)** | Match `min_dist` to reference (`0.5` for Scanpy, `0.1` for Seurat/`uwot`/`umap-learn`) |
| **Very large datasets / fast exploratory mapping** or wanting a cleaned weight matrix | **Option 2 (`project_umap_irls`)** | `kernel="cauchy"` (smooth) or `kernel="gaussian"` (sharper outlier cutoff) |
| **Reference UMAP was rescaled** (e.g., to `[0, 1]` or `[-100, 100]`) | Either | Option 2 auto-adapts; for Option 1 pass `auto_scale=True` |
| **You already have a CellMapper UMAP** and want to refine it | Either | Pass `init=query_umap` or `init_obsm_key="X_umap"` |

### Reading the Built-in Quality Diagnostics

When you pass `return_details=True`, `result.diagnostics` gives you per-cell QC metrics for free:
- **`outlier_weight_fraction`**: Fraction of a cell's original latent neighbor weight that lies far ($> 2\sigma$) from its final 2D location.
  - Near `0.0`: Clean, unambiguous mapping (all neighbors agree in 2D).
  - High (e.g. `0.3–0.5`): The cell sits on a UMAP tear boundary, is a transitional state, doublet, or novel query-only population—great to plot on the UMAP as a confidence overlay!
- **`shift_from_linear`**: How far the cell moved compared to standard linear averaging. Directly highlights which cells were "rescued" from empty space.
- **`effective_n_neighbors`**: Effective number of reference neighbors contributing after 2D outlier suppression (Option 2).

---

## Part 2 — Mathematical & Algorithmic Foundations (For Experts)

### Problem Statement

Let $Y_{\text{ref}} = \{y_j^{\text{ref}}\}_{j=1}^{N_{\text{ref}}} \subset \mathbb{R}^D$ (typically $D = 2$) be a fixed reference embedding, and let $W \in \mathbb{R}_{\ge 0}^{N_{\text{query}} \times N_{\text{ref}}}$ be a sparse bipartite weighted adjacency matrix encoding latent-space similarities between query cell $i$ and its reference neighborhood $\mathcal{N}(i) = \{j : w_{ij} > 0\}$. We seek query coordinates $Y_{\text{query}} = \{y_i\}_{i=1}^{N_{\text{query}}} \subset \mathbb{R}^D$ faithful to both the bipartite topology $W$ and the geometry and local density of $Y_{\text{ref}}$.

### Why Linear Barycentric Projection Fails: Unbounded Influence

Row-stochastic linear mapping $y_i^{\text{lin}} = \sum_{j \in \mathcal{N}(i)} M_{ij} y_j^{\text{ref}}$ (with $M_{ij} = w_{ij} / \sum_m w_{im}$) is the unique minimizer of the weighted squared Euclidean loss:

$$\mathcal{L}_{L_2}(y_i) = \frac{1}{2}\sum_{j \in \mathcal{N}(i)} w_{ij} \|y_i - y_j^{\text{ref}}\|_2^2, \qquad \nabla \mathcal{L}_{L_2}(y_i) = \sum_{j \in \mathcal{N}(i)} w_{ij} (y_i - y_j^{\text{ref}})$$

From the perspective of M-estimation, its influence function $\psi(d) = \ell'(d) = d$ is **unbounded** as $d = \|y_i - y_j^{\text{ref}}\|_2 \to \infty$:
- A single distant neighbor at distance $L$ with weight $\epsilon$ shifts the estimate by $\epsilon L$, which diverges as $L \to \infty$ (0% breakdown point).
- Because $y_i^{\text{lin}}$ lies strictly inside $\operatorname{conv}(\{y_j^{\text{ref}}\}_{j \in \mathcal{N}(i)})$, any non-convex manifold or multi-modal neighborhood places $y_i^{\text{lin}}$ off the data support.
- Assuming locally i.i.d. reference neighbors around a point with local variance $\Sigma$, $\operatorname{Cov}(y_i^{\text{lin}}) \approx (\sum_j M_{ij}^2) \Sigma = \frac{1}{k_{\text{eff}}} \Sigma$, explaining the systematic centroid contraction.

Moreover, any 2D-blind reweighting $w_{ij} \mapsto f(w_{ij})$ leaves the loss quadratic in 2D space and cannot distinguish a high-weight neighbor placed on a distant UMAP island by a manifold tear from inlier neighbors in the same island.

---

### Option 1: Fixed-Reference Bipartite UMAP SGD (`project_umap_sgd`)

Option 1 optimizes the **full UMAP bipartite fuzzy cross-entropy** holding $Y_{\text{ref}}$ fixed (`move_other = False`):

$$\mathcal{L}_{\text{UMAP}}(y_i) = \sum_{j \in \mathcal{N}(i)} w'_{ij} \log\!\big(1 + a \|y_i - y_j^{\text{ref}}\|_2^{2b}\big) + \gamma \sum_{k \sim \mathcal{U}(1..N_{\text{ref}})} \log\!\left(1 + \frac{1}{a \|y_i - y_k^{\text{ref}}\|_2^{2b}}\right)$$

where $(a, b)$ are fitted to `(spread, min_dist)` via non-linear least squares (`find_ab_params`) matching `umap-learn` and `uwot`:
- Default `uwot` / `umap-learn` (`spread=1.0, min_dist=0.1`): $a \approx 1.577, b \approx 0.895$.
- Default Scanpy (`spread=1.0, min_dist=0.5`): $a \approx 0.583, b \approx 1.334$.

#### Gradient Updates & Redescending + Repulsive Balance
For an active bipartite edge $(i, j)$ at epoch $t \in \{1, \dots, T\}$ with annealed step size $\alpha_t = \alpha_0 (1 - (t - 1)/T)$:
- **Attractive update** (updating only $y_i$):
  $$g_{\text{attr}} = \operatorname{clip}\!\left(\frac{-2 a b\, d_{ij}^{2b-2}}{1 + a d_{ij}^{2b}}(y_i - y_j^{\text{ref}}),\; [-c, c]\right), \qquad y_i \leftarrow y_i + \alpha_t g_{\text{attr}}$$
  The force magnitude $\frac{2ab\, d^{2b-1}}{1 + a d^{2b}} \sim \frac{2b}{d} \to 0$ as $d \to \infty$ provides built-in redescending outlier resistance.
- **Repulsive updates** (`negative_sample_rate` random reference points $k$ per positive edge):
  $$g_{\text{rep}} = \operatorname{clip}\!\left(\frac{2 \gamma b}{(0.001 + d_{ik}^2)(1 + a d_{ik}^{2b})}(y_i - y_k^{\text{ref}}),\; [-c, c]\right), \qquad y_i \leftarrow y_i + \alpha_t g_{\text{rep}}$$
  Repulsion counteracts centroid shrinkage and reproduces the local density and spread of $Y_{\text{ref}}$.

#### Critical Implementation Details
1. **Weight normalization (`weight_norm`):**
   - `"row_max"` (default): Scales each row by $\max_m w_{im}$ so every query cell's strongest neighbor has weight $1.0$, matching UMAP's fuzzy simplicial set normalization ($\mu_i(j_{\text{nn1}}) = 1.0$) and preventing cells with flatter weight distributions from being starved of SGD steps.
   - `"global_max"`: Scales globally by $\max_{i,j} w_{ij}$.
   - `"none"`: Treats raw weights as probabilities already in $(0, 1]$ without rescaling by the global max.
2. **1-indexed epoch schedule & active-edge filtering:**
   Edges with $n_{\text{samples}} = T \cdot w'_{ij} \ge 1$ receive `epochs_per_sample` $= T / n_{\text{samples}} \in [1, T]$; edges below $1.0$ (including underflowing weights) are masked out (`-1.0`) and never fired. Using 1-indexed epochs $t = 1, \dots, T$ with `next_neg = 0` ensures `n_epochs=1` performs a full update pass and `negative_sample_rate < 1` never produces negative counts.
3. **Race-free vectorized pure-NumPy SGD:**
   Because $Y_{\text{ref}}$ is frozen, query cells are mutually independent. Packing adaptive batches into `(B, k_batch)` neighbor slots and iterating over shuffled slot indices `0 .. k_batch - 1` updates all active query cells simultaneously with direct indexing (zero `np.add.at` contention) while preserving exact per-cell sequential SGD semantics. Under `backend="auto"`, `_dispatch_sgd_backend` selects a module-level cached `@numba.njit` kernel (with per-epoch edge shuffling) when `numba` is installed and falls back to the vectorized NumPy backend; `umap.layouts.optimize_layout_euclidean(..., move_other=False)` (float32) is available explicitly via `backend="umap"`.
4. **Scale invariance (`estimate_umap_scale` & `auto_scale`):**
   `estimate_umap_scale` combines the median reference $k$-NN 2D spacing (`cKDTree`) with the vectorized median-of-medians intra-neighborhood 2D radius of query cells (excluding anchor self-distance `0.0`). With `auto_scale=True`, coordinates are divided by $s = \max(\text{base\_scale} / (0.5 \cdot \text{spread}), 10^{-12})$ during SGD and rescaled back afterward, making SGD invariant to arbitrary global rescaling of $Y_{\text{ref}}$.

---

### Option 2: 2D-Aware Redescending M-Estimation & IRLS (`project_umap_irls`)

Option 2 drops the stochastic repulsive term and isolates the **attractive robust M-estimation problem** in embedding space, solving for each query cell $i$ independently:

$$y_i^* = \arg\min_{y \in \mathbb{R}^D} \sum_{j \in \mathcal{N}(i)} w_{ij}\, \ell\!\left(\|y - y_j^{\text{ref}}\|_2\right)$$

Writing $\ell(d) = \phi(d^2)$, setting the gradient to zero yields the fixed-point equation:

$$\nabla \mathcal{L}(y) = 2 \sum_{j \in \mathcal{N}(i)} w_{ij}\,\phi'\!\left(d_{ij}^2\right)(y - y_j^{\text{ref}}) = 0 \implies y = \frac{\sum_{j \in \mathcal{N}(i)} \tilde{w}_{ij}(y)\, y_j^{\text{ref}}}{\sum_{j \in \mathcal{N}(i)} \tilde{w}_{ij}(y)}, \quad \tilde{w}_{ij}(y) = w_{ij}\,\phi'\!\left(d_{ij}^2\right)$$

Whenever $\phi(u)$ is **concave** in $u = d^2$ on $[0, \infty)$, the tangent hyperplane $\phi(u) \le \phi(u_0) + \phi'(u_0)(u - u_0)$ provides a global quadratic **Majorization-Minimization (MM)** upper bound, guaranteeing that Iteratively Reweighted Least Squares (IRLS) monotonically decreases $\mathcal{L}(y^{(t)})$ at every iteration with no step-size tuning.

#### Implemented Kernels and Their Mathematical Properties

1. **Cauchy / *t*-UMAP (`kernel="cauchy"`, default):**
   $$\phi(u) = \log\!\left(1 + \frac{u}{\sigma^2}\right), \qquad \phi'(u) = \frac{1}{\sigma^2 + u} \propto \frac{1}{1 + d^2 / \sigma^2}$$
   - $\phi''(u) = -(\sigma^2 + u)^{-2} < 0$: strictly concave in $u$, so IRLS is an exact MM algorithm.
   - Redescending influence function $\psi(d) = \frac{2d}{\sigma^2 + d^2} \sim \frac{2}{d} \to 0$ as $d \to \infty$, matching the exact attractive energy of *t*-UMAP ($a = 1/\sigma^2, b = 1$).

2. **Gaussian Mean-Shift (`kernel="gaussian"`):**
   $$\phi(u) = -\exp\!\left(-\frac{u}{2\sigma^2}\right), \qquad \phi'(u) \propto \exp\!\left(-\frac{d^2}{2\sigma^2}\right)$$
   - Strictly concave in $u$; IRLS is weighted Gaussian Mean-Shift on the 2D kernel density $\hat{p}_i(y) = \sum_j w_{ij} \exp(-\|y - y_j^{\text{ref}}\|^2 / 2\sigma^2)$.
   - Exponentially fast outlier decay ($\psi(d) \propto d e^{-d^2 / 2\sigma^2} \to 0$). Computed in log-space with per-row max subtraction (`log_eff - row_max`) to prevent `0/0` underflow when $d \gg \sigma$.

3. **Exact UMAP Attractive Loss (`kernel="umap"`):**
   $$\phi(u) = \log\!\left(1 + a u^b\right), \qquad \phi'(u) = \frac{a b\, u^{b-1}}{1 + a u^b}$$
   - **Regime $b \le 1$ (e.g., `umap-learn`/`uwot` default `min_dist=0.1` $\Rightarrow b \approx 0.895$):** $\phi(u)$ is concave in $u$, so IRLS is a valid MM majorizer. Strictly for $b < 1$, $u$ is smoothed by $u \mapsto u + (0.01\sigma)^2$ to avoid the $u^{b-1}$ singularity at $u = 0$ while preserving exact scale invariance (at $b = 1$, the smoothing term is $0$ and the formula reduces exactly to Cauchy).
   - **Regime $b > 1$ (e.g., Scanpy default `min_dist=0.5` $\Rightarrow b \approx 1.334$):** $\phi''(u) > 0$ for small $u$ (convex near 0), so undamped IRLS is *not* an MM majorizer and can enter 2-cycles between neighbors. `umap_transfer` detects $b > 1$ and uses the IRLS direction $p_i = y_i^{\text{IRLS}} - y_i^{(t)}$ (which is always a valid descent direction since $p_i = -\nabla \mathcal{L}(y_i) / H_i$ with $H_i > 0$) with vectorized backtracking line search (starting at step `1.0` with relative improvement tolerance for weight-scale invariance) on $\mathcal{L}(y)$, guaranteeing monotonic descent and eliminating oscillation.

4. **Weighted Geometric Median (`kernel="l1"`, Vardi & Zhang 2000):**
   $$\mathcal{L}_{L_1}(y) = \sum_{j \in \mathcal{N}(i)} w_{ij}\|y - y_j^{\text{ref}}\|_2$$
   - Strictly convex (unique minimizer for non-collinear neighbors), scale-free, with a **50% breakdown point** (bounded, non-redescending influence $\psi(d) = 1$).
   - Naive Weiszfeld smoothing $(d^2 + \epsilon^2)^{-1/2}$ stalls whenever $y^{(0)}$ coincides with a reference neighbor $y_{j^*}$ (weight $\sim 1/\epsilon$ traps the iterate on iteration 1). `umap_transfer` implements **Vardi & Zhang's (2000) modified Weiszfeld update**: partitioning neighbors into coinciding set $S_0 = \{j : d_{ij} \le 10^{-10}\sigma\}$ (total weight $\eta = \sum_{j \in S_0} w_{ij}$) and non-coinciding set $S_+$, let
     $$T(y) = \frac{\sum_{j \in S_+} \frac{w_{ij}}{d_{ij}} y_j^{\text{ref}}}{\sum_{j \in S_+} \frac{w_{ij}}{d_{ij}}}, \qquad R(y) = \sum_{j \in S_+} w_{ij} \frac{y_j^{\text{ref}} - y}{d_{ij}}, \qquad r = \|R(y)\|_2.$$
     If $r \le \eta$, $y$ satisfies $0 \in \partial \mathcal{L}_{L_1}(y)$ and is the **exact** global geometric median; otherwise the modified step $y_{\text{next}} = (1 - \eta/r) T(y) + (\eta/r) y$ provably escapes the vertex and monotonically decreases $\mathcal{L}_{L_1}$.

#### Non-Convexity & Mode-Seeking Initialization (`"kde_mode"`)
Because redescending objectives (both Option 1's UMAP cross-entropy and Option 2's Cauchy/Gaussian/UMAP losses) are non-convex in $y$, starting at the linear weighted mean can place an iterate near a saddle point in empty space between two split clusters. Initializing at the discrete neighbor maximizing weighted 2D kernel density:

$$j^* = \arg\max_{j \in \mathcal{N}(i)} \sum_{m \in \mathcal{N}(i)} w_{im} K_\sigma\!\big(y_j^{\text{ref}}, y_m^{\text{ref}}\big), \qquad y_i^{(0)} = y_{j^*}^{\text{ref}}$$

places every query cell inside the basin of attraction of its dominant 2D neighbor mode before IRLS or SGD refinement. Pairwise squared distances are computed via centered Gram matrices (sub-chunked to keep peak memory around ~130 MB at `k=256` without materializing a 4D `(m, k, k, D)` tensor).

---

### Summary Comparison

| Method | 2D Loss / Dynamics | Influence Function $\psi(d)$ | Outlier Breakdown | Spread Preservation | Complexity / Cell |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Linear average | $\sum w_{ij} d_{ij}^2$ | $\propto d$ (unbounded) | 0% | Shrinks ($\sim 1/k_{\text{eff}}$) | $O(kD)$ |
| **Option 1 (`sgd`)** | UMAP bipartite cross-entropy | Redescending + repulsion | High (mode-locked) | **Preserves ref spread** | $O(T_{\text{SGD}} k (1 + n_{\text{neg}}) D)$ |
| Option 2 (`cauchy` / `gaussian`) | $\sum w_{ij} \phi(d_{ij}^2)$ | Redescending ($\to 0$) | High (mode-locked) | Slight shrinkage | $O(T_{\text{IRLS}} kD)$ |
| Option 2 (`l1`) | $\sum w_{ij} d_{ij}$ | Bounded ($1$) | 50% | Slight shrinkage | $O(T_{\text{IRLS}} kD)$ |
