# Interaction Log & Implementation History

This document records the design conversation, architectural decisions, multi-agent code review, and commit-by-commit implementation history of `umap_transfer`.

---

## 1. Interaction Log

### Phase 1 — Problem Formulation & Codebase Investigation
- **User problem:** Given a reference dataset with an existing 2D UMAP embedding and a query dataset projected into the same latent representation (yielding a bipartite weighted kNN graph between query and reference cells), generate a 2D UMAP embedding for the query cells that naturally recapitulates the reference UMAP.
- **Observed failure of linear projection (`cellmapper` style):** Computing a weighted average of reference neighbors' 2D UMAP coordinates ($Y_{\text{query}} = M Y_{\text{ref}}$) fails because UMAP is non-linear—e.g., an outlier reference neighbor sitting far away in 2D drags the mapped query cell into the empty void between clusters.
- **User hypotheses explored:**
  1. Leveraging the principle behind R's `uwot::umap_transform()`, which produces much more natural projections even though it normally expects latent embeddings rather than a precomputed bipartite weighted graph.
  2. Applying a universal non-linear transformation to the neighborhood graph weights to suppress outlier influence.
- **Codebase findings (`quadbio/cellmapper`, `jlmelville/uwot`, `lmcinnes/umap`, `satijalab/seurat`):**
  - `cellmapper` (`MappingOperator` + `map_obsm`) computes row-stochastic graph kernels (`gauss`, `scarches`, `inverse_distance`, `jaccard`, `hnoca`) and projects embeddings via linear barycentric averaging (weighted $L_2$ minimization in 2D space).
  - Both `uwot::umap_transform()` and `umap-learn`'s `.transform()` actually *initialize* with that exact same weighted average (`init = "weighted"` / `init_transform`), and then run fixed-reference SGD layout optimization (`move_other = False`) minimizing UMAP's fuzzy cross-entropy. That optimization relies **only** on the bipartite graph weights and fixed reference 2D coordinates—raw latent features are not required once the bipartite graph is built.
  - A pure weight-only transformation $w_{ij} \mapsto f(w_{ij})$ (power sharpening / softmax temperature) is blind to 2D UMAP geometry and cannot detect a high-weight latent neighbor that landed in a distant 2D island due to UMAP tearing. Making the non-linear reweighting **2D-geometry-aware** bridges directly to UMAP's redescending Cauchy/*t*-UMAP attractive objective via IRLS.
- **Proposed options:**
  - **Option 1 (`project_umap_sgd`):** Direct fixed-reference bipartite UMAP SGD layout optimization with robust mode-seeking initialization.
  - **Option 2 (`project_umap_irls`):** Fast, deterministic, 2D-geometry-aware non-linear weight reweighting via IRLS (Cauchy / *t*-UMAP, Gaussian Mean-Shift, UMAP attractive loss, and $L_1$ geometric median).
  - Additional baselines analyzed: weighted geometric median ($L_1$), 2D spatial consensus pruning, and latent-only weight sharpening.

### Phase 2 — Initial Python Implementation (Option 1 & Option 2)
- **User request:** Implement Option 1 and Option 2 in Python, accepting a `CellMapper` object or a bipartite weighted adjacency matrix together with the reference UMAP.
- **Key engineering choices:**
  - Zero heavy runtime dependencies (`numpy` + `scipy` only), with optional acceleration via `numba` or `umap-learn`.
  - Vectorized slot-by-slot pure-NumPy SGD backend exploiting complete independence across query cells when `ref_umap` is fixed (`move_other = False`).
  - Automatic scale-invariant 2D bandwidth estimation (`estimate_umap_scale`) and KDE-mode initialization (`"kde_mode"`) so split clusters snap cleanly to the dominant 2D mode.
  - Synthetic benchmark (`examples/benchmark_demo.py`) demonstrating ~25–45× lower outlier and split-cluster errors than linear averaging, plus spread-ratio preservation (`0.977` vs `0.888`) in Option 1 due to negative-sampling repulsion.
  - Pure-NumPy timing check on 10,000 query × 20,000 reference cells ($k = 15$): `0.16 s` for Option 2 (IRLS) and `2.77 s` for Option 1 (60-epoch SGD).

### Phase 3 — Initializing from an Existing CellMapper-Projected UMAP
- **User request:** Confirm whether the procedure can be initialized with a given CellMapper-projected UMAP embedding.
- **Enhancement & verification:**
  - Generalized `init` to accept any array-like (`np.ndarray`, `AnnData` `ArrayView`, `pandas.DataFrame`, Python lists) and added `init="query_obsm"` to read an existing embedding from `query.obsm[obsm_key]`.
  - Verified empirically on both the main benchmark and an extreme 52%/48% split across 30 UMAP units: Cauchy IRLS, log-sum-exp-stabilized Gaussian Mean-Shift, and Bipartite UMAP SGD all converged cleanly from the linear midpoint back into the dominant cluster.

### Phase 4 — Documentation, Git Initialization & Decoupling from `cellmapper`
- **User requests:**
  1. Write a `README.md` describing the methods, simple runnable example code, and API reference, and initialize git.
  2. Add installation instructions to `README.md`, and make sure all API functions directly support passing `ref_adata`, `query_adata`, and the bipartite nearest-neighbor adjacency matrix `W` so the package does not overly depend on `cellmapper`.
- **Changes made:**
  - Added first-class `ref_adata`, `query_adata`, and `init_obsm_key` support across `project_umap`, `project_umap_sgd`, `project_umap_irls`, and `extract_bipartite_inputs`, validating `query_adata.n_obs == W.shape[0]` and supporting `key_added` directly on `query_adata.obsm`.
  - Removed `cellmapper` from `pyproject.toml` optional dependencies while keeping duck-typed `CellMapper` compatibility.
  - Added installation instructions and reorganized `README.md` around bipartite matrices + arrays / `AnnData`.

### Phase 5 — Dual-Subagent Code Review (`/fullstack-dev-skills:python-pro`)
- **User request:** Start two subagents to perform a code review under `python-pro` standards.
- **Review architecture:** Launched two read-only `research` subagents in parallel with complementary scopes:
  1. **Algorithm & Edge-Case Reviewer:** Audited numerical stability, IRLS convergence, SGD schedules, sparse matrix pathologies, memory/performance hotspots, and behavioral test coverage.
  2. **Python Pro & Type-Safety Reviewer:** Audited `mypy --strict` compliance, `Protocol` / `TypedDict` / `@overload` design, PEP 561 `py.typed`, Ruff/Black formatting, code duplication, docstring/README accuracy, and `pytest` migration.
- **Major issues surfaced by the two reviewers:**
  - `kernel="l1"` (Weiszfeld) was trapped on the initial reference vertex (`dist_sq == 0` → `1e8` spike → early stop on iteration 1), and `kernel="umap"` oscillated when $b > 1$ (e.g., Scanpy's `min_dist=0.5`, $b \approx 1.334$) and lacked scale-invariant smoothing when $b < 1$.
  - Numba `@njit` kernel was recompiled on every call, failed to clamp `n_neg >= 0` when `negative_sample_rate < 1.0`, treated `-1.0` underflowed edge sentinels as firing every epoch, lacked edge shuffling, and hardcoded `seed = 0` when `random_state=None`.
  - `scipy.sparse.csr_array` crashed `W_out.max(axis=1).toarray()`, and duplicate sparse entries were not summed (`sum_duplicates()`).
  - `weight_norm="none"` was identical to `"global_max"`, and `n_epochs=1` performed zero updates due to 0-indexed `next_sample = epochs_per_sample >= 1.0`.
  - Missing `@overload` signatures for `return_details`, bare `np.ndarray` annotations, invariant Protocol fields, missing `py.typed`, duplicate validation/warnings in `project_umap_sgd(init="irls")`, OOM risks in 4D pairwise init tensors and ragged batches, and `unittest` → `pytest` migration gaps.

### Phase 6 — Fixing All Code Review Findings (Python `>= 3.12`)
- **User decision:** Proceed with fixing all findings and target `requires-python = ">=3.12"` (relying on `uv` / `pixi` / `conda` for environment setup).
- **Resolution & verification:** Implemented every Critical, Major, and Minor fix (detailed below), created a local Python 3.14 `.venv` via `uv`, and verified `mypy --strict` (0 issues), `ruff check` (0 issues), `ruff format --check` (0 diffs), and `pytest --cov=umap_transfer` (22/22 passing, 0 warnings).

---

## 2. Detailed Implementation History (Commit by Commit)

### Commit `0b84ec9` — Initial implementation of `umap_transfer`
*Date: 2026-11-29 08:32:51 +0100 | 9 files, +2,498 lines*

- Created package skeleton: `pyproject.toml`, `.gitignore`, `README.md`, `umap_transfer/{__init__,io,irls,sgd}.py`, `tests/test_umap_transfer.py`, and `examples/benchmark_demo.py`.
- Implemented Option 2 (`project_umap_irls`) with Cauchy, Gaussian Mean-Shift, UMAP, and $L_1$ kernels, KDE-mode / medoid / top-neighbor / weighted-mean / custom-array initializers, `estimate_umap_scale`, `effective_weights`, and per-cell diagnostics (`compute_projection_diagnostics`).
- Implemented Option 1 (`project_umap_sgd`) with `find_ab_params`, `make_epochs_per_sample`, row-max / global-max / none weight normalization, `auto_scale`, and three backends (`numba`, `umap-learn`, and vectorized pure-NumPy slot-by-slot SGD).
- Added support for initializing from a precomputed query embedding (`init=query_umap` or `init="query_obsm"`).
- Verified with 10 `unittest` tests and the synthetic 4-scenario benchmark.

### Commit `27caba3` — Support `AnnData` + bipartite matrix API directly & document installation
*Date: 2026-11-29 09:04:20 +0100 | 8 files changed, +462 / -211 lines*

- Refactored `extract_bipartite_inputs`, `project_umap`, `project_umap_sgd`, and `project_umap_irls` to accept `ref_adata` (positional or keyword), `query_adata`, and `init_obsm_key` directly alongside a bipartite weighted adjacency matrix `W`.
- Added `query_adata.n_obs == W.shape[0]` validation and fast `key_added` writing to `query_adata.obsm[key_added]`.
- Removed `cellmapper` from `pyproject.toml` optional dependencies (retaining duck-typed support).
- Updated `examples/benchmark_demo.py`, `tests/test_umap_transfer.py` (`test_anndata_plus_bipartite_matrix_api`, 11/11 passing), and `README.md` (with Installation section and AnnData-first examples).

### Commit `a58c35d` — Address code review findings (Python >= 3.12, `mypy --strict`, `ruff`, `pytest`, IRLS/SGD fixes)
*Date: 2026-11-29 09:42:23 +0100 | 11 files changed, +2,334 / -1,218 lines*

Detailed breakdown of all fixing steps applied in this commit:

1. **Packaging & Modern Python 3.12+ Typing (`pyproject.toml`, `umap_transfer/py.typed`, `umap_transfer/_types.py`, `umap_transfer/__init__.py`):**
   - Set `requires-python = ">=3.12"`, bumped `numpy>=1.26` / `scipy>=1.12`, added `py.typed` (PEP 561) with `[tool.setuptools.package-data]`, and configured `[tool.mypy]` (`strict = true`), `[tool.ruff]` (`line-length = 88`), and `[tool.pytest.ini_options]`.
   - Created `umap_transfer/_types.py` defining covariant `AnnDataLike(Protocol)` (`@property def obsm`), structural `CellMapperLike` protocols, `ProjectionDiagnostics(TypedDict)`, `FloatArray` / `IntArray` / `BoolArray`, and cleanly separated `BaseInitType` / `IRLSInitType` / `SGDInitType`.
   - Added `@overload` pairs for `return_details: Literal[False]` vs `Literal[True]` on `project_umap`, `project_umap_sgd`, and `project_umap_irls`.
   - Exposed `__version__` via `importlib.metadata` and converted `ProjectionResult` to `@dataclass(frozen=True, slots=True)`.

2. **I/O, Sparse Matrix Safety & Adaptive Batching (`umap_transfer/io.py`):**
   - Converted all sparse inputs explicitly via `sparse.csr_matrix(raw_mat, dtype=np.float64, copy=True)` so `csr_array` / `csc_array` / `coo_array` work seamlessly without crashing `max(axis=1).toarray()`.
   - Added `W.sum_duplicates()` (after validating `isfinite` and `>= 0` so negative/positive duplicates cannot cancel) before `eliminate_zeros()` and `weight_power`.
   - Added `iter_adaptive_csr_batches(W, max_batch_rows, max_batch_nnz)` so high-degree outlier rows never force giant padded dense blocks.
   - Vectorized `estimate_umap_scale` using `pack_csr_batch` on sampled rows, excluded the anchor cell's `0.0` self-distance from per-cell medians, removed the `n_query == 10` cliff, and applied `sigma_mult` consistently when `n_ref < 2`.
   - Consolidated `_resolve_ref_coords`, `_row_normalize_csr`, `validate_query_adata_for_write` (fail-fast before optimization), and `resolve_query_obsm_init` (raising `ValueError` on conflicting `init` + `init_obsm_key`).

3. **IRLS Numerical & Memory Fixes (`umap_transfer/irls.py`):**
   - Implemented exact **Vardi & Zhang (2000) modified Weiszfeld** (`_step_l1_vardi_zhang`) with subgradient optimality test $\|R(y)\| \le \eta$ so `kernel="l1"` escapes coinciding initial vertices and converges to the exact geometric median.
   - Implemented scale-invariant smoothing (`eps_sq = (0.01 * sigma) ** 2`) for `kernel="umap"` with $b < 1$, and **monotone damped backtracking** (`_step_umap_b_gt_1`) for $b > 1$ (eliminating oscillation at Scanpy's `b ≈ 1.334`).
   - Added `_normalize_weights_safe` and finite-shift guards so weight underflow/overflow never teleports points to `[0, 0]`; validated custom `init` finiteness on non-empty rows; enforced `NaN` on zero-degree rows consistently.
   - Replaced the 4D `(m, k, k, D)` distance tensor in `_init_batch` with sub-chunked centered Gram-matrix squared distances (`_pairwise_dist_sq_batched`, bounded to ~64 MB peak).
   - Replaced the per-row Python loop for `effective_weights` assembly with a single vectorized assignment `eff_data[s_nnz:e_nnz] = final_eff_w[v_wts > 0.0]`.
   - Extracted `_run_irls_core` for direct reuse by `project_umap_sgd(init="irls")`.

4. **SGD Schedule, Numba Cache & Backend Parity Fixes (`umap_transfer/sgd.py`):**
   - Moved `@numba.njit` compilation to a module-level `@functools.lru_cache(maxsize=1)` factory (`_get_numba_sgd_kernel`), dropped `fastmath=True`, added per-epoch edge shuffling, fixed `random_state=None` seeding, and guarded `n_neg > 0` and `epochs_per_sample[edge] <= 0.0`.
   - Switched NumPy and Numba SGD loops to **1-indexed epochs** (`1 .. n_epochs`) with `next_neg = 0`, fixing `n_epochs=1` (now performs 1 full pass) and `negative_sample_rate < 1.0`.
   - Updated `make_epochs_per_sample(..., normalize=...)` to require `n_samples >= 1.0` (preventing subnormal division overflow warnings and filtering dead edges) and honor raw weights in `(0, 1]` when `weight_norm="none"`.
   - Added `_prepare_active_edges` and `_dispatch_sgd_backend`, warned if `clip_value != 4.0` under `backend="umap"`, validated `min_dist < 3 * spread` in `find_ab_params` with `bounds=(0.0, np.inf)`, avoided copying `ref_coords` when `auto_scale=False`, and eliminated duplicate `estimate_umap_scale` / `extract_bipartite_inputs` calls.

5. **Test Suite, Docs & Final Verification:**
   - Migrated `tests/test_umap_transfer.py` to typed `pytest` (22 tests) covering Vardi–Zhang $L_1$ Fermat-point optimality, `kernel="umap"` across $b \in \{0.5, 0.9, 1.334\}$, `csr_array` + duplicate entries, `n_epochs=0/1`, `weight_norm="none"` vs `"global_max"`, `negative_sample_rate=0.5`, tiny `1e-320` weights, single-warning guarantee, multi-batch consistency, 3D embeddings, empty queries, and full error validation.
   - Updated `README.md` (`uv`/`conda`/`pixi` installation + complete API tables) and `examples/benchmark_demo.py`.
   - Final checks in `.venv` (Python 3.14.10):
     - `mypy --strict umap_transfer tests examples`: **0 issues in 7 files**
     - `ruff check` & `ruff format --check`: **0 issues**
     - `pytest --cov=umap_transfer`: **22/22 passed, 0 warnings**

### Phase 7 — Multi-Model Code Review (Claude Code + OpenAI Codex + Readability Subagent) & Hardening Pass
- **User requests:**
  1. Run one **Claude Code** agent and one **OpenAI Codex** agent in read-only mode to perform independent code reviews, plus a dedicated **Code Readability Subagent**.
  2. Apply the consensus Major bug fixes and high-impact readability refactors.
- **Consensus & high-impact improvements implemented:**
  1. **Post-`weight_power` finiteness & zero-cleanup (`io.py`):** Validated `weight_power` as finite & positive, checked `sum_duplicates()` and `np.power()` for overflow, and moved `W.eliminate_zeros()` *after* `weight_power` so underflowed zeros never crash `effective_weights` alignment or teleport cells to `[0, 0]`.
  2. **Scale estimation hardening (`io.py`):** Capped `k_ref` at `64` (preventing multi-GB KD-tree allocations on dense matrices), queried `k_ref + 1` to measure the true non-self `k_ref`-th neighbor, and normalized coordinates to $O(1)$ before distance evaluation so extreme finite coordinates (e.g., `1e150`) never overflow.
  3. **Finite-bound scalar & helper validation (`io.py`, `irls.py`, `sgd.py`):** Added centralized `require_positive`, `require_non_negative`, `require_positive_int`, and `require_non_negative_int` validators (rejecting `NaN`, `Inf`, and `bool`), added canonical CSR coercion to exported helpers, and stored `embedding.copy()` in `query_adata.obsm` to prevent aliasing.
  4. **SGD safety & ergonomics (`sgd.py`):** Added warnings when `auto_scale=False` on heavily rescaled references and when zero edges are active over `n_epochs`; rejected legacy `umap-learn` lacking `move_other` unconditionally; enabled `cache=True` on Numba JIT; `@lru_cache`d `find_ab_params`; accepted `np.random.Generator` for `random_state`; recorded `query_obsm:<key>` and `n_active_edges` in `params`.
  5. **Readability & strict typing (`_types.py`, `__init__.py`, `irls.py`, `sgd.py`, `tests/`):**
     - Replaced `ArrayLike` in `init` types with `CoordsLike` (`NDArray | _SupportsArray | Sequence[Sequence[float]]`) so `init="typo"` is caught statically by `mypy --strict`.
     - Added 3rd fallback `return_details: bool` `@overload`s across `project_umap`, `project_umap_sgd`, and `project_umap_irls` (collapsing `__init__.py`'s 4-branch dispatch).
     - Bundled internal SGD hyperparameters into `_SGDParams`, renamed `eps` → `epochs_per_sample` in `sgd.py`, flattened `_sgd_kernel` and removed orphaned underscores, extracted `_apply_attractive_step` / `_apply_repulsive_steps` / `_resolve_scale_and_init`, started `b > 1` backtracking at `step=1.0`, skipped wasted KD-tree scale estimation for `"medoid"` / `"top_neighbor"`, and added inline math comments.
     - Refactored `tests/test_umap_transfer.py` into 38 focused/parametrized pytest tests (with `TwoClusterFixture`, monotone-descent checks, and regression tests for every bug above).
- **Final validation (`.venv`, Python 3.14.10):**
  - `mypy --strict umap_transfer tests examples`: **0 issues in 7 files**
  - `ruff check` & `ruff format --check`: **0 issues**
  - `pytest --cov=umap_transfer`: **38/38 passed, 0 warnings** (`irls.py`: 98%, `_types.py`: 100%, overall: 85%)

