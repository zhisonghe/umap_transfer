# Interaction Log & Implementation History

This document records the full design conversation, architectural decisions, multi-agent code reviews, and commit-by-commit implementation history of `umap_transfer`.

---

## 1. Interaction Log

### Phase 1 — Problem Formulation & Codebase Investigation
- **User problem:** Given a reference dataset with an existing 2D UMAP embedding and a query dataset projected into the same latent representation (yielding a bipartite weighted kNN graph between query and reference cells), generate a 2D UMAP embedding for the query cells that naturally recapitulates the reference UMAP.
- **Observed failure of linear projection (`cellmapper` style):** Computing a weighted average of reference neighbors' 2D UMAP coordinates ($Y_{\text{query}} = M Y_{\text{ref}}$) fails because UMAP is non-linear—an outlier reference neighbor sitting far away in 2D drags the mapped query cell into the empty void between clusters.
- **User hypotheses explored:**
  1. Leveraging the principle behind R's `uwot::umap_transform()`, which produces natural projections even though it normally expects latent embeddings rather than a precomputed bipartite weighted graph.
  2. Applying a universal non-linear transformation to the neighborhood graph weights to suppress outlier influence.
- **Codebase findings (`quadbio/cellmapper`, `jlmelville/uwot`, `lmcinnes/umap`, `satijalab/seurat`):**
  - `cellmapper` (`MappingOperator` + `map_obsm`) computes row-stochastic graph kernels (`gauss`, `scarches`, `inverse_distance`, `jaccard`, `hnoca`) and projects embeddings via linear barycentric averaging (weighted $L_2$ minimization in 2D space).
  - Both `uwot::umap_transform()` and `umap-learn`'s `.transform()` initialize with that exact weighted average (`init = "weighted"` / `init_transform`) and then run fixed-reference SGD layout optimization (`move_other = False`) minimizing UMAP's fuzzy cross-entropy. That layout optimization relies **only** on bipartite graph weights and fixed reference 2D coordinates—raw latent vectors are not required.
  - A pure weight-only transformation $w_{ij} \mapsto f(w_{ij})$ is blind to 2D UMAP geometry and cannot detect a high-weight latent neighbor that landed in a distant 2D island due to UMAP tearing. Making non-linear reweighting **2D-geometry-aware** bridges directly to UMAP's redescending Cauchy/*t*-UMAP attractive objective via IRLS.
- **Proposed options:**
  - **Option 1 (`project_umap_sgd`):** Direct fixed-reference bipartite UMAP SGD layout optimization with robust mode-seeking initialization.
  - **Option 2 (`project_umap_irls`):** Fast, deterministic, 2D-geometry-aware non-linear weight reweighting via IRLS (Cauchy / *t*-UMAP, Gaussian Mean-Shift, UMAP attractive loss, and $L_1$ geometric median).

### Phase 2 — Initial Python Implementation (Option 1 & Option 2)
- **User request:** Implement Option 1 and Option 2 in Python, accepting a `CellMapper` object or a bipartite weighted adjacency matrix together with the reference UMAP.
- **Key engineering choices:**
  - Lightweight runtime dependencies (`numpy` + `scipy` only), with optional acceleration via `numba` or `umap-learn`.
  - Vectorized slot-by-slot pure-NumPy SGD backend exploiting mutual independence across query cells when `ref_umap` is fixed (`move_other = False`).
  - Automatic scale-invariant 2D bandwidth estimation (`estimate_umap_scale`) and KDE-mode initialization (`"kde_mode"`).
  - Synthetic 4-scenario benchmark (`examples/benchmark_demo.py`) demonstrating ~25–45× lower outlier/split-cluster errors than linear averaging, plus spread preservation (`~0.97` vs `0.89`) in Option 1 due to negative-sampling repulsion.

### Phase 3 — Initializing from an Existing CellMapper-Projected UMAP
- **User request:** Confirm whether the procedure can be initialized with a given CellMapper-projected UMAP embedding.
- **Enhancement & verification:** Generalized `init` to accept any array-like and added `init="query_obsm"` to read an existing query embedding from `query.obsm[obsm_key]`. Verified convergence from linear midpoints even on an extreme 52%/48% split across 30 UMAP units.

### Phase 4 — Documentation, Git Initialization & Decoupling from `cellmapper`
- **User requests:**
  1. Create a `README.md` describing the methods, simple runnable example code, and API reference, and initialize git.
  2. Add installation instructions to `README.md`, and support passing `ref_adata`, `query_adata`, and the bipartite nearest-neighbor adjacency matrix `W` directly across the entire API so the package does not depend heavily on `cellmapper`.
- **Changes made:** Added first-class `ref_adata`, `query_adata`, and `init_obsm_key` support across all public functions; removed `cellmapper` from `pyproject.toml` optional dependencies while retaining duck-typed compatibility; reorganized `README.md` around bipartite matrices + arrays / `AnnData`.

### Phase 5 — Dual-Subagent Code Review (`/fullstack-dev-skills:python-pro`) & Python `>= 3.12` Upgrade
- **User requests:** Start two subagents to conduct a code review under `python-pro` standards, then fix all findings targeting `requires-python = ">=3.12"` (relying on `uv`/`pixi`/`conda` for environment setup).
- **Review findings resolved:** Vardi–Zhang modified Weiszfeld for `kernel="l1"`, monotone damped backtracking for `kernel="umap"` ($b > 1$), cached Numba JIT kernel with 1-indexed epoch schedule and active-edge filtering, `csr_array` & `sum_duplicates()` handling, `weight_norm="none"` fix, `py.typed` + `Protocol` + `TypedDict` + `@overload` under `mypy --strict`, `ruff` formatting, and `pytest` migration.

### Phase 6 — `docs/` Folder, Package Name Check, and GitHub Integration
- **User requests:**
  1. Create `docs/` recording the interaction, detailed implementation history, and a two-part principles guide (plain-language analyst guide + expert mathematical foundations).
  2. Check whether `umap_transfer` collides with any commonly used Python package (confirmed no PyPI/conda-forge or scverse namespace collision).
  3. Link the local repository to `git@github.com:zhisonghe/umap_transfer.git`, replace placeholder GitHub URLs in `README.md`, verify `.venv/` is gitignored, push `main`, and reorder `docs/principles.md` so Option 1 precedes Option 2.

### Phase 7 — Multi-Model Code Review (Claude Code + OpenAI Codex + Readability Subagent) & Refactor
- **User requests:** Call one **Claude Code** agent and one **OpenAI Codex** agent for independent read-only code reviews, plus one **Code Readability Subagent**, and apply the resulting fixes.
- **Outcome:** Both Claude and Codex confirmed zero Critical defects while surfacing subtle Major edge cases (`weight_power` post-processing order, dense-matrix `k_ref` OOM cap and huge-coordinate overflow in `estimate_umap_scale`, `NaN`/`Inf` scalar validation, `auto_scale=False` and zero-active-edge warnings, legacy `umap-learn` rejection) alongside high-impact readability refactors (`_SGDParams`, `eps` → `epochs_per_sample`, `CoordsLike`, fallback `return_details: bool` overloads, and split pytest suites).

### Phase 8 — Final Verification Review Pass (Verification Subagent + OpenAI Codex)
- **User request:** Run another round of code review to ensure no obvious issues remain, and synchronize `README.md`, `docs/principles.md`, and `docs/interaction_and_history.md`.
- **Outcome:** Zero Critical issues. Both reviewers independently caught `spread` skipping validation when explicit `(a, b)` are supplied and minor `backend="auto"` wording drift in `README.md`/`docs/principles.md`; the verification subagent additionally caught weight-scale-sensitive absolute backtracking tolerance for `kernel="umap"` ($b > 1$), 1-arg `__array__(dtype=None)` compatibility in `_SupportsArray`, unused `a_val` overflow on extreme non-UMAP scales, `bool` rejection in float validators, and pre-scaling near `±1e308` in `_normalize_coords_for_scale`. All items were fixed, covered with regression tests, and verified clean.

### Phase 9 — CellMapper Matrix Extraction, Large-Scale Benchmarking & Timestamped Verbose Logging
- **User requests:**
  1. Clarify how to extract the sparse mapping matrix `W` from a `CellMapper` object (resolving `AttributeError` when inspecting `cmap.query_to_ref.kernel_matrix` vs `mapping_matrix`).
  2. Analyze scalability for atlas-scale projections: Scenario 1 (`n_ref = 476,521`, `n_query = 54,598`, `k = 30`) and Scenario 2 (`n_ref = 2,270,959`, `n_query = 1,770,578`, `k = 30`). Measured Scenario 1 directly (`0.79 s` for IRLS; `31.1 s` / `48.1 s` for pure-NumPy SGD at 60 / 100 epochs).
  3. Add optional `verbose` progress messages with timestamps to all projection methods.
- **Changes made:** Added `log_progress` helper in `umap_transfer/io.py` emitting flushed `[YYYY-MM-DD HH:MM:SS] (+  X.XXs) [umap_transfer] ...` lines and wired `verbose: bool = False` through `project_umap`, `project_umap_sgd` (initialization, active edges, epoch/batch progress, diagnostics), and `project_umap_irls` (scale estimation, initialization, batch progress, diagnostics), with full unit test coverage and README updates.

---

## 2. Detailed Implementation History (Commit by Commit)

### Commit `0b84ec9` — Initial implementation of `umap_transfer`
*Date: 2026-11-29 08:32:51 +0100 | 9 files, +2,498 lines*
- Created `pyproject.toml`, `.gitignore`, `README.md`, `umap_transfer/{__init__,io,irls,sgd}.py`, `tests/test_umap_transfer.py`, and `examples/benchmark_demo.py`.
- Implemented Option 1 (`project_umap_sgd`) and Option 2 (`project_umap_irls`) with Cauchy, Gaussian Mean-Shift, UMAP, and $L_1$ kernels, robust initializers, `estimate_umap_scale`, diagnostics, and CellMapper-UMAP initialization (`init=query_umap` / `init="query_obsm"`).

### Commit `27caba3` — Support `AnnData` + bipartite matrix API directly & document installation
*Date: 2026-11-29 09:04:20 +0100 | 8 files changed, +462 / -211 lines*
- Added first-class `ref_adata`, `query_adata`, and `init_obsm_key` support across `project_umap`, `project_umap_sgd`, `project_umap_irls`, and `extract_bipartite_inputs`, validating `query_adata.n_obs == W.shape[0]` and writing results to `query_adata.obsm[key_added]`.
- Removed `cellmapper` from `pyproject.toml` optional dependencies and added Installation docs to `README.md`.

### Commit `a58c35d` — Address dual-subagent `python-pro` code review findings (Python `>= 3.12`)
*Date: 2026-11-29 09:42:23 +0100 | 11 files changed, +2,334 / -1,218 lines*
- Upgraded packaging to `requires-python = ">=3.12"`, added `umap_transfer/py.typed` and `umap_transfer/_types.py` (`Protocol`, `TypedDict`, `@overload`), and configured `mypy --strict`, `ruff`, and `pytest` in `pyproject.toml`.
- Implemented Vardi & Zhang (2000) modified Weiszfeld (`_step_l1_vardi_zhang`), monotone backtracking for `kernel="umap"` ($b > 1$), centered Gram pairwise distances, vectorized `effective_weights` assembly, module-level cached Numba JIT with 1-indexed epochs (`1..n_epochs`), `weight_norm="none"` support, `csr_array` + `sum_duplicates()` canonicalization, adaptive CSR batching, and `pytest` migration (22/22 passing).

### Commit `5106900` — Add `docs/` folder with principles guide and interaction/implementation history
*Date: 2026-11-29 09:48:37 +0100 | 3 files changed, +322 lines*
- Created `docs/principles.md` (analyst guide + expert mathematical foundations) and `docs/interaction_and_history.md`, and linked them from `README.md`.

### Commit `daf5d0d` — Update GitHub repository URLs in README
*Date: 2026-11-29 10:01:29 +0100 | 1 file changed, +2 / -2 lines*
- Linked `origin` to `git@github.com:zhisonghe/umap_transfer.git`, replaced placeholder URLs in `README.md`, and pushed `main` to GitHub.

### Commit `d03e843` — Order Option 1 before Option 2 in `docs/principles.md`
*Date: 2026-11-29 10:08:46 +0100 | 1 file changed, +53 / -53 lines*
- Reordered Part 1, Part 2, and the summary comparison table in `docs/principles.md` so Option 1 (`project_umap_sgd`) consistently precedes Option 2 (`project_umap_irls`).

### Commit `1c50c73` — Apply Claude, Codex, and readability review fixes
*Date: 2026-11-29 14:08:05 +0100 | 10 files changed, +1,749 / -1,127 lines*
- **Data & numerical hardening (`io.py`, `irls.py`, `sgd.py`):** Moved `W.eliminate_zeros()` *after* `weight_power` with duplicate-sum and power overflow checks; capped `k_ref` at `64`, queried `k_ref + 1` for non-self neighbors, and normalized coordinates to $O(1)$ in `estimate_umap_scale`; centralized finite-bound scalar validators; rejected legacy `umap-learn` lacking `move_other` unconditionally; warned on heavily rescaled references with `auto_scale=False` and on zero active edges; added `cache=True` to Numba JIT and `@lru_cache` to `find_ab_params`; accepted `np.random.Generator` for `random_state`; stored `embedding.copy()` in `query_adata.obsm`; started `b > 1` backtracking at `step=1.0`; skipped wasted KD-tree calls for `"medoid"` / `"top_neighbor"`; added an $O(1)$ fast path to `iter_adaptive_csr_batches`.
- **Readability & typing (`_types.py`, `__init__.py`, `irls.py`, `sgd.py`, `tests/`, `examples/`):** Replaced `ArrayLike` in `init` types with `CoordsLike` (catching string typos statically); added 3rd fallback `return_details: bool` overloads; introduced `_SGDParams`; renamed `eps` → `epochs_per_sample` in `sgd.py`; flattened `_sgd_kernel` and extracted `_apply_attractive_step` / `_apply_repulsive_steps` / `_resolve_scale_and_init`; split tests into 38 focused pytest tests with `TwoClusterFixture` and monotone-descent checks.

### Commit `f22b105` — Final Verification & Polish Pass
- Fixed all remaining items from the final Codex + Verification Subagent audit:
  - Validated `spread` unconditionally in `_resolve_ab_params` (even when explicit `a, b` are provided), preventing `ZeroDivisionError`/`NaN` with `auto_scale=True`.
  - Changed `kernel="umap"` ($b > 1$) backtracking improvement check to a relative tolerance (`curr_loss * (1 - tol)`) to preserve exact weight-scale invariance on tiny weights (`~1e-13`).
  - Relaxed `_SupportsArray.__array__` to `def __array__(self) -> NDArray[Any]` so 1-arg `__array__(self, dtype=None)` array-likes satisfy `CoordsLike` under `mypy --strict`.
  - Computed `1.0 / sigma**(2b)` only when `kernel == "umap"` (avoiding unused `OverflowError` on extreme coordinate scales for Cauchy/Gaussian/$L_1$).
  - Rejected `bool` in `require_positive` and `require_non_negative`, pre-scaled by `max(|ref_coords|)` before median subtraction in `_normalize_coords_for_scale` (preventing `±1e308` subtraction overflow), avoided an unnecessary `estimate_umap_scale` call when `return_details=True` with explicit `init_sigma`, and short-circuited SGD immediately when `n_active_edges == 0`.
  - Synchronized `README.md`, `docs/principles.md`, and `docs/interaction_and_history.md` with exact code behavior (`backend="auto"` = `numba` → `numpy`; `umap-learn` opt-in via `backend="umap"`; `b < 1` smoothing floor; `random_state` accepting `np.random.Generator`), and added regression tests for every fix above.

### Timestamped Verbose Progress Logging (Current Commit)
- Added `log_progress` in `umap_transfer/io.py` outputting `[YYYY-MM-DD HH:MM:SS] (+  X.XXs) [umap_transfer] ...` with `flush=True`.
- Added `verbose: bool = False` across `project_umap`, `project_umap_sgd`, and `project_umap_irls` (including all `@overload` signatures), reporting stage transitions, estimated/supplied `sigma`, initialization, active edge counts, epoch/batch milestones, diagnostics, and completion (while forwarding `verbose` to `umap-learn` when `backend="umap"`).
- Added `capsys` unit tests verifying silent default (`verbose=False`) and formatted timestamped output (`verbose=True`), and updated `README.md` API documentation.
