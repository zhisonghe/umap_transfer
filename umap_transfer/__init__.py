"""Non-linear UMAP projection from bipartite kNN graphs, AnnData objects, or CellMapper objects."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

import numpy as np

from .io import (
    ProjectionResult,
    compute_projection_diagnostics,
    estimate_umap_scale,
    extract_bipartite_inputs,
    linear_weighted_average,
)
from .irls import initialize_query_embedding, project_umap_irls
from .sgd import find_ab_params, make_epochs_per_sample, project_umap_sgd


def project_umap(
    source: Any,
    ref_umap: Optional[Any] = None,
    *,
    ref_adata: Optional[Any] = None,
    query_adata: Optional[Any] = None,
    method: Literal["sgd", "irls"] = "sgd",
    **kwargs: Any,
) -> Union[np.ndarray, ProjectionResult]:
    """Unified entry point for Option 1 (``method="sgd"``) and Option 2 (``method="irls"``).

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
        Query ``AnnData`` object used for reading initial coordinates
        (``init="query_obsm"`` / ``init_obsm_key``) and storing results in
        ``query_adata.obsm[key_added]``.
    method : {"sgd", "irls"}, default="sgd"
        - ``"sgd"`` (Option 1): Fixed-reference bipartite UMAP SGD layout optimization.
        - ``"irls"`` (Option 2): 2D-geometry-aware non-linear IRLS (Cauchy / Gaussian /
          UMAP / L1 mode-seeking).
    **kwargs
        Forwarded to :func:`project_umap_sgd` or :func:`project_umap_irls`.
    """
    if method == "sgd":
        return project_umap_sgd(
            source,
            ref_umap,
            ref_adata=ref_adata,
            query_adata=query_adata,
            **kwargs,
        )
    if method == "irls":
        return project_umap_irls(
            source,
            ref_umap,
            ref_adata=ref_adata,
            query_adata=query_adata,
            **kwargs,
        )
    raise ValueError(f"Unknown method='{method}'. Expected 'sgd' or 'irls'.")


__all__ = [
    "ProjectionResult",
    "compute_projection_diagnostics",
    "estimate_umap_scale",
    "extract_bipartite_inputs",
    "find_ab_params",
    "initialize_query_embedding",
    "linear_weighted_average",
    "make_epochs_per_sample",
    "project_umap",
    "project_umap_irls",
    "project_umap_sgd",
]
