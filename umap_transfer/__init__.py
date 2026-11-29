"""Non-linear UMAP projection from bipartite kNN graphs and CellMapper objects."""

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
    ref_umap: Optional[np.ndarray] = None,
    *,
    method: Literal["sgd", "irls"] = "sgd",
    **kwargs: Any,
) -> Union[np.ndarray, ProjectionResult]:
    """Unified entry point for Option 1 (``method="sgd"``) and Option 2 (``method="irls"``).

    Parameters
    ----------
    source : CellMapper or scipy.sparse.spmatrix or np.ndarray
        A fitted ``CellMapper`` object or a ``(n_query, n_ref)`` bipartite weighted
        adjacency matrix.
    ref_umap : np.ndarray, optional
        Reference UMAP coordinates of shape ``(n_ref, n_dims)``. Required when
        ``source`` is a matrix; read automatically from ``source.reference.obsm``
        when ``source`` is a ``CellMapper`` object.
    method : {"sgd", "irls"}, default="sgd"
        - ``"sgd"`` (Option 1): Fixed-reference bipartite UMAP SGD layout optimization.
        - ``"irls"`` (Option 2): 2D-geometry-aware non-linear IRLS (Cauchy / Gaussian /
          UMAP / L1 mode-seeking).
    **kwargs
        Forwarded to :func:`project_umap_sgd` or :func:`project_umap_irls`.
    """
    if method == "sgd":
        return project_umap_sgd(source, ref_umap, **kwargs)
    if method == "irls":
        return project_umap_irls(source, ref_umap, **kwargs)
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
