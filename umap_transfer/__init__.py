"""Non-linear UMAP projection from bipartite kNN graphs, AnnData, or CellMapper."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal, overload

from ._types import (
    AnnDataLike,
    FloatArray,
    ProjectionDiagnostics,
    ProjectionMethod,
    RefInputLike,
    SourceLike,
)
from .io import (
    ProjectionResult,
    compute_projection_diagnostics,
    estimate_umap_scale,
    extract_bipartite_inputs,
    linear_weighted_average,
)
from .irls import initialize_query_embedding, project_umap_irls
from .sgd import find_ab_params, make_epochs_per_sample, project_umap_sgd

try:
    __version__ = version("umap-transfer")
except PackageNotFoundError:
    __version__ = "0.1.0"


@overload
def project_umap(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    method: ProjectionMethod = "sgd",
    return_details: Literal[False] = False,
    verbose: bool = False,
    **kwargs: Any,
) -> FloatArray: ...


@overload
def project_umap(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    method: ProjectionMethod = "sgd",
    return_details: Literal[True],
    verbose: bool = False,
    **kwargs: Any,
) -> ProjectionResult: ...


@overload
def project_umap(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    method: ProjectionMethod = "sgd",
    return_details: bool = ...,
    verbose: bool = False,
    **kwargs: Any,
) -> FloatArray | ProjectionResult: ...


def project_umap(
    source: SourceLike,
    ref_umap: RefInputLike | None = None,
    *,
    ref_adata: AnnDataLike | None = None,
    query_adata: AnnDataLike | None = None,
    method: ProjectionMethod = "sgd",
    return_details: bool = False,
    verbose: bool = False,
    **kwargs: Any,
) -> FloatArray | ProjectionResult:
    """Unified entry point for bipartite UMAP SGD and 2D-aware IRLS projection.

    Parameters
    ----------
    source : MatrixLike | CellMapperLike
        A ``(n_query, n_ref)`` bipartite weighted adjacency matrix (or optionally a
        fitted ``CellMapper``-like object).
    ref_umap : CoordsLike | AnnDataLike | None, default=None
        Reference UMAP coordinates of shape ``(n_ref, n_dims)``, or a reference
        ``AnnData`` object (reads ``.obsm[obsm_key]``). Alternative to ``ref_adata``.
    ref_adata : AnnDataLike | None, default=None
        Reference ``AnnData`` object containing ``.obsm[obsm_key]``.
    query_adata : AnnDataLike | None, default=None
        Query ``AnnData`` object used for reading initial coordinates
        (``init="query_obsm"`` / ``init_obsm_key``) and storing results in
        ``query_adata.obsm[key_added]``.
    method : {"sgd", "irls"}, default="sgd"
        - ``"sgd"``: Fixed-reference bipartite UMAP SGD layout optimization.
        - ``"irls"``: 2D-geometry-aware non-linear IRLS (Cauchy / Gaussian / UMAP / L1).
    return_details : bool, default=False
        If ``True``, return a :class:`ProjectionResult` with diagnostics.
    verbose : bool, default=False
        If ``True``, print timestamped progress messages to stdout.
    **kwargs
        Forwarded to :func:`project_umap_sgd` or :func:`project_umap_irls`.

    Returns
    -------
    FloatArray | ProjectionResult
        Projected query coordinates of shape ``(n_query, n_dims)``, or a
        :class:`ProjectionResult` when ``return_details=True``.

    Raises
    ------
    ValueError
        If ``method`` is neither ``"sgd"`` nor ``"irls"``, or if inputs fail validation.
    """
    if method == "sgd":
        return project_umap_sgd(
            source,
            ref_umap,
            ref_adata=ref_adata,
            query_adata=query_adata,
            return_details=return_details,
            verbose=verbose,
            **kwargs,
        )
    if method == "irls":
        return project_umap_irls(
            source,
            ref_umap,
            ref_adata=ref_adata,
            query_adata=query_adata,
            return_details=return_details,
            verbose=verbose,
            **kwargs,
        )
    raise ValueError(f"Unknown method='{method}'. Expected 'sgd' or 'irls'.")


__all__ = [
    "ProjectionDiagnostics",
    "ProjectionResult",
    "__version__",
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
