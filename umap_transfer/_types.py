"""Shared type aliases, protocols, and TypedDict definitions for umap_transfer."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any, Literal, Protocol, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

SparseLike = sparse.spmatrix | sparse.sparray
MatrixLike = sparse.spmatrix | sparse.sparray | NDArray[Any]

ProjectionMethod = Literal["sgd", "irls"]
KernelType = Literal["cauchy", "gaussian", "umap", "l1"]
BackendType = Literal["auto", "numpy", "numba", "umap"]
WeightNormType = Literal["row_max", "global_max", "none"]

BaseInitStrategy = Literal["kde_mode", "medoid", "top_neighbor", "weighted_mean"]
BaseInitType = BaseInitStrategy | ArrayLike
IRLSInitType = BaseInitStrategy | Literal["query_obsm"] | ArrayLike
SGDInitType = BaseInitStrategy | Literal["irls", "query_obsm"] | ArrayLike


class AnnDataLike(Protocol):
    """Minimal structural protocol for AnnData-like containers."""

    @property
    def obsm(self) -> MutableMapping[str, Any]: ...


class HasMappingMatrix(Protocol):
    """Protocol for mapping wrappers exposing ``mapping_matrix``."""

    @property
    def mapping_matrix(self) -> Any: ...


class HasMappingOperator(Protocol):
    """Protocol for mapping wrappers exposing ``mapping_operator``."""

    @property
    def mapping_operator(self) -> Any: ...


class HasKnn(Protocol):
    """Protocol for mapping wrappers exposing ``knn``."""

    @property
    def knn(self) -> Any: ...


class HasObsp(Protocol):
    """Protocol for mapping wrappers exposing ``obsp``."""

    @property
    def obsp(self) -> Mapping[str, Any]: ...


CellMapperLike = HasMappingMatrix | HasMappingOperator | HasKnn | HasObsp
SourceLike = MatrixLike | CellMapperLike
RefInputLike = ArrayLike | AnnDataLike


class ProjectionDiagnostics(TypedDict):
    """Per-cell diagnostic metrics comparing projected coordinates to neighbors."""

    outlier_weight_fraction: FloatArray
    neighbor_spread: FloatArray
    shift_from_linear: FloatArray
    effective_n_neighbors: FloatArray
    sigma: float


__all__ = [
    "AnnDataLike",
    "ArrayLike",
    "BackendType",
    "BaseInitStrategy",
    "BaseInitType",
    "BoolArray",
    "CellMapperLike",
    "FloatArray",
    "IRLSInitType",
    "IntArray",
    "KernelType",
    "MatrixLike",
    "ProjectionDiagnostics",
    "ProjectionMethod",
    "RefInputLike",
    "SGDInitType",
    "SourceLike",
    "SparseLike",
    "WeightNormType",
]
