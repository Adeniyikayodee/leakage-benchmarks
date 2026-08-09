"""Provenance DAG and the closure operator C(L).

The analyst declares how every column of the design matrix was derived. Nodes
are data products, edges point from a product to the products derived from it.
Given a set of identified leaks L, the closure C(L) is L together with every
node that carries information from a node in L: the full set of pathways a
repair has to close, as against the one pathway the analyst noticed.

The whole estimator rests on this declaration being right. PLAN.md limitation
3 says so plainly: a wrong DAG gives a wrong closure. Nothing here can check
the declaration against reality, and the paper does not pretend otherwise.

Phase 1 is the skeleton. Signatures and errors are fixed here so that callers
written in later phases do not shift underneath the tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable

__all__ = ["NodeKind", "Node", "ProvenanceDAG", "CyclicProvenance", "UndeclaredNode"]


class NodeKind(str, Enum):
    """What a node is, which determines how the closure may cross it."""

    SOURCE = "source"  # raw input, derived from nothing in this graph
    DERIVED = "derived"  # intermediate product
    FEATURE = "feature"  # a column of the design matrix S
    LABEL = "label"  # the target y


class CyclicProvenance(ValueError):
    """Raised when the declared derivation graph contains a cycle."""


class UndeclaredNode(KeyError):
    """Raised when an edge or query names a node that was never declared."""


@dataclass(frozen=True)
class Node:
    name: str
    kind: NodeKind
    note: str = ""


class ProvenanceDAG:
    """A declared derivation graph over data products."""

    def __init__(self) -> None:
        raise NotImplementedError("Phase 2")

    # -- construction -----------------------------------------------------

    def add_node(self, name: str, kind: NodeKind | str, note: str = "") -> "ProvenanceDAG":
        raise NotImplementedError("Phase 2")

    def add_edge(self, parent: str, child: str) -> "ProvenanceDAG":
        """Declare that ``child`` was derived from ``parent``."""
        raise NotImplementedError("Phase 2")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProvenanceDAG":
        raise NotImplementedError("Phase 2")

    # -- queries ----------------------------------------------------------

    def validate(self) -> None:
        """Raise if the graph is cyclic or names an undeclared node."""
        raise NotImplementedError("Phase 2")

    def ancestors(self, name: str) -> frozenset[str]:
        raise NotImplementedError("Phase 2")

    def descendants(self, name: str) -> frozenset[str]:
        raise NotImplementedError("Phase 2")

    def closure(self, leaks: Iterable[str]) -> frozenset[str]:
        """C(L): every feature carrying information from a node in ``leaks``."""
        raise NotImplementedError("Phase 2")

    def features(self) -> frozenset[str]:
        """The nodes that are columns of the design matrix."""
        raise NotImplementedError("Phase 2")

    # -- reporting --------------------------------------------------------

    def to_dot(self) -> str:
        """Graphviz source, for Figure 1 and for the audit report."""
        raise NotImplementedError("Phase 7")
