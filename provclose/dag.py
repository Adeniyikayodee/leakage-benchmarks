"""Provenance DAG and the closure operator C(L).

The analyst declares how every column of the design matrix was derived. Nodes
are data products, edges point from a product to the products derived from it.
Given a set of identified leaks L, the closure C(L) is the set of features that
carry label information through the same route: the full set of pathways a
repair has to close, as against the one pathway the analyst noticed.

DEFINING THE CLOSURE

The obvious definition fails. "Every feature sharing an ancestor with a leak"
puts the whole design matrix in the closure, because in any real pipeline every
feature shares the raw input at the top of the graph. Terrain descriptors and
label-derived features both descend from the elevation model, and lumping them
together would make the closure useless.

What separates them is how close the shared ancestor sits to the label. So the
closure is taken from the PROXIMAL label-bearing ancestors of the identified
leaks:

    A_y            the label and everything it derives from
    B(l)           A_y intersected with l and its ancestors: the nodes through
                   which l could carry label information
    proximal(B)    the members of B with no descendant also in B, that is, the
                   ones closest to l rather than the raw inputs behind them
    C(L)           L, plus every feature with a proximal label-bearing ancestor
                   of some l in L among its own ancestors

On the synthetic generator this gives the right answer without being told it.
Each leak feature observes a subset of the label's latent factors. Two leak
features fall in the same closure exactly when their subsets intersect, so the
closure shrinks as the subsets are pushed apart. That is the phi mechanism, and
it falls out of the definition rather than being wired in beside it.

Terrain descriptors stay outside the closure: their proximal shared ancestor is
the elevation model, which is not a label determinant. Absolute elevation stays
outside too, which is correct. Support collapse is a different mechanism and the
paper treats it as one.

The estimator is only as good as the declaration. PLAN.md limitation 3 says so
plainly: a wrong DAG gives a wrong closure, and nothing here can check the
declaration against the world.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable

__all__ = [
    "NodeKind",
    "Node",
    "ProvenanceDAG",
    "CyclicProvenance",
    "UndeclaredNode",
    "NoLabelDeclared",
]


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


class NoLabelDeclared(ValueError):
    """Raised when a closure is requested on a graph with no label node."""


@dataclass(frozen=True)
class Node:
    name: str
    kind: NodeKind
    note: str = ""


class ProvenanceDAG:
    """A declared derivation graph over data products."""

    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}
        self._parents: dict[str, set[str]] = {}
        self._children: dict[str, set[str]] = {}

    # -- construction -----------------------------------------------------

    def add_node(self, name: str, kind: NodeKind | str, note: str = "") -> "ProvenanceDAG":
        if name in self._nodes:
            raise ValueError(f"node {name!r} is already declared")
        self._nodes[name] = Node(name=name, kind=NodeKind(kind), note=note)
        self._parents[name] = set()
        self._children[name] = set()
        return self

    def add_edge(self, parent: str, child: str) -> "ProvenanceDAG":
        """Declare that ``child`` was derived from ``parent``."""
        for n in (parent, child):
            if n not in self._nodes:
                raise UndeclaredNode(f"{n!r} is not declared; add_node it first")
        if parent == child:
            raise CyclicProvenance(f"{parent!r} cannot be derived from itself")
        self._parents[child].add(parent)
        self._children[parent].add(child)
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProvenanceDAG":
        import yaml

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        dag = cls()
        for entry in raw.get("nodes", []):
            dag.add_node(entry["name"], entry["kind"], entry.get("note", ""))
        for parent, child in raw.get("edges", []):
            dag.add_edge(parent, child)
        dag.validate()
        return dag

    # -- queries ----------------------------------------------------------

    def __contains__(self, name: object) -> bool:
        return name in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    @property
    def nodes(self) -> dict[str, Node]:
        return dict(self._nodes)

    def _require(self, name: str) -> None:
        if name not in self._nodes:
            raise UndeclaredNode(f"{name!r} is not declared in this graph")

    def validate(self) -> None:
        """Raise if the graph is cyclic. Kahn's algorithm."""
        indegree = {n: len(self._parents[n]) for n in self._nodes}
        queue = deque(n for n, d in indegree.items() if d == 0)
        seen = 0
        while queue:
            n = queue.popleft()
            seen += 1
            for c in self._children[n]:
                indegree[c] -= 1
                if indegree[c] == 0:
                    queue.append(c)
        if seen != len(self._nodes):
            stuck = sorted(n for n, d in indegree.items() if d > 0)
            raise CyclicProvenance(f"provenance graph contains a cycle among {stuck}")

    def _reach(self, name: str, adjacency: dict[str, set[str]]) -> frozenset[str]:
        self._require(name)
        out: set[str] = set()
        queue = deque(adjacency[name])
        while queue:
            n = queue.popleft()
            if n in out:
                continue
            out.add(n)
            queue.extend(adjacency[n])
        return frozenset(out)

    def ancestors(self, name: str) -> frozenset[str]:
        return self._reach(name, self._parents)

    def descendants(self, name: str) -> frozenset[str]:
        return self._reach(name, self._children)

    def features(self) -> frozenset[str]:
        return frozenset(n for n, node in self._nodes.items()
                         if node.kind is NodeKind.FEATURE)

    def label(self) -> str:
        labels = [n for n, node in self._nodes.items() if node.kind is NodeKind.LABEL]
        if not labels:
            raise NoLabelDeclared("no node of kind 'label' is declared")
        if len(labels) > 1:
            raise NoLabelDeclared(f"more than one label node declared: {sorted(labels)}")
        return labels[0]

    # -- the closure ------------------------------------------------------

    def label_bearing(self, name: str) -> frozenset[str]:
        """The nodes through which ``name`` could carry label information."""
        self._require(name)
        y = self.label()
        a_y = self.ancestors(y) | {y}
        return frozenset((self.ancestors(name) | {name}) & a_y)

    def _proximal(self, nodes: frozenset[str]) -> frozenset[str]:
        """Members with no descendant also in the set: the ones nearest the leak."""
        return frozenset(n for n in nodes if not (self.descendants(n) & nodes))

    def leak_sources(self, leaks: Iterable[str]) -> frozenset[str]:
        """The proximal label-bearing ancestors of the identified leaks."""
        sources: set[str] = set()
        for leak in leaks:
            self._require(leak)
            sources |= self._proximal(self.label_bearing(leak))
        return frozenset(sources)

    def closure(self, leaks: Iterable[str]) -> frozenset[str]:
        """C(L): every feature reaching the label through the same route as a leak."""
        leaks = list(leaks)
        if not leaks:
            return frozenset()
        sources = self.leak_sources(leaks)
        out = {leak for leak in leaks if leak in self.features()}
        for f in self.features():
            if (self.ancestors(f) | {f}) & sources:
                out.add(f)
        return frozenset(out)

    # -- reporting --------------------------------------------------------

    def to_dot(self) -> str:
        """Graphviz source, for Figure 1 and for the audit report."""
        shapes = {
            NodeKind.SOURCE: "box",
            NodeKind.DERIVED: "ellipse",
            NodeKind.FEATURE: "note",
            NodeKind.LABEL: "doubleoctagon",
        }
        lines = ["digraph provenance {", "  rankdir=TB;", '  node [fontsize=10];']
        for name in sorted(self._nodes):
            node = self._nodes[name]
            label = name if not node.note else f"{name}\\n{node.note}"
            lines.append(f'  "{name}" [shape={shapes[node.kind]}, label="{label}"];')
        for parent in sorted(self._children):
            for child in sorted(self._children[parent]):
                lines.append(f'  "{parent}" -> "{child}";')
        lines.append("}")
        return "\n".join(lines)
