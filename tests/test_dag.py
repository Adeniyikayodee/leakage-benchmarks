"""The closure operator, which is where the paper's estimator actually lives.

The tests that matter are the two ways the closure can be wrong: too wide, so
that every terrain descriptor is condemned along with the leak, and too narrow,
so that a redundant pathway is missed and the audit reports an all-clear.
"""

from __future__ import annotations

import pytest

from provclose import NodeKind, ProvenanceDAG
from provclose.dag import CyclicProvenance, NoLabelDeclared, UndeclaredNode


def toy() -> ProvenanceDAG:
    """The generator's shape in miniature: two latent factors, three features."""
    dag = ProvenanceDAG()
    dag.add_node("z", NodeKind.SOURCE)
    dag.add_node("hand", NodeKind.DERIVED)
    dag.add_node("u0", NodeKind.DERIVED)
    dag.add_node("u1", NodeKind.DERIVED)
    dag.add_node("y", NodeKind.LABEL)
    dag.add_node("slope", NodeKind.DERIVED)
    dag.add_node("phys", NodeKind.FEATURE)
    dag.add_node("leakA", NodeKind.FEATURE)
    dag.add_node("leakB", NodeKind.FEATURE)
    dag.add_node("elevation", NodeKind.FEATURE)
    for parent, child in [("z", "hand"), ("hand", "u0"), ("hand", "u1"),
                          ("u0", "y"), ("u1", "y"), ("z", "slope"),
                          ("slope", "phys"), ("u0", "leakA"), ("u1", "leakB"),
                          ("z", "elevation")]:
        dag.add_edge(parent, child)
    dag.validate()
    return dag


def test_the_closure_does_not_condemn_the_whole_design_matrix():
    """Everything descends from the terrain. That must not put it all in C(L).

    This is the failure the proximal rule exists to prevent, and it is the
    obvious definition's failure, so it is tested first.
    """
    closure = toy().closure(["leakA"])
    assert "phys" not in closure
    assert "elevation" not in closure


def test_a_leak_on_a_separate_factor_stays_out_of_the_closure():
    """leakA and leakB watch different latent factors, so repairing one is
    informative about the other and R should come out at zero."""
    assert toy().closure(["leakA"]) == frozenset({"leakA"})


def test_a_leak_sharing_a_factor_falls_inside_the_closure():
    dag = toy()
    dag.add_node("leakC", NodeKind.FEATURE)
    dag.add_edge("u0", "leakC")
    assert dag.closure(["leakA"]) == frozenset({"leakA", "leakC"})


def test_identifying_both_leaks_closes_over_both_pathways():
    assert toy().closure(["leakA", "leakB"]) == frozenset({"leakA", "leakB"})


def test_a_feature_computed_straight_from_the_label_is_in_its_own_closure():
    dag = toy()
    dag.add_node("leakD", NodeKind.FEATURE)
    dag.add_edge("y", "leakD")
    assert "leakD" in dag.closure(["leakD"])


def test_leak_sources_are_the_factors_not_the_terrain():
    assert toy().leak_sources(["leakA"]) == frozenset({"u0"})


def test_an_empty_identification_closes_over_nothing():
    assert toy().closure([]) == frozenset()


# -- graph hygiene --------------------------------------------------------

def test_a_cycle_is_refused():
    dag = ProvenanceDAG()
    dag.add_node("a", NodeKind.SOURCE).add_node("b", NodeKind.DERIVED)
    dag.add_edge("a", "b").add_edge("b", "a")
    with pytest.raises(CyclicProvenance):
        dag.validate()


def test_an_edge_to_an_undeclared_node_is_refused():
    dag = ProvenanceDAG().add_node("a", NodeKind.SOURCE)
    with pytest.raises(UndeclaredNode):
        dag.add_edge("a", "ghost")


def test_declaring_a_node_twice_is_refused():
    dag = ProvenanceDAG().add_node("a", NodeKind.SOURCE)
    with pytest.raises(ValueError):
        dag.add_node("a", NodeKind.DERIVED)


def test_a_closure_without_a_label_raises():
    dag = ProvenanceDAG().add_node("a", NodeKind.FEATURE)
    with pytest.raises(NoLabelDeclared):
        dag.closure(["a"])


def test_two_labels_raise():
    dag = ProvenanceDAG().add_node("y1", NodeKind.LABEL).add_node("y2", NodeKind.LABEL)
    with pytest.raises(NoLabelDeclared, match="more than one"):
        dag.label()


def test_round_trip_through_yaml(tmp_path):
    path = tmp_path / "dag.yaml"
    path.write_text(
        "nodes:\n"
        "  - {name: z, kind: source}\n"
        "  - {name: u0, kind: derived}\n"
        "  - {name: y, kind: label}\n"
        "  - {name: leakA, kind: feature}\n"
        "edges:\n"
        "  - [z, u0]\n  - [u0, y]\n  - [u0, leakA]\n", encoding="utf-8")
    dag = ProvenanceDAG.from_yaml(path)
    assert dag.closure(["leakA"]) == frozenset({"leakA"})


def test_dot_output_names_every_node_and_edge():
    dot = toy().to_dot()
    assert dot.startswith("digraph")
    assert '"u0" -> "leakA";' in dot
    assert dot.count("->") == 10
