"""The evaluation protocol, and the redundancy assessment that runs on top of it.

PLAN.md section 1.4 is a list of five things the repaired model gets. Each one
is checked here, because a negative claim rests on the competitor being at full
strength and "we implemented best practice" is not a testable sentence.
"""

from __future__ import annotations

import numpy as np
import pytest

import provclose as pc
from provclose import Protocol, evaluate, spatial_blocks
from provclose.redundancy import LabelSideIntervention

from leakcheck import assert_groups_disjoint


def toy_problem(n=600, seed=0):
    """A grid of cells with one honest feature and two identical shortcuts."""
    rng = np.random.default_rng(seed)
    side = int(np.sqrt(n))
    rows, cols = np.indices((side, side))
    coords = np.column_stack([cols.ravel() * 100.0, rows.ravel() * 100.0])
    n = coords.shape[0]
    latent = rng.normal(size=n)
    y = (latent > 0.4).astype(int)
    honest = 0.4 * latent + 0.9 * rng.normal(size=n)
    shortcut_a = latent + 0.05 * rng.normal(size=n)
    shortcut_b = latent + 0.05 * rng.normal(size=n)
    X = np.column_stack([honest, shortcut_a, shortcut_b])
    return X, y, coords


def toy_dag():
    dag = pc.ProvenanceDAG()
    dag.add_node("latent", pc.NodeKind.DERIVED)
    dag.add_node("y", pc.NodeKind.LABEL)
    dag.add_node("noise", pc.NodeKind.SOURCE)
    dag.add_node("honest", pc.NodeKind.FEATURE)
    dag.add_node("leakA", pc.NodeKind.FEATURE)
    dag.add_node("leakB", pc.NodeKind.FEATURE)
    dag.add_edge("latent", "y")
    dag.add_edge("noise", "honest")
    dag.add_edge("latent", "leakA")
    dag.add_edge("latent", "leakB")
    dag.validate()
    return dag


# -- blocking -------------------------------------------------------------

def test_blocks_are_square_and_shift_with_the_origin():
    coords = np.column_stack([np.arange(20) * 100.0, np.zeros(20)])
    a = spatial_blocks(coords, 500.0, (0.0, 0.0))
    b = spatial_blocks(coords, 500.0, (250.0, 0.0))
    assert len(np.unique(a)) == 4
    assert not np.array_equal(a, b), "the block origin sweep must actually move the grid"


def test_a_zero_block_size_raises():
    with pytest.raises(ValueError):
        spatial_blocks(np.zeros((3, 2)), 0.0)


def test_blocked_folds_never_split_a_block():
    from sklearn.model_selection import GroupKFold

    X, y, coords = toy_problem()
    groups = spatial_blocks(coords, 300.0)
    for train, test in GroupKFold(n_splits=5).split(X, y, groups):
        assert_groups_disjoint(groups, train, test)


# -- the protocol ---------------------------------------------------------

def test_evaluation_reports_more_than_an_auc():
    X, y, coords = toy_problem()
    score = evaluate(X, y, coords, protocol=Protocol(nested=False, n_estimators=50), seed=0)
    assert 0.5 < score.roc_auc <= 1.0
    assert 0.0 < score.pr_auc <= 1.0
    assert 0.0 <= score.brier <= 1.0
    assert 0.0 < score.prevalence < 1.0
    assert score.n_blocks > 1


def test_the_buffer_removes_training_cells_near_the_evaluation_fold():
    X, y, coords = toy_problem()
    unbuffered = evaluate(X, y, coords, seed=0,
                          protocol=Protocol(nested=False, n_estimators=50, buffer_m=0.0))
    buffered = evaluate(X, y, coords, seed=0,
                        protocol=Protocol(nested=False, n_estimators=50, buffer_m=300.0))
    assert buffered.buffer_m == 300.0
    assert buffered.roc_auc <= unbuffered.roc_auc + 0.05


def test_nested_selection_changes_nothing_about_reproducibility():
    X, y, coords = toy_problem()
    p = Protocol(nested=True, n_estimators=30, n_inner=2)
    assert evaluate(X, y, coords, protocol=p, seed=0).roc_auc == \
           evaluate(X, y, coords, protocol=p, seed=0).roc_auc


def test_the_parameter_grid_is_empty_when_nesting_is_off():
    assert Protocol(nested=False).parameter_grid() == [{}]
    assert len(Protocol(nested=True, estimator="random_forest").parameter_grid()) == 3


def test_every_estimator_is_seeded():
    for name in ("random_forest", "logistic_regression", "mlp"):
        a = pc.make_estimator(name, 7)
        b = pc.make_estimator(name, 7)
        assert type(a) is type(b)
    with pytest.raises(ValueError):
        pc.make_estimator("nonesuch", 7)


def test_a_single_class_target_is_refused():
    X, _, coords = toy_problem()
    with pytest.raises(ValueError, match="both classes"):
        evaluate(X, np.zeros(len(X), dtype=int), coords, protocol=Protocol(), seed=0)


# -- redundancy on top of it ---------------------------------------------

def test_two_identical_shortcuts_give_a_redundancy_ratio_near_one():
    """The whole claim, on nine lines of toy data.

    leakA and leakB are the same latent variable observed twice. Removing one
    recovers nothing; removing both recovers a great deal.
    """
    X, y, coords = toy_problem()
    names = ("honest", "leakA", "leakB")
    protocol = Protocol(nested=False, n_estimators=60)

    def score(subset, seed_index):
        idx = [names.index(n) for n in subset]
        return evaluate(X[:, idx], y, coords, protocol=protocol, seed=int(seed_index)).roc_auc

    result = pc.assess(score, names, toy_dag(), ["leakA"], seed_indices=(0, 1, 2))
    assert set(result.closure) == {"leakA", "leakB"}
    assert result.delta_closure > 0.05
    assert abs(result.delta_one) < result.delta_closure / 4
    assert result.ratio is not None and result.ratio > 0.7


def test_assess_refuses_a_label_side_intervention():
    X, y, coords = toy_problem()
    names = ("honest", "leakA", "leakB")
    with pytest.raises(LabelSideIntervention):
        pc.assess(lambda s, i: 0.9, names, toy_dag(), ["leakA"],
                  seed_indices=(0,), side="label")


def test_the_audit_report_says_what_it_found():
    X, y, coords = toy_problem()
    report = pc.audit(X, y, feature_names=("honest", "leakA", "leakB"),
                      dag=toy_dag(), leaks=["leakA"], coords=coords,
                      protocol=Protocol(nested=False, n_estimators=60),
                      seed_indices=(0, 1, 2))
    text = report.to_markdown()
    assert "Ablation ladder" in text
    assert "delta_1" in text
    assert len(report.ladder) == 3
    assert report.to_dict()["n_closure"] == 2
    assert any("recovers almost none" in w for w in report.warnings)


def test_a_buffer_without_blocking_is_refused():
    """Found by S3. Under a random split the test cells are scattered, so the
    buffer removes very nearly the whole training set and the run dies several
    folds later with a confusing message. The naive arm has no buffer."""
    X, y, coords = toy_problem()
    with pytest.raises(ValueError, match="only meaningful with spatial blocking"):
        evaluate(X, y, coords, seed=0,
                 protocol=Protocol(blocking=False, buffer_m=300.0, nested=False))


def test_the_unblocked_arm_runs_when_the_buffer_is_dropped():
    X, y, coords = toy_problem()
    score = evaluate(X, y, coords, seed=0,
                     protocol=Protocol(blocking=False, buffer_m=0.0,
                                       nested=False, n_estimators=40))
    assert not score.blocking and score.buffer_m == 0.0
