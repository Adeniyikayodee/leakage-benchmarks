"""Reusable split assertions.

PLAN.md prime directive 5: this paper argues that audits miss leakage, so it
cannot itself contain leakage. Every experiment's splits are run through these
assertions before its result is considered complete.

Kept in tests/ rather than in provclose/ on purpose. These are assertions about
this repository's own experiments, not a feature of the shipped package, and
mixing the two would let a package user think the package checks their splits.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "LeakageDetected",
    "assert_index_disjoint",
    "assert_groups_disjoint",
    "assert_no_spatial_adjacency",
    "assert_features_exclude",
]


class LeakageDetected(AssertionError):
    """Raised when a split lets information cross from training to evaluation."""


def assert_index_disjoint(train_idx, test_idx) -> None:
    """No row appears on both sides of the split."""
    train = np.asarray(train_idx).ravel()
    test = np.asarray(test_idx).ravel()
    shared = np.intersect1d(train, test)
    if shared.size:
        raise LeakageDetected(
            f"{shared.size} row(s) appear in both train and test, "
            f"first few: {shared[:5].tolist()}"
        )


def assert_groups_disjoint(groups, train_idx, test_idx) -> None:
    """No spatial block straddles the split.

    This is what GroupKFold is supposed to guarantee. Asserting it rather than
    assuming it costs nothing and catches the case where the group vector was
    built from the wrong array.
    """
    g = np.asarray(groups)
    shared = np.intersect1d(g[np.asarray(train_idx)], g[np.asarray(test_idx)])
    if shared.size:
        raise LeakageDetected(
            f"{shared.size} group(s) appear on both sides of the split, "
            f"first few: {shared[:5].tolist()}"
        )


def assert_no_spatial_adjacency(coords, train_idx, test_idx, min_distance: float) -> None:
    """Every evaluation cell sits at least ``min_distance`` from every training cell.

    Blocked cross-validation still puts training cells immediately across a
    block boundary from evaluation cells. Where a buffer is declared, this
    checks the buffer was actually applied.
    """
    xy = np.asarray(coords, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"coords must be (n, 2), got {xy.shape}")
    train = xy[np.asarray(train_idx)]
    test = xy[np.asarray(test_idx)]
    if train.size == 0 or test.size == 0:
        return
    # Chunked so a large split does not build an n by m distance matrix.
    worst = np.inf
    for start in range(0, len(test), 2048):
        chunk = test[start:start + 2048]
        d = np.sqrt(((chunk[:, None, :] - train[None, :, :]) ** 2).sum(axis=2))
        worst = min(worst, float(d.min()))
        if worst < min_distance:
            break
    if worst < min_distance:
        raise LeakageDetected(
            f"closest train-test pair is {worst:.1f} apart, "
            f"declared buffer is {min_distance:.1f}"
        )


def assert_features_exclude(feature_names, excluded) -> None:
    """The design matrix does not contain a column that was meant to be removed."""
    present = sorted(set(feature_names) & set(excluded))
    if present:
        raise LeakageDetected(
            f"features that should have been removed are still in the design "
            f"matrix: {present}"
        )
