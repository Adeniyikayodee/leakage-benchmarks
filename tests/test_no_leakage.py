"""The split assertions, and proof that they fire.

PLAN.md prime directive 5. At Phase 1 there are no experiments to check, so
what is tested here is the checker: each assertion is shown to pass on a clean
split and to raise on a leaking one. An assertion that has never been seen to
fail is not evidence of anything.

From Phase 3 onward every experiment's splits are passed through these before
its result is written to outputs/tables/.
"""

from __future__ import annotations

import numpy as np
import pytest

from leakcheck import (
    LeakageDetected,
    assert_features_exclude,
    assert_groups_disjoint,
    assert_index_disjoint,
    assert_no_spatial_adjacency,
)


def test_index_disjoint_passes_on_a_clean_split():
    assert_index_disjoint(np.arange(0, 60), np.arange(60, 100))


def test_index_disjoint_raises_on_an_overlapping_split():
    with pytest.raises(LeakageDetected, match="both train and test"):
        assert_index_disjoint(np.arange(0, 70), np.arange(60, 100))


def test_groups_disjoint_passes_when_no_block_straddles():
    groups = np.repeat(np.arange(10), 10)
    train = np.flatnonzero(groups < 7)
    test = np.flatnonzero(groups >= 7)
    assert_groups_disjoint(groups, train, test)


def test_groups_disjoint_raises_when_a_block_straddles():
    groups = np.repeat(np.arange(10), 10)
    train = np.arange(0, 75)  # cuts through block 7
    test = np.arange(70, 100)
    with pytest.raises(LeakageDetected, match="both sides"):
        assert_groups_disjoint(groups, train, test)


def test_spatial_buffer_passes_when_the_gap_is_respected():
    coords = np.column_stack([np.arange(100, dtype=float), np.zeros(100)])
    train = np.arange(0, 40)
    test = np.arange(60, 100)
    assert_no_spatial_adjacency(coords, train, test, min_distance=15.0)


def test_spatial_buffer_raises_when_train_sits_across_the_boundary():
    coords = np.column_stack([np.arange(100, dtype=float), np.zeros(100)])
    train = np.arange(0, 60)
    test = np.arange(60, 100)
    with pytest.raises(LeakageDetected, match="declared buffer"):
        assert_no_spatial_adjacency(coords, train, test, min_distance=15.0)


def test_features_exclude_passes_when_the_removal_happened():
    assert_features_exclude(["hand", "slope", "twi"], excluded=["lc_80", "lc_90"])


def test_features_exclude_raises_when_a_leaking_column_survived():
    with pytest.raises(LeakageDetected, match="lc_80"):
        assert_features_exclude(["hand", "lc_80"], excluded=["lc_80", "lc_90"])
