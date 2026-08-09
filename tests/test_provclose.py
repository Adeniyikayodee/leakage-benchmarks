"""The package surface, and the one rule that is already load-bearing.

Most of provclose is a Phase 2 skeleton. What is real in Phase 1 is the scope
condition from DECISIONS.md C4: R is defined for feature-side interventions
only, and asking for it across a label-side change raises rather than
returning a number. That rule is tested here from the first commit, because it
is the thing the paper's second contribution rests on.
"""

from __future__ import annotations

import math

import pytest

import provclose
from provclose import (
    InterventionSide,
    LabelSideIntervention,
    RedundancyResult,
    redundancy_ratio,
    seed_sd,
)


# -- package surface ------------------------------------------------------

def test_public_names_are_importable():
    for name in provclose.__all__:
        assert hasattr(provclose, name), f"{name} is in __all__ but not importable"


def test_nothing_on_the_public_surface_is_still_a_stub():
    """Phase 2 filled these in. The test changes with them rather than lingering.

    make_figures and build_arxiv are still stubs, but they are scripts rather
    than package surface and they announce it themselves when run.
    """
    import inspect

    for name in provclose.__all__:
        obj = getattr(provclose, name)
        if not callable(obj) or inspect.isclass(obj) or name == "determinism":
            continue
        source = inspect.getsource(obj)
        assert "NotImplementedError" not in source, f"{name} is still a stub"


# -- the C4 scope condition -----------------------------------------------

def test_feature_side_intervention_returns_a_ratio():
    r = redundancy_ratio(0.001, 0.20, side=InterventionSide.FEATURE)
    assert math.isclose(r, 0.995)


def test_label_side_intervention_raises_instead_of_returning_a_number():
    """A metric before and after a label-side repair describes two tasks.

    Returning a number here would make the category error invisible, which is
    the failure mode this paper is about.
    """
    with pytest.raises(LabelSideIntervention, match="feature-side"):
        redundancy_ratio(0.001, 0.20, side=InterventionSide.LABEL)


def test_label_side_is_recognised_from_its_string_form():
    with pytest.raises(LabelSideIntervention):
        redundancy_ratio(0.001, 0.20, side="label")


def test_ratio_is_undefined_at_or_below_the_floor():
    assert redundancy_ratio(0.001, 0.05) is None
    assert redundancy_ratio(0.001, 0.04) is None
    assert redundancy_ratio(0.001, 0.051) is not None


def test_ratio_is_one_when_single_leak_removal_recovers_nothing():
    assert redundancy_ratio(0.0, 0.30) == 1.0


def test_ratio_is_zero_when_single_leak_removal_recovers_everything():
    assert redundancy_ratio(0.30, 0.30) == 0.0


def test_nan_raises_rather_than_propagating():
    with pytest.raises(ValueError, match="NaN"):
        redundancy_ratio(float("nan"), 0.20)


# -- the noise floor ------------------------------------------------------

def test_seed_sd_needs_more_than_one_value():
    with pytest.raises(ValueError, match="at least 2"):
        seed_sd([0.998])


def test_seed_sd_is_the_population_standard_deviation():
    assert math.isclose(seed_sd([1.0, 3.0]), 1.0)


def test_below_noise_floor_uses_the_test_the_paper_prints():
    """The claim is delta_1 < 0.5 * sd_seed, so the object carries that test."""
    tight = RedundancyResult(delta_one=0.001, delta_closure=0.20, ratio=0.995,
                             sd_seed=0.010, n_seeds=20)
    loose = RedundancyResult(delta_one=0.009, delta_closure=0.20, ratio=0.955,
                             sd_seed=0.010, n_seeds=20)
    assert tight.below_noise_floor
    assert not loose.below_noise_floor


def test_result_reports_whether_the_ratio_is_defined():
    undefined = RedundancyResult(delta_one=0.0, delta_closure=0.01, ratio=None,
                                 sd_seed=0.01, n_seeds=20,
                                 reason="delta_C at or below the floor")
    assert not undefined.defined
    assert undefined.reason
