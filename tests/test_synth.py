"""The generator: latent factors, the phi mechanism, terrain, and the sampler.

Kept to small grids. The full grid is Phase 3's business; what is checked here
is that each piece does what the frozen specification says it does.
"""

from __future__ import annotations

import numpy as np
import pytest

import provclose as pc
from provclose import _terrain as terrain_mod
from provclose.extent import SampleTooSmall
from provclose.synth import (SynthSpec, build_dag, equal_power_bands, generate,
                             leak_subsets, mean_pairwise_overlap)


@pytest.fixture(scope="module")
def spec():
    return SynthSpec.load()


# -- latent factors -------------------------------------------------------

def test_bands_sum_back_to_the_field_they_came_from():
    """The label is a threshold on the sum, so the sum has to be exact."""
    rng = np.random.default_rng(0)
    field = rng.normal(size=(64, 64))
    bands = equal_power_bands(field, 8, rng)
    assert bands.shape == (8, 64, 64)
    assert np.allclose(bands.sum(axis=0), field, atol=1e-9)


def test_bands_carry_comparable_power():
    """Equal power is the point: otherwise one factor decides everything."""
    rng = np.random.default_rng(0)
    field = rng.normal(size=(64, 64))
    variances = equal_power_bands(field, 8, rng).var(axis=(1, 2))
    assert variances.max() / variances.min() < 4.0


# -- the phi mechanism ----------------------------------------------------

def test_phi_one_makes_every_leak_watch_the_same_factors():
    subsets = leak_subsets(4, 3, 8, 1.0, np.random.default_rng(0))
    assert len(set(subsets)) == 1
    assert mean_pairwise_overlap(subsets) == 1.0


def test_phi_zero_isolates_the_identified_leak():
    """C(leak0) = {leak0} is what makes single-leak removal informative."""
    for k in (2, 4, 8):
        subsets = leak_subsets(k, 3, 8, 0.0, np.random.default_rng(0))
        assert not (subsets[0] & frozenset().union(*subsets[1:]))


def test_the_closure_follows_phi_at_every_k():
    """The mechanism the paper reports, read off the closure rather than assumed."""
    for k in (2, 4, 8):
        wide = build_dag(8, leak_subsets(k, 3, 8, 0.0, np.random.default_rng(1)), 5)
        tight = build_dag(8, leak_subsets(k, 3, 8, 1.0, np.random.default_rng(1)), 5)
        assert len(wide.closure(["leak0"])) == 1
        assert len(tight.closure(["leak0"])) == k


def test_every_leak_watches_exactly_the_declared_number_of_factors():
    for phi in (0.0, 0.3, 0.7, 1.0):
        for subset in leak_subsets(6, 3, 8, phi, np.random.default_rng(2)):
            assert len(subset) == 3


def test_phi_outside_the_unit_interval_raises():
    with pytest.raises(ValueError):
        leak_subsets(2, 3, 8, 1.5, np.random.default_rng(0))


def test_a_subset_larger_than_the_factor_pool_raises():
    with pytest.raises(ValueError):
        leak_subsets(2, 9, 8, 0.5, np.random.default_rng(0))


# -- terrain --------------------------------------------------------------

def test_the_surface_drains():
    """Depression area is the criterion the incision step was added against."""
    t = terrain_mod.build_terrain(
        n_rows=128, n_cols=128, hurst=0.7, gradient_m_per_km=0.15,
        initiation_threshold_cells=200, cell_size_m=30.0, hand_threshold_m=2.0,
        prevalence_target=0.18, rng=np.random.default_rng(3))
    depression_fraction = float((t.z_filled > t.z + 1e-9).mean())
    assert depression_fraction < 0.15


def test_hand_is_never_negative_and_is_zero_on_the_channel():
    t = terrain_mod.build_terrain(
        n_rows=128, n_cols=128, hurst=0.7, gradient_m_per_km=0.15,
        initiation_threshold_cells=200, cell_size_m=30.0, hand_threshold_m=2.0,
        prevalence_target=0.18, rng=np.random.default_rng(3))
    assert t.hand.min() >= 0.0
    assert t.hand[t.drainage].max() < 1e-6


def test_filling_only_ever_raises_the_surface():
    rng = np.random.default_rng(4)
    z = terrain_mod.fractional_brownian_surface(64, 64, 0.6, rng)
    assert (terrain_mod.fill_depressions(z) >= z - 1e-12).all()


def test_flow_accumulation_conserves_cells():
    rng = np.random.default_rng(4)
    z = terrain_mod.fractional_brownian_surface(64, 64, 0.6, rng)
    filled = terrain_mod.fill_depressions(z)
    receivers = terrain_mod.d8_receivers(filled, 30.0)
    acc = terrain_mod.flow_accumulation(receivers, filled)
    outlets = receivers == np.arange(receivers.size)
    assert acc.ravel()[outlets].sum() >= z.size


def test_the_surface_is_reproducible_from_its_seed():
    a = terrain_mod.fractional_brownian_surface(32, 32, 0.7, np.random.default_rng(9))
    b = terrain_mod.fractional_brownian_surface(32, 32, 0.7, np.random.default_rng(9))
    assert np.array_equal(a, b)


# -- constant-N sampling --------------------------------------------------

def test_constant_n_draws_exactly_the_budget_and_holds_prevalence():
    labels = np.zeros(10_000, dtype=int)
    labels[:1_800] = 1
    rng = np.random.default_rng(0)
    picked = pc.subsample_constant_n(labels, 2_000, rng, prevalence=0.18)
    assert picked.size == 2_000
    assert abs(labels[picked].mean() - 0.18) < 1e-9


def test_an_undersupplied_pool_raises_rather_than_shrinking_the_draw():
    """Silently returning fewer cells puts back the confound constant-N removes."""
    labels = np.zeros(500, dtype=int)
    labels[:90] = 1
    with pytest.raises(SampleTooSmall):
        pc.subsample_constant_n(labels, 5_000, np.random.default_rng(0))


def test_nested_extents_come_back_smallest_first_at_one_resolution():
    ladder = pc.nested_extents((0.0, 0.0), [1e4, 1e2, 1e3], 30.0, 200_000)
    assert [s.extent_km2 for s in ladder] == [1e2, 1e3, 1e4]
    assert {s.resolution_m for s in ladder} == {30.0}
    assert {s.cells_drawn for s in ladder} == {200_000}


# -- assembly -------------------------------------------------------------

def test_a_generated_dataset_matches_its_declared_shape(spec):
    ds = generate(spec, k=3, sigma=0.1, phi=1.0, seed_index=0,
                  grid_shape=(128, 128), n_cells=800)
    assert ds.X.shape == (800, 5 + 3 + 1)
    assert ds.feature_names[-1] == "elevation"
    assert ds.leaks() == ("leak0", "leak1", "leak2")
    assert abs(ds.prevalence - 0.18) < 0.02
    assert ds.coords.shape == (800, 2)


def test_the_generator_declares_the_graph_it_actually_built(spec):
    ds = generate(spec, k=3, sigma=0.1, phi=0.0, seed_index=0,
                  grid_shape=(128, 128), n_cells=800)
    assert set(ds.dag.features()) == set(ds.feature_names)
    assert ds.dag.closure(["leak0"]) == frozenset({"leak0"})


def test_generation_is_reproducible_from_the_seed_index(spec):
    a = generate(spec, k=2, sigma=0.1, phi=0.5, seed_index=1,
                 grid_shape=(128, 128), n_cells=400)
    b = generate(spec, k=2, sigma=0.1, phi=0.5, seed_index=1,
                 grid_shape=(128, 128), n_cells=400)
    assert np.array_equal(a.X, b.X)
    assert np.array_equal(a.y, b.y)


def test_widening_the_extent_never_changes_the_cell_size(spec):
    """Extent must not be confounded with resolution. DECISIONS.md C6."""
    narrow = generate(spec, k=2, sigma=0.1, phi=1.0, seed_index=0,
                      grid_shape=(128, 128), n_cells=400, extent_km2=1.0e2)
    wide = generate(spec, k=2, sigma=0.1, phi=1.0, seed_index=0,
                    grid_shape=(128, 128), n_cells=400, extent_km2=1.0e5)
    assert narrow.cell_size_m == wide.cell_size_m == 30.0
    assert wide.n_windows > narrow.n_windows


def test_widening_the_extent_widens_the_elevation_spread(spec):
    """Support collapse: many basins flood at many different altitudes."""
    narrow = generate(spec, k=2, sigma=0.1, phi=1.0, seed_index=0,
                      grid_shape=(128, 128), n_cells=400, extent_km2=1.0e2)
    wide = generate(spec, k=2, sigma=0.1, phi=1.0, seed_index=0,
                    grid_shape=(128, 128), n_cells=400, extent_km2=1.0e5)
    assert wide.column("elevation").std() > 5 * narrow.column("elevation").std()


def test_the_spec_grid_covers_every_declared_sweep_point(spec):
    points = list(spec.configurations())
    assert len(points) == 3 * 3 * 6 * 3 * 6
    assert {p["phi"] for p in points} == {0.0, 0.25, 0.5, 0.7, 0.85, 1.0}
    assert {p["k"] for p in points} == {1, 2, 3, 4, 6, 8}
