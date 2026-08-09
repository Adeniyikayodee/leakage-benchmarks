"""The configuration files are part of the argument, so they are tested.

config/synth.yaml was committed alone as the repository's root commit and is
the paper's answer to "you tuned the generator". These checks do not change it.
They assert that what it declares is internally consistent and agrees with
config/seeds.yaml, so that a typo in the frozen file is found now rather than
after Phase 3 has run.
"""

from __future__ import annotations

import yaml

import provclose
from provclose.synth import as_float_list


def _load(repo_root, name):
    return yaml.safe_load((repo_root / "config" / name).read_text(encoding="utf-8"))


# -- the frozen generator specification ----------------------------------

def test_synth_is_marked_frozen(repo_root):
    synth = _load(repo_root, "synth.yaml")
    assert synth["frozen"] is True
    assert synth["schema_version"] == 1


def test_synth_sweep_sizes_agree_with_the_seed_tree(repo_root, seeds):
    synth = _load(repo_root, "synth.yaml")
    assert synth["evaluation"]["n_seeds"] == seeds.n_seeds
    assert synth["evaluation"]["n_block_seeds"] == seeds.n_block_seeds


def test_synth_and_seeds_agree_on_the_source_date(repo_root, seeds):
    synth = _load(repo_root, "synth.yaml")
    assert synth["determinism"]["source_date_epoch"] == seeds.source_date_epoch
    assert synth["determinism"]["pythonhashseed"] == seeds.pythonhashseed


def test_redundancy_is_scoped_to_feature_side_interventions(repo_root):
    """DECISIONS.md C4, in the frozen file rather than only in the prose."""
    synth = _load(repo_root, "synth.yaml")
    assert synth["redundancy"]["intervention_side"] == "feature"


def test_declared_floor_matches_the_package_default(repo_root):
    synth = _load(repo_root, "synth.yaml")
    assert synth["redundancy"]["delta_c_floor"] == provclose.DEFAULT_DELTA_C_FLOOR


def test_phi_sweep_spans_both_endpoints(repo_root):
    """phi is what keeps S1 from being a tautology, so both ends must be run.

    At phi = 0 each leak feature carries information the others do not and
    single-leak removal is informative. At phi = 1 it is not. A sweep that
    omitted either end would not identify the regime.
    """
    leaking = _load(repo_root, "synth.yaml")["features"]["leaking"]
    assert min(leaking["phi"]) == 0.0
    assert max(leaking["phi"]) == 1.0
    assert len(leaking["phi"]) >= 4


def test_leak_subsets_fit_inside_the_latent_factor_set(repo_root):
    synth = _load(repo_root, "synth.yaml")
    assert synth["features"]["leaking"]["subset_size"] <= synth["label"]["n_latent_factors"]


def test_gate_1_is_evaluated_at_a_point_the_sweep_actually_visits(repo_root):
    synth = _load(repo_root, "synth.yaml")
    gate, leaking = synth["gate_1"], synth["features"]["leaking"]
    assert gate["at"]["k"] in leaking["k"]
    assert gate["at"]["phi_min"] in leaking["phi"]
    assert gate["must_hold_across_sigma"] <= len(leaking["sigma"])


def test_gate_1_carries_all_three_clauses(repo_root):
    """Clause two is the sentence the paper prints. DECISIONS.md C5."""
    require = " ".join(_load(repo_root, "synth.yaml")["gate_1"]["require"])
    assert "R >= 0.80" in require
    assert "delta_1 < 0.5 * sd_seed" in require
    assert "delta_C > 0.05" in require


def test_block_size_sweep_matches_the_best_practice_protocol(repo_root):
    """PLAN.md section 1.4. A narrower sweep would weaken the competitor."""
    blocking = _load(repo_root, "synth.yaml")["evaluation"]["spatial_blocking"]
    assert blocking["block_size_km"] == [0.9, 1.8, 3.6, 7.2]
    assert set(blocking["enabled"]) == {True, False}


def test_all_four_model_classes_are_declared(repo_root):
    """Alternative A2 is killed by running across model classes, not one."""
    estimators = _load(repo_root, "synth.yaml")["evaluation"]["estimators"]
    assert set(estimators) == {"random_forest", "xgboost", "logistic_regression", "mlp"}


def test_extent_sweep_spans_four_orders_of_magnitude(repo_root):
    """Read through as_float_list: PyYAML leaves `1.0e6` as a string.

    Found at Phase 1 by this test. The frozen file is not amended for it; see
    provclose.synth.as_float_list for why, and RESULTS.md for the record.
    """
    collapse = _load(repo_root, "synth.yaml")["features"]["support_collapse"]
    extents = as_float_list(
        collapse["extent_km2"], where="features.support_collapse.extent_km2")
    assert extents == [1e2, 1e3, 1e4, 1e5, 1e6]
    assert max(extents) / min(extents) >= 1e4
    assert collapse["cells_per_extent"] == 200_000


def test_unsigned_exponents_in_the_frozen_file_are_absorbed_not_rewritten(repo_root):
    """The quirk is real, so the guard against it is tested rather than assumed."""
    raw = (repo_root / "config" / "synth.yaml").read_text(encoding="utf-8")
    assert "1.0e2" in raw, "the frozen file was rewritten; that is not the fix"
    assert as_float_list(["1.0e2", 1.0e3, 4], where="t") == [100.0, 1000.0, 4.0]


def test_as_float_list_raises_on_anything_that_is_not_a_number():
    import pytest

    for bad in (["not a number"], [None], [True]):
        with pytest.raises(TypeError):
            as_float_list(bad, where="t")


def test_metrics_include_what_roc_auc_hides(repo_root):
    """PLAN.md section 3: PR-AUC and calibration are reported, not optional."""
    metrics = _load(repo_root, "synth.yaml")["evaluation"]["metrics"]
    assert {"roc_auc", "pr_auc", "brier"} <= set(metrics)


# -- the experiment registry ---------------------------------------------

def test_every_alternative_explanation_has_an_experiment_against_it(repo_root):
    """PLAN.md section 1.3, A1 to A7. An alternative with no experiment is an
    alternative that survives to review."""
    registry = _load(repo_root, "experiments.yaml")
    covered = {a for e in registry["experiments"] for a in (e.get("kills") or [])}
    assert {"A1", "A2", "A3", "A4", "A5", "A6", "A7"} <= covered


def test_experiment_ids_and_outputs_are_unique(repo_root):
    experiments = _load(repo_root, "experiments.yaml")["experiments"]
    ids = [e["id"] for e in experiments]
    outputs = [e["output"] for e in experiments]
    assert len(set(ids)) == len(ids)
    assert len(set(outputs)) == len(outputs)


def test_r0_exists_and_is_the_experiment_that_kills_a7(repo_root):
    """DECISIONS.md C3. The opening numbers are re-derived, never quoted."""
    experiments = _load(repo_root, "experiments.yaml")["experiments"]
    r0 = next(e for e in experiments if e["id"] == "r0")
    assert "A7" in r0["kills"]
    assert r0["output"] == "outputs/tables/r0_baseline.csv"


# -- the numbers manifest -------------------------------------------------

def test_numbers_manifest_parses_and_declares_its_schema(repo_root):
    manifest = _load(repo_root, "numbers_manifest.yaml")
    assert manifest["schema_version"] == 1
    assert isinstance(manifest["macros"], list)


def test_every_seed_namespace_is_unique(repo_root):
    namespaces = _load(repo_root, "seeds.yaml")["namespaces"]
    assert len(set(namespaces)) == len(namespaces)
