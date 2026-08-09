"""Determinism controls. PLAN.md section 7 and DECISIONS.md C9.

Two clean-clone rebuilds have to produce byte-identical CSVs and figures. Three
things break that by default and all three are pinned in Phase 1: the hash
seed, the source date, and matplotlib's PDF timestamp and SVG id salt.

The ``seeds`` fixture is a parsed SeedConfig. ``seeds_module`` is the module.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from provclose import determinism
from provclose import _seeds as seeds_module


def test_seed_derivation_is_stable_within_a_process(seeds):
    a = [seeds.derive("synth.terrain", i) for i in range(8)]
    b = [seeds.derive("synth.terrain", i) for i in range(8)]
    assert a == b


def test_seed_derivation_is_stable_across_processes(repo_root):
    """The real test. A seed that changes between runs is not a seed.

    Two subprocesses run with different PYTHONHASHSEED values, which is
    exactly the condition under which a derivation built on the built-in hash
    would drift without anyone noticing.
    """
    code = (
        "import sys; sys.path.insert(0, '.');"
        "from provclose import _seeds;"
        "c = _seeds.load();"
        "print([c.derive('split.fold_assign', i) for i in range(6)])"
    )
    outputs = []
    for hashseed in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hashseed)
        r = subprocess.run([sys.executable, "-c", code], cwd=repo_root, env=env,
                           capture_output=True, text=True, check=True)
        outputs.append(r.stdout.strip())
    assert outputs[0] == outputs[1], "seed derivation depends on PYTHONHASHSEED"


def test_distinct_namespaces_and_indices_give_distinct_streams(seeds):
    a = seeds.derive("model.random_forest", 0)
    b = seeds.derive("model.xgboost", 0)
    c = seeds.derive("model.random_forest", 1)
    assert len({a, b, c}) == 3


def test_unknown_namespace_raises_rather_than_minting_a_stream(seeds):
    with pytest.raises(seeds_module.UnknownNamespace, match="randon_forest"):
        seeds.derive("model.randon_forest")  # deliberate typo


def test_negative_index_raises(seeds):
    with pytest.raises(ValueError):
        seeds.derive("synth.noise", -1)


def test_rng_is_reproducible(seeds):
    a = seeds.rng("sample.extent", 3).normal(size=5).tolist()
    b = seeds.rng("sample.extent", 3).normal(size=5).tolist()
    assert a == b


def test_sweep_sizes_match_the_declared_protocol(seeds):
    assert seeds.n_seeds == 20
    assert seeds.n_block_seeds == 4
    assert len(list(seeds.sweep("model.random_forest"))) == 20


def test_environment_check_reports_a_wrong_hashseed(monkeypatch, seeds):
    monkeypatch.setenv("PYTHONHASHSEED", "999")
    monkeypatch.setenv("SOURCE_DATE_EPOCH", str(seeds.source_date_epoch))
    with pytest.raises(determinism.EnvironmentNotDeterministic, match="PYTHONHASHSEED"):
        determinism.check_environment(seeds)


def test_environment_check_reports_a_missing_source_date(monkeypatch, seeds):
    monkeypatch.setenv("PYTHONHASHSEED", str(seeds.pythonhashseed))
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    with pytest.raises(determinism.EnvironmentNotDeterministic, match="SOURCE_DATE_EPOCH"):
        determinism.check_environment(seeds)


def test_environment_check_passes_when_both_are_set(monkeypatch, seeds):
    monkeypatch.setenv("PYTHONHASHSEED", str(seeds.pythonhashseed))
    monkeypatch.setenv("SOURCE_DATE_EPOCH", str(seeds.source_date_epoch))
    determinism.check_environment(seeds)


def test_matplotlib_state_is_pinned(seeds):
    matplotlib = pytest.importorskip("matplotlib")
    determinism.apply(seeds)
    assert matplotlib.rcParams["pdf.fonttype"] == seeds.pdf_fonttype
    assert matplotlib.rcParams["svg.hashsalt"] == seeds.svg_hashsalt


def test_savefig_kwargs_suppress_the_pdf_timestamp():
    assert determinism.savefig_kwargs()["metadata"]["CreationDate"] is None
