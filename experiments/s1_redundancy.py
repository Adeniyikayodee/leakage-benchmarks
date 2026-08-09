#!/usr/bin/env python3
"""S1: the redundancy sweep. PLAN.md Phase 3, and the input to GATE 1.

Sweeps k, sigma and phi across the frozen grid and reports delta_1, delta_C, R
and the seed standard deviation at every point.

Two design decisions, both recorded here and in config/experiments.yaml before
the run, neither of them chosen by looking at a value of R.

THE SUPPORT-COLLAPSE CHANNEL IS EXCLUDED. S1 measures redundancy among the
leaking features. Absolute elevation is a different shortcut mechanism and it is
S2's subject. Left in, it takes the signal first: at the base extent the leak
group's delta_C falls to 0.029, below the declared floor, so R is undefined for
a reason that has nothing to do with redundancy. Excluding it isolates the
mechanism under test rather than confounding two of them.

TERRAIN IS HELD AT THE PRIMARY HURST AND GRADIENT. The frozen file sweeps both,
but Phase 2 measured the gradient sweep to be very nearly inert: relief exceeds
the longitudinal fall by three orders of magnitude, so running 0.05 against 0.45
changes the median HAND by one metre in twenty-three. The full terrain grid is
run as a separate, smaller arm at the gate configuration only. This is a
coverage decision and it is logged in the CSV rather than left implicit.

SEEDS. Twenty at the gate configurations, which is what the noise-floor clause
needs, and five elsewhere, which is enough for the shape of a curve. Also
logged per row.
"""

from __future__ import annotations

import sys
import time

from _runner import (Table, load_experiments, progress, protocol_from_config,
                     scorer, verify_splits)

import provclose as pc
from provclose.synth import SynthSpec, generate

GATE_K = 4
GATE_PHI_MIN = 0.7
SEEDS_GATE = 20
SEEDS_SWEEP = 5


def main(quick: bool = False) -> int:
    spec = SynthSpec.load()
    cfg = load_experiments()
    protocol = protocol_from_config(cfg)
    n_cells = int(cfg["protocol"]["n_cells"])
    floor = float(spec.raw["redundancy"]["delta_c_floor"])

    leaking = spec.raw["features"]["leaking"]
    ks = leaking["k"] if not quick else [4]
    sigmas = leaking["sigma"] if not quick else [0.10]
    phis = leaking["phi"] if not quick else [0.0, 1.0]

    primary_hurst = float(spec.raw["terrain"]["hurst"][1])
    primary_gradient = float(spec.raw["terrain"]["channel"]["gradient_m_per_km"][1])

    table = Table(
        "s1_redundancy.csv",
        "S1 redundancy sweep. Support-collapse channel excluded; terrain held at "
        "the primary hurst and gradient except in the terrain_arm rows. "
        "n_seeds is 20 at gate configurations and 5 elsewhere. R is NA when "
        "delta_C is at or below the floor.")

    jobs = [(k, s, p, False) for k in ks for s in sigmas for p in phis]
    if not quick:
        jobs += [(GATE_K, 0.10, 1.0, (h, g))
                 for h in spec.raw["terrain"]["hurst"]
                 for g in spec.raw["terrain"]["channel"]["gradient_m_per_km"]]

    started = time.time()
    for n, (k, sigma, phi, terrain_arm) in enumerate(jobs, start=1):
        hurst = float(terrain_arm[0]) if terrain_arm else primary_hurst
        gradient = float(terrain_arm[1]) if terrain_arm else primary_gradient
        is_gate = (k == GATE_K and phi >= GATE_PHI_MIN and not terrain_arm)
        n_seeds = SEEDS_GATE if (is_gate and not quick) else (2 if quick else SEEDS_SWEEP)

        gen = dict(k=k, sigma=sigma, phi=phi, n_cells=n_cells,
                   hurst=hurst, gradient_m_per_km=gradient)
        reference = generate(spec, seed_index=0, **gen)
        names = tuple(f for f in reference.feature_names if f != "elevation")
        checks = verify_splits(reference, protocol)

        score = scorer(spec, protocol, drop=("elevation",), **gen)
        result = pc.assess(score, names, reference.dag, ["leak0"],
                           seed_indices=range(n_seeds), floor=floor)

        row = result.as_row()
        row.update(
            k=k, sigma=sigma, phi=phi,
            realised_overlap=round(reference.realised_overlap, 4),
            hurst=hurst, gradient_m_per_km=gradient,
            terrain_arm=bool(terrain_arm), gate_configuration=is_gate,
            auc_mean=round(float(sum(result.per_seed) / len(result.per_seed)), 6),
            prevalence=round(reference.prevalence, 4),
            n_cells=n_cells, extent_km2=round(reference.extent_km2, 1),
            block_size_km=protocol.block_size_km, buffer_m=protocol.buffer_m,
            nested_cv=protocol.nested, estimator=protocol.estimator,
            **checks)
        table.add(**row)

        progress(n, len(jobs), started,
                 f"k={k} sig={sigma} phi={phi} R={row['R']} d1={row['delta_one']:+.4f}")

    path = table.write()
    print(f"s1: wrote {path} ({len(table.rows)} rows) in "
          f"{(time.time()-started)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
