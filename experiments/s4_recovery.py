#!/usr/bin/env python3
"""S4: recover the redundancy count from the removal ladder. PLAN.md Phase 3.

R itself cannot recover k, and saying so is more useful than pretending it can.
R is the one-removal case, and with k interchangeable copies the metric does not
move until the last copy goes, so R sits at 1 for every k above one. The
quantity that does carry k is the ladder R is the first rung of:

    delta_j = M(S) - M(S minus j of the leak features)

delta_j stays inside the seed noise while copies remain and lifts clear of it
only when the last one is removed. So the estimator is

    k_hat = min{ j : delta_j > 0.5 * sd_seed }

which is the same threshold the paper's central claim is stated against, used
here as a detector rather than as a warning. S4 asks whether k_hat recovers the
k the generator was given.

This is the constructive half of the argument. The paper's recommendation is to
report the ladder rather than a scalar, and this is what the ladder buys.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from _runner import (Table, load_experiments, progress, protocol_from_config,
                     verify_splits)

import provclose as pc
from provclose.synth import SynthSpec, generate


def main(quick: bool = False) -> int:
    spec = SynthSpec.load()
    cfg = load_experiments()
    protocol = protocol_from_config(cfg)
    n_cells = int(cfg["protocol"]["n_cells"])

    ks = [2, 3, 4, 6, 8] if not quick else [2]
    phis = [1.0, 0.85] if not quick else [1.0]
    n_seeds = 5 if not quick else 2

    table = Table(
        "s4_recovery.csv",
        "S4. The removal ladder delta_j against j, and k_hat = min{j : delta_j "
        "> 0.5 sd_seed}. R alone cannot recover k; the ladder can.")

    jobs = [(k, phi) for phi in phis for k in ks]
    started = time.time()
    for n, (k, phi) in enumerate(jobs, start=1):
        gen = dict(k=k, sigma=0.10, phi=phi, n_cells=n_cells)
        reference = generate(spec, seed_index=0, **gen)
        names = tuple(f for f in reference.feature_names if f != "elevation")
        checks = verify_splits(reference, protocol)

        def score(subset, seed_index):
            d = generate(spec, seed_index=int(seed_index), **gen)
            return pc.evaluate(d.subset(subset), d.y, d.coords,
                               protocol=protocol, seed=int(seed_index)).roc_auc

        full = [score(names, s) for s in range(n_seeds)]
        sd = pc.seed_sd(full)
        threshold = 0.5 * sd

        deltas = {}
        for j in range(1, k + 1):
            removed = {f"leak{i}" for i in range(j)}
            kept = tuple(f for f in names if f not in removed)
            if not kept:
                kept = tuple(f for f in names if f.startswith("phys"))
            reduced = [score(kept, s) for s in range(n_seeds)]
            deltas[j] = float(np.mean(full) - np.mean(reduced))

        cleared = [j for j in sorted(deltas) if deltas[j] > threshold]
        k_hat = cleared[0] if cleared else None

        table.add(
            k=k, phi=phi, sigma=0.10, k_hat="NA" if k_hat is None else k_hat,
            recovered=bool(k_hat == k), sd_seed=round(sd, 6),
            noise_threshold=round(threshold, 6),
            auc_mean=round(float(np.mean(full)), 6), n_seeds=n_seeds,
            ladder=" ".join(f"{j}:{deltas[j]:+.5f}" for j in sorted(deltas)),
            realised_overlap=round(reference.realised_overlap, 4),
            n_cells=n_cells, n_blocks=checks["n_blocks"],
            block_size_km=protocol.block_size_km, buffer_m=protocol.buffer_m,
            prevalence=round(reference.prevalence, 4), estimator=protocol.estimator)

        progress(n, len(jobs), started, f"k={k} phi={phi} k_hat={k_hat}")

    path = table.write()
    print(f"s4: wrote {path} ({len(table.rows)} rows) in {(time.time()-started)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
