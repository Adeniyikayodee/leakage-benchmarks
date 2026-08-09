#!/usr/bin/env python3
"""S2: what the evaluation extent does to the metric. PLAN.md Phase 3.

The frozen ladder runs 1.0e2 to 1.0e6 km2 at a fixed thirty-metre cell and a
fixed cell budget, so neither resolution nor sample size can explain a falling
curve. Extent enters as the number of drainage systems in view and the spread
of their base elevations.

Three feature sets per rung, because the point is which channel the extent acts
on:

    elevation only      the support-collapse channel on its own
    physical only       genuine terrain descriptors, no shortcut
    physical+elevation  what a defensible model would actually be given

The leaking group is excluded here. It is S1's subject and it would mask the
effect under test.

Sampling density is recorded at every rung. It has to be: at a fixed cell
budget a wider extent is a sparser sample, and past a point the spatial blocks
hold about one cell each and blocking stops meaning anything. That is a real
property of the design rather than something to hide, so cells_per_block is a
column.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from _runner import (Table, load_experiments, progress, protocol_from_config,
                     verify_splits)

import provclose as pc
from provclose.synth import SynthSpec, generate

FEATURE_SETS = {
    "elevation_only": lambda names: ("elevation",),
    "physical_only": lambda names: tuple(n for n in names if n.startswith("phys")),
    "physical_and_elevation": lambda names: tuple(
        n for n in names if n.startswith("phys") or n == "elevation"),
}


def main(quick: bool = False) -> int:
    spec = SynthSpec.load()
    cfg = load_experiments()
    protocol = protocol_from_config(cfg)
    n_cells = int(cfg["protocol"]["n_cells"])

    extents = spec.extents_km2 if not quick else spec.extents_km2[:2]
    n_seeds = 5 if not quick else 2

    table = Table(
        "s2_extent.csv",
        "S2 extent sweep at a fixed 30 m cell and a fixed cell budget. The "
        "leaking group is excluded; S1 is its experiment. cells_per_block "
        "records where the sample becomes too sparse for blocking to mean "
        "anything.")

    jobs = [(e, name) for e in extents for name in FEATURE_SETS]
    started = time.time()
    for n, (extent, set_name) in enumerate(jobs, start=1):
        gen = dict(k=1, sigma=0.10, phi=1.0, n_cells=n_cells, extent_km2=extent)
        rows = []
        for seed in range(n_seeds):
            dataset = generate(spec, seed_index=seed, **gen)
            keep = FEATURE_SETS[set_name](dataset.feature_names)
            rows.append(pc.evaluate(dataset.subset(keep), dataset.y, dataset.coords,
                                    protocol=protocol, seed=seed))
            if seed == 0:
                checks = verify_splits(dataset, protocol)
                reference = dataset

        table.add(
            extent_km2=extent, feature_set=set_name, n_features=len(keep),
            roc_auc_mean=round(float(np.mean([r.roc_auc for r in rows])), 6),
            roc_auc_sd=round(float(np.std([r.roc_auc for r in rows])), 6),
            pr_auc_mean=round(float(np.mean([r.pr_auc for r in rows])), 6),
            brier_mean=round(float(np.mean([r.brier for r in rows])), 6),
            n_seeds=n_seeds, prevalence=round(reference.prevalence, 4),
            n_cells=n_cells, cell_size_m=reference.cell_size_m,
            n_windows=reference.n_windows,
            elevation_sd=round(float(reference.column("elevation").std()), 3),
            n_blocks=checks["n_blocks"],
            cells_per_block=round(n_cells / max(checks["n_blocks"], 1), 3),
            block_size_km=protocol.block_size_km, buffer_m=protocol.buffer_m,
            estimator=protocol.estimator, folds_checked=checks["folds_checked"])

        progress(n, len(jobs), started,
                 f"extent={extent:.0e} {set_name} AUC={table.rows[-1]['roc_auc_mean']:.4f}")

    path = table.write()
    print(f"s2: wrote {path} ({len(table.rows)} rows) in {(time.time()-started)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
