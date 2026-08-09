#!/usr/bin/env python3
"""S3: does spatial blocking change either result? PLAN.md Phase 3.

Kill shot 5 says spatial cross-validation never claimed to fix leakage, and the
paper must not overstate what blocking does or does not do. So this runs the
redundancy measurement and the extent measurement under every blocking arm the
frozen file declares, including none, and reports the lot.

The claim being tested is narrow and it is stated narrowly: blocking corrects
optimism from spatial autocorrelation, and it is orthogonal to both provenance
redundancy and support collapse. If R moves with block size, that claim is
wrong and the paper has to say so.

Both arms of the frozen `spatial_blocking.enabled` switch are run, and every
block size on the declared sweep.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from _runner import (Table, load_experiments, progress, protocol_from_config,
                     scorer, verify_splits)

import provclose as pc
from provclose.synth import SynthSpec, generate


def main(quick: bool = False) -> int:
    spec = SynthSpec.load()
    cfg = load_experiments()
    n_cells = int(cfg["protocol"]["n_cells"])
    floor = float(spec.raw["redundancy"]["delta_c_floor"])

    blocking_cfg = spec.raw["evaluation"]["spatial_blocking"]
    block_sizes = blocking_cfg["block_size_km"] if not quick else [1.8]
    arms = [(False, block_sizes[0])] + [(True, b) for b in block_sizes]

    phis = [0.0, 0.7, 1.0] if not quick else [1.0]
    n_seeds = 5 if not quick else 2

    table = Table(
        "s3_blocking.csv",
        "S3. The redundancy measurement repeated under every declared blocking "
        "arm, including none. Tests whether blocking moves R at all.")

    jobs = [(phi, on, size) for phi in phis for on, size in arms]
    started = time.time()
    for n, (phi, blocking, size) in enumerate(jobs, start=1):
        # The unblocked arm is the naive design, and it has no buffer.
        protocol = protocol_from_config(cfg, blocking=blocking, block_size_km=size,
                                        buffer_m=None if blocking else 0.0)
        gen = dict(k=4, sigma=0.10, phi=phi, n_cells=n_cells)
        reference = generate(spec, seed_index=0, **gen)
        names = tuple(f for f in reference.feature_names if f != "elevation")
        checks = verify_splits(reference, protocol) if blocking else {
            "folds_checked": 0, "n_blocks": n_cells}

        score = scorer(spec, protocol, drop=("elevation",), **gen)
        result = pc.assess(score, names, reference.dag, ["leak0"],
                           seed_indices=range(n_seeds), floor=floor)

        row = result.as_row()
        row.update(
            phi=phi, k=4, sigma=0.10, blocking=blocking, block_size_km=size,
            buffer_m=protocol.buffer_m,
            auc_mean=round(float(np.mean(result.per_seed)), 6),
            n_blocks=checks["n_blocks"], folds_checked=checks["folds_checked"],
            n_cells=n_cells, cells_per_block=round(n_cells / max(checks["n_blocks"], 1), 3),
            prevalence=round(reference.prevalence, 4), estimator=protocol.estimator)
        table.add(**row)
        progress(n, len(jobs), started,
                 f"phi={phi} blocking={blocking} {size} km R={row['R']}")

    path = table.write()
    print(f"s3: wrote {path} ({len(table.rows)} rows) in {(time.time()-started)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
