#!/usr/bin/env python3
"""Build every figure. PLAN.md Phase 7.

Nothing under paper/figures/ is ever hand-edited. If a figure needs changing,
this script changes.

Constraints that apply to all five figures:

    vector PDF, colour-blind safe, greyscale safe, legible at 50 percent zoom,
    caption self-contained: what is shown, then what it means.

Figure 1 is the conceptual provenance DAG and redundancy schematic. It is not
a study-area map. A context map in the first position tells a reviewer the
paper is a case study, and it does so in the first thirty seconds.

Determinism: provclose.determinism.apply() sets the matplotlib state that
affects output bytes, and savefig_kwargs() suppresses the PDF creation
timestamp. Two clean-clone rebuilds must produce byte-identical PDFs.

Phase 1 is the skeleton.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGURE_DIR = REPO_ROOT / "paper" / "figures"

FIGURES = {
    1: "conceptual provenance DAG and redundancy schematic",
    2: "S1 redundancy sweep: delta_1, delta_C and R against k, with the seed-noise band",
    3: "R1 extent curve with the L1 literature scatter overlaid",
    4: "ablation ladder, within-basin against leave-one-basin-out, per-basin distribution",
    5: "reporting decision tree",
}


def build(number: int) -> Path:
    raise NotImplementedError("Phase 7")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the paper figures.")
    ap.add_argument("figures", nargs="*", type=int, choices=sorted(FIGURES), default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list or not args.figures:
        for n, what in FIGURES.items():
            print(f"  Figure {n}: {what}")
        if args.list:
            return 0
        print("\nmake_figures: nothing built. Phase 7 has not started.", file=sys.stderr)
        return 0

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for n in args.figures:
        build(n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
