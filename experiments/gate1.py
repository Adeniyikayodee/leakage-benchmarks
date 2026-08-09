#!/usr/bin/env python3
"""GATE 1. Reads outputs/tables/s1_redundancy.csv and rules on it.

The condition is the `gate_1` block of the frozen config/synth.yaml, evaluated
at k = 4 and phi >= phi_min. All three clauses required:

    R >= 0.80
    delta_1 < 0.5 * sd_seed
    delta_C > 0.05

holding across at least two of the three sigma values. Clause two is the
sentence the paper prints, which is why the gate tests it directly.

The frozen file says `at: {k: 4, phi_min: 0.7}` without saying whether the
clauses must hold at every phi above the minimum or at some configuration above
it. Both readings are evaluated and both are printed. The strict reading is the
one reported as the gate result, because a gate that passes on its most
favourable point is not a gate.

Exit code 0 if the gate passes, 1 if it does not. A failure is not an error to
be worked around: it means the paper's central claim is false as stated, and
PLAN.md says to halt and report.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TABLE = REPO_ROOT / "outputs" / "tables" / "s1_redundancy.csv"


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def clauses(row: dict) -> dict[str, bool]:
    ratio = None if row["R"] == "NA" else float(row["R"])
    delta_one = float(row["delta_one"])
    delta_closure = float(row["delta_closure"])
    sd = float(row["sd_seed"])
    return {
        "R >= 0.80": ratio is not None and ratio >= 0.80,
        "delta_1 < 0.5 * sd_seed": abs(delta_one) < 0.5 * sd,
        "delta_C > 0.05": delta_closure > 0.05,
    }


def main() -> int:
    spec = yaml.safe_load((REPO_ROOT / "config" / "synth.yaml").read_text())
    gate = spec["gate_1"]
    k_at = int(gate["at"]["k"])
    phi_min = float(gate["at"]["phi_min"])
    need_sigmas = int(gate["must_hold_across_sigma"])

    if not TABLE.is_file():
        print(f"GATE 1: {TABLE} does not exist. Run experiments/s1_redundancy.py.",
              file=sys.stderr)
        return 1

    rows = [r for r in load_rows(TABLE)
            if int(r["k"]) == k_at and float(r["phi"]) >= phi_min
            and r["terrain_arm"] == "False"]
    if not rows:
        print(f"GATE 1: no rows at k = {k_at}, phi >= {phi_min}", file=sys.stderr)
        return 1

    print(f"GATE 1, evaluated at k = {k_at}, phi >= {phi_min}")
    print(f"Condition: all of {gate['require']}, across at least "
          f"{need_sigmas} of the sigma values.\n")
    header = (f"{'sigma':>6} {'phi':>5} {'R':>8} {'delta_1':>9} {'0.5*sd':>9} "
              f"{'delta_C':>9} {'seeds':>6}  clauses")
    print(header)
    print("-" * len(header))

    by_sigma: dict[float, list[bool]] = {}
    for row in sorted(rows, key=lambda r: (float(r["sigma"]), float(r["phi"]))):
        verdict = clauses(row)
        ok = all(verdict.values())
        sigma = float(row["sigma"])
        by_sigma.setdefault(sigma, []).append(ok)
        marks = "".join("Y" if v else "n" for v in verdict.values())
        print(f"{sigma:6.2f} {float(row['phi']):5.2f} {row['R']:>8} "
              f"{float(row['delta_one']):+9.5f} {0.5*float(row['sd_seed']):9.5f} "
              f"{float(row['delta_closure']):+9.5f} {row['n_seeds']:>6}  "
              f"{marks} {'PASS' if ok else 'fail'}")

    strict = [s for s, oks in by_sigma.items() if all(oks)]
    lenient = [s for s, oks in by_sigma.items() if any(oks)]

    print(f"\nsigma values passing at EVERY phi >= {phi_min}: "
          f"{sorted(strict)} ({len(strict)} of {len(by_sigma)}, need {need_sigmas})")
    print(f"sigma values passing at SOME phi >= {phi_min}: "
          f"{sorted(lenient)} ({len(lenient)} of {len(by_sigma)}, need {need_sigmas})")

    passed = len(strict) >= need_sigmas
    print(f"\nGATE 1: {'PASS' if passed else 'NO-GO'} (strict reading)")
    if not passed:
        print("\nThe central claim is not supported as stated at this "
              "configuration. PLAN.md says to write the observed R surface to "
              "RESULTS.md, not to start Phase 4, and to report to the human.",
              file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
