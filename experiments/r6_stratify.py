#!/usr/bin/env python3
"""R6: performance against the attributes the basins were selected on.

The selection rule stratifies on climate, dominant flood mechanism, and
continent, and until now those columns were used to choose the sample and never
to read the results. This asks the question they were collected for: does
anything about a basin predict how badly a model transfers away from it, or how
much shortcut its provenance closure carries?

Post-hoc over the tables R2 and R3 already wrote. No model is fitted here and no
random operation is performed, so there is no seed: the same inputs give the
same table.

TWELVE BASINS. Every stratum holds between one and seven of them, which is too
few for a test of difference between strata and is reported as such. The
correlations are Spearman on twelve points, quoted with the caveat attached in
the manuscript rather than left for a reader to supply. What this table can
support is a statement about whether the failures were foreseeable, which is a
question about rank order rather than about the size of a group difference.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from _runner import Table

REPO_ROOT = Path(__file__).resolve().parent.parent
TABLES = REPO_ROOT / "outputs" / "tables"


def load(name: str) -> list[dict]:
    with open(TABLES / name, encoding="utf-8") as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


def num(value, default=float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation without a scipy dependency in this script."""
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom else float("nan")


def main() -> int:
    r2 = load("r2_transfer.csv")
    r3 = {r["hybas_id"]: r for r in load("r3_ablation.csv")
          if r.get("is_primary_block") in ("True", "true", "1")}
    if not r2 or not r3:
        sys.exit("r6: R2 and R3 must have run first")

    merged = []
    for row in r2:
        anc = r3.get(row["hybas_id"], {})
        merged.append(dict(
            hybas_id=row["hybas_id"], continent=row["continent"],
            koppen_group=row["koppen_group"], flood_mechanism=row["flood_mechanism"],
            area_km2=num(row["area_km2"]), within=num(row["within_auc"]),
            transfer=num(row["transfer_auc"]), drop=num(row["drop"]),
            delta_closure=num(anc.get("delta_closure")),
        ))

    table = Table("r6_stratification.csv",
                  "R6. Post-hoc stratification of R2 and R3 by the attributes the "
                  "selection rule used. Twelve basins, so every stratum is small; "
                  "these are descriptive medians and rank correlations, not tests "
                  "of difference between strata.")

    for field in ("koppen_group", "flood_mechanism", "continent"):
        for level in sorted({m[field] for m in merged}):
            group = [m for m in merged if m[field] == level]
            table.add(stratum=field, level=level, n_basins=len(group),
                      within_median=round(float(np.median([g["within"] for g in group])), 6),
                      transfer_median=round(float(np.median([g["transfer"] for g in group])), 6),
                      drop_median=round(float(np.median([g["drop"] for g in group])), 6),
                      drop_max=round(float(max(g["drop"] for g in group)), 6),
                      delta_closure_median=round(
                          float(np.median([g["delta_closure"] for g in group])), 6))

    # The question the paper actually asks of this table: was the failure
    # foreseeable from anything recorded before the transfer was measured?
    drop = np.array([m["drop"] for m in merged])
    transfer = np.array([m["transfer"] for m in merged])
    within = np.array([m["within"] for m in merged])
    for name, series in (("within_auc", within),
                         ("area_km2", np.array([m["area_km2"] for m in merged])),
                         ("delta_closure", np.array([m["delta_closure"] for m in merged]))):
        table.add(stratum="spearman_vs_drop", level=name, n_basins=len(merged),
                  within_median="", transfer_median="", drop_median="", drop_max="",
                  delta_closure_median="", rho=round(spearman(series, drop), 4))

    # Against the transfer score itself, not the penalty. The penalty is
    # within minus transfer, so correlating it with within puts the same
    # quantity on both sides and part of the association is mechanical. This
    # row is the one the manuscript quotes.
    table.add(stratum="spearman_vs_transfer", level="within_auc", n_basins=len(merged),
              within_median="", transfer_median="", drop_median="", drop_max="",
              delta_closure_median="", rho=round(spearman(within, transfer), 4))
    table.add(stratum="range", level="drop", n_basins=len(merged),
              within_median="", transfer_median="",
              drop_median=round(float(np.median(drop)), 6),
              drop_max=round(float(drop.max()), 6),
              delta_closure_median="", rho="", drop_min=round(float(drop.min()), 6))

    path = table.write()
    worst = sorted(merged, key=lambda m: -m["drop"])[:2]
    print(f"r6: wrote {path} ({len(table.rows)} rows)")
    print(f"  worst transfer: " + ", ".join(
        f"{w['hybas_id']} ({w['koppen_group']}/{w['flood_mechanism']}, drop {w['drop']:.4f})"
        for w in worst))
    print(f"  Spearman(within_auc, drop) = {spearman(np.array([m['within'] for m in merged]), drop):+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
