#!/usr/bin/env python3
"""R5: the same measurement across model classes, on identical splits.

Alternative A2 says the result is a property of random forests. The way to
answer that is not to argue about it but to run the same three rungs under four
estimators on exactly the same cells, folds and seeds, and print what happens.

Reuses R3's per-basin cache, so the data are not merely comparable but
identical.
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from _runner import Table, load_experiments, progress, protocol_from_config

import provclose as pc
from provclose.dag import NodeKind, ProvenanceDAG
from provclose.redundancy import redundancy_ratio, seed_sd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CACHE = REPO_ROOT / "data" / "interim" / "r3_basins"


def build_dag(terrain, lc_codes, leaking) -> ProvenanceDAG:
    dag = ProvenanceDAG()
    for n in ("gsw_observation", "dem", "worldcover"):
        dag.add_node(n, NodeKind.SOURCE)
    dag.add_node("y", NodeKind.LABEL)
    dag.add_edge("gsw_observation", "y")
    for f in terrain:
        dag.add_node(f, NodeKind.FEATURE); dag.add_edge("dem", f)
    for c in lc_codes:
        dag.add_node(f"lc_{c}", NodeKind.FEATURE)
        dag.add_edge("worldcover", f"lc_{c}")
        if c in leaking:
            dag.add_edge("gsw_observation", f"lc_{c}")
    dag.validate()
    return dag


def main(quick: bool = False) -> int:
    cfg_all = load_experiments()
    cfg = cfg_all["r5"]
    r3 = cfg_all["r3"]
    seeds = pc.seeds.load()
    terrain = list(r3["terrain"])
    leaking = list(r3["leaking_landcover_classes"])
    identified = r3["identified_leak"]
    n_seeds = 2 if quick else int(cfg["n_seeds"])
    estimators = list(cfg["estimators"])[:2] if quick else list(cfg["estimators"])
    floor = float(yaml.safe_load((REPO_ROOT / "config" / "synth.yaml").read_text())
                  ["redundancy"]["delta_c_floor"])

    resolved = yaml.safe_load((REPO_ROOT / "config" / "basins.yaml").read_text())["resolved"]
    meta = {b["hybas_id"]: b for b in resolved["basins"]}

    files = sorted(CACHE.glob("*.pkl"))
    if not files:
        sys.exit("r5: R3's cache is empty; run experiments/r3_ablation.py first")
    samples = [pickle.loads(f.read_bytes()) for f in files]
    if quick:
        samples = samples[:2]
    print(f"{len(samples)} basins from the R3 cache, {len(estimators)} estimators", flush=True)

    table = Table("r5_model_class.csv",
                  "R5. The three redundancy rungs under four model classes on "
                  "identical cells, folds and seeds. Reuses R3's cache, so the "
                  "data are identical and not merely comparable.")

    jobs = [(s, e) for s in samples for e in estimators]
    started = time.time()
    for n, (s, estimator) in enumerate(jobs, start=1):
        names = list(s["names"])
        dag = build_dag(terrain, s["lc_codes"], leaking)
        closure = tuple(sorted(dag.closure([identified]))) if identified in names else ()
        rungs = {"all": tuple(names),
                 "minus_identified_leak": tuple(f for f in names if f != identified),
                 "minus_closure": tuple(f for f in names if f not in closure)}
        protocol = protocol_from_config(cfg_all, estimator=estimator,
                                        block_size_km=float(cfg["block_size_km"]))
        scores = {}
        failed = ""
        try:
            for rung, subset in rungs.items():
                vals = []
                for seed_i in range(n_seeds):
                    idx = [names.index(f) for f in subset]
                    X = s["X"][:, idx]
                    keep = np.isfinite(X).all(axis=1)
                    origin = tuple(seeds.rng("split.block_origin", seed_i)
                                   .uniform(0, float(cfg["block_size_km"]) * 1000.0, size=2))
                    vals.append(pc.evaluate(X[keep], s["y"][keep], s["xy"][keep],
                                            protocol=protocol, seed=seed_i,
                                            block_origin=origin).roc_auc)
                scores[rung] = vals
        except Exception as exc:
            failed = f"{type(exc).__name__}: {exc}"[:150]

        b = meta[s["hybas_id"]]
        if failed:
            table.add(hybas_id=s["hybas_id"], continent=b["continent"],
                      estimator=estimator, error=failed)
        else:
            m_all = float(np.mean(scores["all"]))
            d1 = m_all - float(np.mean(scores["minus_identified_leak"]))
            dc = m_all - float(np.mean(scores["minus_closure"]))
            sd = seed_sd(scores["all"]) if len(scores["all"]) > 1 else 0.0
            ratio = redundancy_ratio(d1, dc, side="feature", floor=floor)
            table.add(hybas_id=s["hybas_id"], continent=b["continent"],
                      koppen_group=b["koppen_group"], estimator=estimator,
                      auc_all=round(m_all, 6),
                      auc_minus_identified=round(float(np.mean(scores["minus_identified_leak"])), 6),
                      auc_minus_closure=round(float(np.mean(scores["minus_closure"])), 6),
                      auc_sd=round(sd, 6), delta_one=round(d1, 6),
                      delta_closure=round(dc, 6),
                      R="NA" if ratio is None else round(ratio, 6),
                      below_noise_floor=bool(abs(d1) < 0.5 * sd),
                      half_seed_sd=round(0.5 * sd, 6), delta_c_floor=floor,
                      n_cells=int(len(s["y"])), n_seeds=n_seeds, error="")
        progress(n, len(jobs), started,
                 f"{s['hybas_id']} {estimator} "
                 + (failed or f"AUC={table.rows[-1].get('auc_all', 0):.4f}"))

    path = table.write()
    ok = [r for r in table.rows if not r.get("error")]
    print()
    for e in estimators:
        rows = [r for r in ok if r["estimator"] == e]
        if rows:
            print(f"  {e:<20} AUC median {np.median([r['auc_all'] for r in rows]):.4f}  "
                  f"delta_C median {np.median([r['delta_closure'] for r in rows]):.5f}  "
                  f"R defined in {sum(1 for r in rows if r['R'] != 'NA')} of {len(rows)}")
    print(f"r5: wrote {path} ({len(table.rows)} rows) in {(time.time()-started)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
