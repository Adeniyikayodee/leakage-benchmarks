#!/usr/bin/env python3
"""R3: the ablation ladder per basin, with the block-size sweep and the AOA.

Where the redundancy claim lives or dies on real data. R0 returned delta_C
below the floor at both its windows, so this is the only real-data evidence
left for the paper's headline mechanism, and the run is written to report that
outcome as readily as the other one.

Per basin: the full ladder at the primary block size, the three redundancy
rungs across every declared block size, and the area of applicability of a
model trained on the other eleven basins.

Nothing here averages over basins. The unit of analysis is the basin.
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
sys.path.insert(0, str(REPO_ROOT / "tests"))

from leakcheck import assert_features_exclude  # noqa: E402
from pipeline.basin import load_basin  # noqa: E402
from pipeline.hydrology import route  # noqa: E402

CACHE = REPO_ROOT / "data" / "interim" / "r3_basins"


def build_dag(terrain, lc_codes, leaking) -> ProvenanceDAG:
    dag = ProvenanceDAG()
    dag.add_node("gsw_observation", NodeKind.SOURCE)
    dag.add_node("dem", NodeKind.SOURCE)
    dag.add_node("worldcover", NodeKind.SOURCE)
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


def basin_sample(geom, hybas_id, *, terrain, resolution_m, target_density,
                 labels_cfg, n_cells, rng):
    from scipy import ndimage

    bw = load_basin(geom, hybas_id, buffer_km=6.0, resolution_m=resolution_m)
    routed = route(bw.dem, cell_size_m=resolution_m, target_density=target_density,
                   basin_mask=bw.basin_mask)
    occ = bw.occurrence
    lo, hi = labels_cfg["positive_occurrence"]
    finite = (np.isfinite(occ) & np.isfinite(bw.dem) & routed.valid
              & bw.basin_mask & np.isfinite(bw.landcover))
    positive = (finite & (occ >= lo) & (occ < hi)).ravel()
    negative = (finite & (occ < labels_cfg["negative_occurrence_below"])).ravel()
    pos, neg = np.flatnonzero(positive), np.flatnonzero(negative)
    half = min(n_cells // 2, pos.size, neg.size)
    if half < 100:
        return None
    picked = np.concatenate([rng.choice(pos, half, replace=False),
                             rng.choice(neg, half, replace=False)])
    picked.sort()

    cell = resolution_m
    dy, dx = np.gradient(routed.z_filled, cell)
    slope = np.hypot(dx, dy)
    del dy, dx
    cols = {"elevation": bw.dem.ravel()[picked], "slope": slope.ravel()[picked],
            "hand": routed.hand.ravel()[picked]}
    with np.errstate(divide="ignore", invalid="ignore"):
        cols["logacc"] = np.log10(routed.flowacc).ravel()[picked]
        cols["twi"] = np.log(routed.flowacc * cell / np.maximum(slope, 1e-4)).ravel()[picked]
    del slope
    cols["dist_channel"] = (ndimage.distance_transform_edt(~routed.drainage) * cell).ravel()[picked]
    cols["curvature"] = (ndimage.laplace(routed.z_filled) / cell ** 2).ravel()[picked]

    lc = bw.landcover.ravel()[picked]
    codes = sorted(int(c) for c in np.unique(lc) if 10 <= c <= 100)
    for c in codes:
        cols[f"lc_{c}"] = (lc == c).astype(float)

    n_cols = bw.dem.shape[1]
    minx, _, _, maxy = bw.spec.bounds_utm
    xy = np.column_stack([minx + (picked % n_cols) * cell,
                          maxy - (picked // n_cols) * cell])
    names = tuple(terrain) + tuple(f"lc_{c}" for c in codes)
    return {"X": np.column_stack([cols[n] for n in names]), "names": names,
            "y": positive[picked].astype(int), "xy": xy, "lc_codes": codes,
            "hybas_id": int(hybas_id),
            "natural_prevalence": float(pos.size / max(pos.size + neg.size, 1))}


def area_of_applicability(train_X, test_X, importances) -> float:
    """Fraction of test cells inside the area of applicability. Meyer, Pebesma.

    Features are scaled, weighted by importance, and each test cell is measured
    against its nearest training cell. The threshold is the outlier rule applied
    to the training set's own nearest-neighbour dissimilarities, so it is set by
    the training data rather than chosen.
    """
    from scipy.spatial import cKDTree

    sd = train_X.std(axis=0)
    sd[sd == 0] = 1.0
    w = np.asarray(importances, dtype=float)
    w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
    tr = (train_X / sd) * w
    te = (test_X / sd) * w

    tree = cKDTree(tr)
    within, _ = tree.query(tr, k=2)
    di_train = within[:, 1] / max(float(np.mean(within[:, 1])), 1e-12)
    q1, q3 = np.percentile(di_train, [25, 75])
    threshold = q3 + 1.5 * (q3 - q1)

    d_test, _ = tree.query(te, k=1)
    di_test = d_test / max(float(np.mean(within[:, 1])), 1e-12)
    return float(np.mean(di_test <= threshold))


def main(quick: bool = False) -> int:
    import geopandas as gpd, pandas as pd, glob

    cfg_all = load_experiments()
    cfg = cfg_all["r3"]
    seeds = pc.seeds.load()
    terrain = list(cfg["terrain"])
    leaking = list(cfg["leaking_landcover_classes"])
    identified = cfg["identified_leak"]
    n_cells = int(cfg["cells_per_basin"])
    n_seeds = 2 if quick else int(cfg["n_seeds"])
    primary = float(cfg["primary_block_size_km"])
    sizes = [primary] if quick else [float(b) for b in cfg["block_size_sweep_km"]]
    sweep_rungs = set(cfg["sweep_rungs"])
    labels_cfg = cfg_all["r0"]["labels"]
    density = float(cfg_all["protocol"]["reference_drainage_density_km_per_km2"])
    floor = float(yaml.safe_load((REPO_ROOT / "config" / "synth.yaml").read_text())
                  ["redundancy"]["delta_c_floor"])

    resolved = yaml.safe_load((REPO_ROOT / "config" / "basins.yaml").read_text())["resolved"]
    meta = {b["hybas_id"]: b for b in resolved["basins"]}
    wanted = list(meta)[:3] if quick else list(meta)

    frames = [gpd.read_file(p) for p in
              sorted(glob.glob(str(REPO_ROOT / "data/raw/hybas_*_lev06_v1c.zip")))]
    units = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)

    CACHE.mkdir(parents=True, exist_ok=True)
    samples, started = [], time.time()
    for i, hid in enumerate(wanted, start=1):
        path = CACHE / f"{hid}_{n_cells}.pkl"
        if path.is_file():
            samples.append(pickle.loads(path.read_bytes()))
        else:
            row = units[units["HYBAS_ID"] == hid].iloc[0]
            got = basin_sample(row.geometry, hid, terrain=terrain, resolution_m=30.0,
                               target_density=density, labels_cfg=labels_cfg,
                               n_cells=n_cells, rng=seeds.rng("sample.label_pool", i))
            if got is None:
                print(f"  {hid}: too few labelled cells, dropped", flush=True)
                continue
            path.write_bytes(pickle.dumps(got)); samples.append(got)
        progress(i, len(wanted), started, f"routed {hid}")

    print(f"{len(samples)} basins usable of {len(wanted)}", flush=True)
    table = Table("r3_ablation.csv",
                  "R3. Ablation ladder per basin, block-size sweep on the three "
                  "redundancy rungs, and area of applicability against the other "
                  "eleven basins. Never averaged over basins.")

    t0 = time.time()
    for n, s in enumerate(samples, start=1):
        names = list(s["names"])
        dag = build_dag(terrain, s["lc_codes"], leaking)
        closure = tuple(sorted(dag.closure([identified]))) if identified in names else ()
        rungs = {
            "all": tuple(names),
            "minus_identified_leak": tuple(f for f in names if f != identified),
            "minus_closure": tuple(f for f in names if f not in closure),
            "minus_all_landcover": tuple(f for f in names if not f.startswith("lc_")),
            "terrain_form_only": tuple(f for f in names
                                       if not f.startswith("lc_") and f != "elevation"),
            "hand_alone": ("hand",),
        }
        assert_features_exclude(rungs["minus_closure"], closure)

        # AOA against the other eleven, at the primary configuration.
        others = [o for o in samples if o["hybas_id"] != s["hybas_id"]]
        aoa = float("nan")
        if others:
            shared = [f for f in terrain]
            tr = np.vstack([o["X"][:, [list(o["names"]).index(f) for f in shared]]
                            for o in others])
            te = s["X"][:, [names.index(f) for f in shared]]
            keep_tr = np.isfinite(tr).all(axis=1); keep_te = np.isfinite(te).all(axis=1)
            model = pc.make_estimator("random_forest",
                                      seeds.derive("model.random_forest", 0), 200)
            y_tr = np.concatenate([o["y"] for o in others])[keep_tr]
            model.fit(tr[keep_tr], y_tr)
            aoa = area_of_applicability(tr[keep_tr], te[keep_te],
                                        model.feature_importances_)

        for block in sizes:
            protocol = protocol_from_config(cfg_all, block_size_km=block)
            scores: dict[str, list[float]] = {}
            for rung, subset in rungs.items():
                if block != primary and rung not in sweep_rungs:
                    continue
                vals = []
                for seed_i in range(n_seeds):
                    idx = [names.index(f) for f in subset]
                    X = s["X"][:, idx]
                    keep = np.isfinite(X).all(axis=1)
                    origin = tuple(seeds.rng("split.block_origin", seed_i)
                                   .uniform(0, block * 1000.0, size=2))
                    vals.append(pc.evaluate(X[keep], s["y"][keep], s["xy"][keep],
                                            protocol=protocol, seed=seed_i,
                                            block_origin=origin).roc_auc)
                scores[rung] = vals

            m_all = float(np.mean(scores["all"]))
            d1 = m_all - float(np.mean(scores["minus_identified_leak"]))
            dc = m_all - float(np.mean(scores["minus_closure"]))
            sd = seed_sd(scores["all"]) if len(scores["all"]) > 1 else 0.0
            ratio = redundancy_ratio(d1, dc, side="feature", floor=floor)
            b = meta[s["hybas_id"]]
            row = dict(hybas_id=s["hybas_id"], continent=b["continent"],
                       area_km2=b["area_km2"], koppen_group=b["koppen_group"],
                       flood_mechanism=b["flood_mechanism"], block_size_km=block,
                       is_primary_block=(block == primary),
                       auc_all=round(m_all, 6), auc_sd=round(sd, 6),
                       delta_one=round(d1, 6), delta_closure=round(dc, 6),
                       R="NA" if ratio is None else round(ratio, 6),
                       below_noise_floor=bool(abs(d1) < 0.5 * sd),
                       half_seed_sd=round(0.5 * sd, 6), delta_c_floor=floor,
                       closure=" ".join(closure), n_landcover=len(s["lc_codes"]),
                       aoa_fraction=round(aoa, 6) if np.isfinite(aoa) else "",
                       natural_prevalence=round(s["natural_prevalence"], 6),
                       n_cells=int(len(s["y"])), n_seeds=n_seeds)
            for rung in rungs:
                row[f"auc_{rung}"] = (round(float(np.mean(scores[rung])), 6)
                                      if rung in scores else "")
            table.add(**row)
        progress(n, len(samples), t0,
                 f"{s['hybas_id']} AUC={m_all:.4f} d1={d1:+.5f} dC={dc:+.5f} R={row['R']}")

    path = table.write()
    prim = [r for r in table.rows if r["is_primary_block"]]
    dc = np.array([r["delta_closure"] for r in prim])
    print(f"\nbasins with delta_C above the {floor} floor: {int((dc > floor).sum())} of {len(dc)}")
    print(f"delta_C median {np.median(dc):.5f}  max {dc.max():.5f}")
    defined = [r for r in prim if r["R"] != "NA"]
    print(f"R defined in {len(defined)} of {len(prim)} basins"
          + (f"; median R {np.median([r['R'] for r in defined]):.4f}" if defined else ""))
    print(f"r3: wrote {path} ({len(table.rows)} rows) in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
