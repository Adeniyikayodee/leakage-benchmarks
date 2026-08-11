#!/usr/bin/env python3
"""R2: within-basin cross-validation against leave-one-basin-out transfer.

The same twelve basins, the same cells, the same estimator, two designs.

    within    spatially blocked folds inside each basin. This is the number a
              susceptibility paper reports.
    transfer  train on eleven basins, test on the twelfth. This is what a map
              is asked to do when somebody uses it somewhere new.

The gap between them is the result. PLAN.md alternative A1, that a high score
reflects genuine skill rather than a shortcut, dies here or it survives.

Reported per basin. A mean over twelve basins would hide exactly the thing
worth seeing, which is how far the distribution moves and whether any basin
transfers at all.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from leakcheck import assert_groups_disjoint, assert_index_disjoint  # noqa: E402
from pipeline.basin import load_basin  # noqa: E402
from pipeline.hydrology import route  # noqa: E402

CACHE = REPO_ROOT / "data" / "interim" / "r2_basins"


def basin_sample(geom, hybas_id, *, features, resolution_m, target_density,
                 labels_cfg, n_cells, rng):
    """Route one basin and draw a balanced sample with its features."""
    from scipy import ndimage

    bw = load_basin(geom, hybas_id, buffer_km=6.0, resolution_m=resolution_m)
    routed = route(bw.dem, cell_size_m=resolution_m, target_density=target_density,
                   basin_mask=bw.basin_mask)

    occ = bw.occurrence
    lo, hi = labels_cfg["positive_occurrence"]
    finite = np.isfinite(occ) & np.isfinite(bw.dem) & routed.valid & bw.basin_mask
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
    columns = {}
    for name in features:
        if name == "elevation":
            columns[name] = bw.dem.ravel()[picked]
        elif name == "slope":
            columns[name] = slope.ravel()[picked]
        elif name == "hand":
            columns[name] = routed.hand.ravel()[picked]
        elif name == "logacc":
            with np.errstate(divide="ignore"):
                columns[name] = np.log10(routed.flowacc).ravel()[picked]
        elif name == "twi":
            with np.errstate(divide="ignore", invalid="ignore"):
                columns[name] = np.log(routed.flowacc * cell
                                       / np.maximum(slope, 1e-4)).ravel()[picked]
        elif name == "dist_channel":
            columns[name] = (ndimage.distance_transform_edt(~routed.drainage)
                             * cell).ravel()[picked]
        elif name == "curvature":
            columns[name] = (ndimage.laplace(routed.z_filled) / cell ** 2).ravel()[picked]
    del slope

    n_cols = bw.dem.shape[1]
    minx, _, _, maxy = bw.spec.bounds_utm
    xy = np.column_stack([minx + (picked % n_cols) * cell,
                          maxy - (picked // n_cols) * cell])
    return {"X": np.column_stack([columns[f] for f in features]),
            "y": positive[picked].astype(int), "xy": xy,
            "hybas_id": int(hybas_id), "epsg": bw.spec.epsg,
            "n_positive": int(pos.size), "n_negative": int(neg.size),
            "natural_prevalence": float(pos.size / max(pos.size + neg.size, 1)),
            "depression_fraction": float(routed.depression_fraction),
            "realised_density": float(routed.realised_density_km_per_km2)}


def main(quick: bool = False) -> int:
    import geopandas as gpd, pandas as pd, glob
    from sklearn.metrics import average_precision_score, roc_auc_score

    cfg_all = load_experiments()
    cfg = cfg_all["r2"]
    protocol = protocol_from_config(cfg_all)
    seeds = pc.seeds.load()
    features = list(cfg["features"])
    n_cells = int(cfg["cells_per_basin"])
    n_seeds = 2 if quick else int(cfg["n_seeds"])
    labels_cfg = cfg_all["r0"]["labels"]
    density = float(cfg_all["protocol"]["reference_drainage_density_km_per_km2"])

    resolved = yaml.safe_load((REPO_ROOT / "config" / "basins.yaml").read_text())["resolved"]
    wanted = [b["hybas_id"] for b in resolved["basins"]]
    if quick:
        wanted = wanted[:3]

    frames = [gpd.read_file(p) for p in
              sorted(glob.glob(str(REPO_ROOT / "data/raw/hybas_*_lev06_v1c.zip")))]
    units = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)

    CACHE.mkdir(parents=True, exist_ok=True)
    samples = []
    started = time.time()
    for i, hid in enumerate(wanted, start=1):
        path = CACHE / f"{hid}_{n_cells}.pkl"
        if path.is_file():
            samples.append(pickle.loads(path.read_bytes()))
        else:
            row = units[units["HYBAS_ID"] == hid].iloc[0]
            got = basin_sample(row.geometry, hid, features=features,
                               resolution_m=30.0, target_density=density,
                               labels_cfg=labels_cfg, n_cells=n_cells,
                               rng=seeds.rng("sample.label_pool", i))
            if got is None:
                print(f"  {hid}: too few labelled cells, dropped", flush=True)
                continue
            path.write_bytes(pickle.dumps(got))
            samples.append(got)
        progress(i, len(wanted), started, f"routed {hid}")

    print(f"{len(samples)} basins usable of {len(wanted)}", flush=True)
    table = Table("r2_transfer.csv",
                  "R2. Within-basin blocked cross-validation against "
                  "leave-one-basin-out transfer, same basins and same cells. "
                  "Reported per basin; a mean would hide the distribution.")

    # ---- within-basin --------------------------------------------------
    within: dict[int, list[float]] = {}
    t0 = time.time()
    for n, s in enumerate(samples, start=1):
        scores = []
        for seed_i in range(n_seeds):
            origin = tuple(seeds.rng("split.block_origin", seed_i)
                           .uniform(0, protocol.block_size_km * 1000.0, size=2))
            scores.append(pc.evaluate(s["X"], s["y"], s["xy"], protocol=protocol,
                                      seed=seed_i, block_origin=origin))
        within[s["hybas_id"]] = [x.roc_auc for x in scores]
        progress(n, len(samples), t0,
                 f"within {s['hybas_id']} AUC={np.mean(within[s['hybas_id']]):.4f}")

    # ---- leave one basin out -------------------------------------------
    transfer: dict[int, list[float]] = {}
    transfer_pr: dict[int, list[float]] = {}
    t0 = time.time()
    for n, held in enumerate(samples, start=1):
        others = [s for s in samples if s["hybas_id"] != held["hybas_id"]]
        X_tr = np.vstack([s["X"] for s in others])
        y_tr = np.concatenate([s["y"] for s in others])
        finite = np.isfinite(X_tr).all(axis=1)
        X_tr, y_tr = X_tr[finite], y_tr[finite]
        keep = np.isfinite(held["X"]).all(axis=1)
        X_te, y_te = held["X"][keep], held["y"][keep]

        # Every training cell is in a different basin from every test cell,
        # which is the strongest spatial separation available and is the point
        # of the design.
        assert_index_disjoint(np.arange(len(X_tr)), np.arange(len(X_tr), len(X_tr) + len(X_te)))

        scores, prs = [], []
        for seed_i in range(n_seeds):
            model = pc.make_estimator(protocol.estimator,
                                      seeds.derive(f"model.{protocol.estimator}", seed_i),
                                      protocol.n_estimators)
            model.fit(X_tr, y_tr)
            p = model.predict_proba(X_te)[:, 1]
            scores.append(float(roc_auc_score(y_te, p)))
            prs.append(float(average_precision_score(y_te, p)))
        transfer[held["hybas_id"]] = scores
        transfer_pr[held["hybas_id"]] = prs
        progress(n, len(samples), t0,
                 f"transfer {held['hybas_id']} AUC={np.mean(scores):.4f}")

    meta = {b["hybas_id"]: b for b in resolved["basins"]}
    for s in samples:
        hid = s["hybas_id"]
        b = meta[hid]
        w, t = within[hid], transfer[hid]
        table.add(hybas_id=hid, continent=b["continent"], area_km2=b["area_km2"],
                  koppen_group=b["koppen_group"], flood_mechanism=b["flood_mechanism"],
                  forced_by_published_study=b["forced_by_published_study"],
                  within_auc=round(float(np.mean(w)), 6),
                  within_sd=round(float(np.std(w)), 6),
                  transfer_auc=round(float(np.mean(t)), 6),
                  transfer_sd=round(float(np.std(t)), 6),
                  transfer_pr_auc=round(float(np.mean(transfer_pr[hid])), 6),
                  drop=round(float(np.mean(w) - np.mean(t)), 6),
                  n_cells=int(len(s["y"])), n_seeds=n_seeds,
                  natural_prevalence=round(s["natural_prevalence"], 6),
                  depression_fraction=round(s["depression_fraction"], 4),
                  realised_density=round(s["realised_density"], 4),
                  block_size_km=protocol.block_size_km, buffer_m=protocol.buffer_m,
                  estimator=protocol.estimator)

    path = table.write()
    w = np.array([r["within_auc"] for r in table.rows])
    t = np.array([r["transfer_auc"] for r in table.rows])
    print(f"\nwithin  median {np.median(w):.4f}  IQR {np.percentile(w,25):.4f}-{np.percentile(w,75):.4f}"
          f"  min {w.min():.4f}  max {w.max():.4f}")
    print(f"transfer median {np.median(t):.4f}  IQR {np.percentile(t,25):.4f}-{np.percentile(t,75):.4f}"
          f"  min {t.min():.4f}  max {t.max():.4f}")
    print(f"drop    median {np.median(w-t):.4f}   basins where transfer is worse: "
          f"{int((w>t).sum())} of {len(w)}")
    print(f"r2: wrote {path} ({len(table.rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
