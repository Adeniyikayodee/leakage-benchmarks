#!/usr/bin/env python3
"""R1: what the evaluation extent does to the metric, on real data.

Five nested rungs from 100 to 1,000,000 square kilometres, at one resolution
and one cell budget throughout, so neither pixel size nor sample size can
explain a curve that falls with extent.

CONSTRUCTION. The ladder is built from many separately routed windows rather
than one enormous one. At the widest rung a single window would be 1.1 billion
cells, and it would also be the wrong object: height above the nearest drainage
is local, so a million square kilometres is many drainage systems and not one.
Units are ordered by distance from the centre in an azimuthal equidistant
projection about it, so each rung contains every narrower rung and a falling
curve cannot be explained by having moved to different ground.

THREE FEATURE SETS. The question is which channel the extent acts on. R0
already showed a full model holding across a factor of forty in area, because
HAND does not decay as the domain widens. A single curve would hide that.

Resumable: every routed unit's sample is cached to disk, and the rungs are
scored from the cache.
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

CACHE = REPO_ROOT / "data" / "interim" / "r1_units"
TERRAIN = ("slope", "hand", "logacc", "dist_channel", "twi", "curvature")


def unit_sample(geom, hybas_id, *, resolution_m, target_density, labels_cfg,
                n_sample, seed_rng, aeqd_crs, radii_m):
    """Route one unit and return a sample of cells with their features."""
    from scipy import ndimage

    bw = load_basin(geom, hybas_id, buffer_km=6.0, resolution_m=resolution_m)
    routed = route(bw.dem, cell_size_m=resolution_m,
                   target_density=target_density, basin_mask=bw.basin_mask)

    occ = bw.occurrence
    lo, hi = labels_cfg["positive_occurrence"]
    finite = np.isfinite(occ) & np.isfinite(bw.dem) & routed.valid & bw.basin_mask
    positive = (finite & (occ >= lo) & (occ < hi)).ravel()
    negative = (finite & (occ < labels_cfg["negative_occurrence_below"])).ravel()

    # Distance from the ladder's centre, needed before the draw rather than
    # after it. A uniform draw over the unit leaves only whatever happens to
    # fall inside a narrow radius: the first run scored the 100 km2 rung on 638
    # cells against a declared budget of 200,000, because 100 km2 is half a per
    # cent of this unit. Each rung gets its own draw within its own radius.
    import pyproj

    n_cols_full = bw.dem.shape[1]
    minx0, _, _, maxy0 = bw.spec.bounds_utm
    all_idx = np.arange(bw.dem.size)
    to_geo = pyproj.Transformer.from_crs(bw.spec.epsg, 4326, always_xy=True)
    to_aeqd = pyproj.Transformer.from_crs(4326, aeqd_crs, always_xy=True)

    def distances(idx):
        lo_, la_ = to_geo.transform(minx0 + (idx % n_cols_full) * resolution_m,
                                    maxy0 - (idx // n_cols_full) * resolution_m)
        ax_, ay_ = to_aeqd.transform(lo_, la_)
        return np.hypot(ax_, ay_)

    pos, neg = np.flatnonzero(positive), np.flatnonzero(negative)
    if pos.size < 25 or neg.size < 25:
        return None
    d_pos, d_neg = distances(pos), distances(neg)

    chosen = []
    for radius in sorted(radii_m):
        p_in, n_in = pos[d_pos <= radius], neg[d_neg <= radius]
        half = min(n_sample // 2, p_in.size, n_in.size)
        if half < 25:
            continue
        chosen.append(seed_rng.choice(p_in, half, replace=False))
        chosen.append(seed_rng.choice(n_in, half, replace=False))
    if not chosen:
        return None
    picked = np.unique(np.concatenate(chosen))

    cell = resolution_m
    dy, dx = np.gradient(routed.z_filled, cell)
    slope = np.hypot(dx, dy)
    del dy, dx
    columns = {"elevation": bw.dem.ravel()[picked], "slope": slope.ravel()[picked],
               "hand": routed.hand.ravel()[picked]}
    with np.errstate(divide="ignore", invalid="ignore"):
        columns["logacc"] = np.log10(routed.flowacc).ravel()[picked]
        columns["twi"] = np.log(routed.flowacc * cell
                                / np.maximum(slope, 1e-4)).ravel()[picked]
    del slope
    columns["dist_channel"] = (ndimage.distance_transform_edt(~routed.drainage)
                               * cell).ravel()[picked]
    columns["curvature"] = (ndimage.laplace(routed.z_filled) / cell ** 2).ravel()[picked]

    # Coordinates in ONE frame, azimuthal equidistant about the ladder's
    # centre, not in each unit's own UTM zone. Two bugs die here.
    #
    # Blocking: cells from different UTM zones carry the same easting and
    # northing, so a block grid laid on per-unit coordinates would put cells a
    # thousand kilometres apart into one block, and the wide rungs would have
    # been scored with meaningless spatial folds.
    #
    # Nesting: a rung narrower than one unit has to be a sub-window of it, or
    # the three narrow rungs are the same measurement three times. Distance
    # from the centre is what selects them, and this projection is the one that
    # measures it correctly at any latitude.
    n_cols = bw.dem.shape[1]
    minx, _, _, maxy = bw.spec.bounds_utm
    east = minx + (picked % n_cols) * cell
    north = maxy - (picked // n_cols) * cell

    import pyproj

    to_geographic = pyproj.Transformer.from_crs(bw.spec.epsg, 4326, always_xy=True)
    lon, lat = to_geographic.transform(east, north)
    to_aeqd = pyproj.Transformer.from_crs(4326, aeqd_crs, always_xy=True)
    ax, ay = to_aeqd.transform(lon, lat)
    xy = np.column_stack([ax, ay])
    return {"columns": columns, "y": positive[picked].astype(int), "xy": xy,
            "distance_m": np.hypot(ax, ay),
            "hybas_id": int(hybas_id), "epsg": bw.spec.epsg,
            "n_positive": int(pos.size), "n_negative": int(neg.size),
            "depression_fraction": routed.depression_fraction}


def ordered_units(centre, pool_ids):
    """Pool units ordered by distance from the centre, measured properly."""
    import geopandas as gpd, pandas as pd, glob

    frames = [gpd.read_file(p) for p in
              sorted(glob.glob(str(REPO_ROOT / "data/raw/hybas_*_lev06_v1c.zip")))]
    units = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    units = units[units["HYBAS_ID"].isin(pool_ids)].copy()
    lon, lat = centre
    # Azimuthal equidistant about the centre: distances in metres, correct at
    # any latitude. Measuring in degrees is the error that put a Nigerian
    # study area in Kansas earlier in this phase.
    aeqd = f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m"
    projected = units.to_crs(aeqd)
    units["distance_m"] = projected.geometry.centroid.distance(
        __import__("shapely").geometry.Point(0, 0))
    return units.sort_values(["distance_m", "HYBAS_ID"]).reset_index(drop=True)


def main(quick: bool = False) -> int:
    import csv as _csv

    cfg_all = load_experiments()
    cfg = cfg_all["r1"]
    synth = yaml.safe_load((REPO_ROOT / "config" / "synth.yaml").read_text())
    protocol = protocol_from_config(cfg_all)
    seeds = pc.seeds.load()

    from provclose.synth import as_float_list
    extents = as_float_list(synth["features"]["support_collapse"]["extent_km2"],
                            where="extent_km2")
    budget = int(cfg["cells_per_extent"])  # amended; see config/experiments.yaml
    centre = cfg_all["r0"]["site"]
    labels_cfg = cfg_all["r0"]["labels"]
    density = float(cfg_all["protocol"]["reference_drainage_density_km_per_km2"])
    n_seeds = 2 if quick else int(cfg["n_seeds"])
    if quick:
        extents, budget = extents[:2], 1000

    with (REPO_ROOT / "outputs/tables/basin_selection.csv").open(newline="") as fh:
        pool_ids = {int(r["hybas_id"]) for r in
                    _csv.DictReader(l for l in fh if not l.startswith("#"))
                    if r["excluded"] == "False"}
    lon0, lat0 = centre
    aeqd = f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m"
    units = ordered_units(centre, pool_ids)

    # How many units each rung needs, and therefore how many to route.
    cumulative = units["SUB_AREA"].cumsum().to_numpy()
    need = {e: int(np.searchsorted(cumulative, e) + 1) for e in extents}
    n_units = min(max(need.values()), len(units))
    print(f"rungs need {[need[e] for e in extents]} units; routing {n_units}", flush=True)

    CACHE.mkdir(parents=True, exist_ok=True)
    started = time.time()
    samples: list[dict] = []
    for i in range(n_units):
        row = units.iloc[i]
        path = CACHE / f"{int(row['HYBAS_ID'])}_{int(protocol.block_size_km*1000)}.pkl"
        if path.is_file():
            samples.append(pickle.loads(path.read_bytes()))
            continue
        # Only the rungs this unit participates in.
        mine = [1000.0 * float(np.sqrt(e / np.pi)) for e in extents if i < need[e]]
        got = unit_sample(row.geometry, int(row["HYBAS_ID"]), resolution_m=30.0,
                          target_density=density, labels_cfg=labels_cfg,
                          n_sample=budget,
                          seed_rng=seeds.rng("sample.extent", i), aeqd_crs=aeqd,
                          radii_m=mine)
        if got is None:
            got = {"skipped": True, "hybas_id": int(row["HYBAS_ID"])}
        path.write_bytes(pickle.dumps(got))
        samples.append(got)
        if (i + 1) % 5 == 0 or i + 1 == n_units:
            progress(i + 1, n_units, started, f"routed {int(row['HYBAS_ID'])}")

    usable = [s for s in samples if not s.get("skipped")]
    print(f"{len(usable)} of {n_units} units usable", flush=True)

    table = Table("r1_extent_auc.csv",
                  "R1 nested extent ladder at one resolution and one cell budget. "
                  "Units are ordered by distance from the centre in an azimuthal "
                  "equidistant projection, so every rung contains every narrower one.")

    jobs = [(e, name) for e in extents for name in cfg["feature_sets"]]
    t0 = time.time()
    for n, (extent, set_name) in enumerate(jobs, start=1):
        radius_m = 1000.0 * float(np.sqrt(extent / np.pi))
        take = [s for s in samples[:need[extent]] if not s.get("skipped")]
        take = [{**s, "keep": s["distance_m"] <= radius_m} for s in take]
        take = [s for s in take if s["keep"].sum() >= 50]
        if not take:
            continue
        columns = cfg["feature_sets"][set_name]
        rows = []
        for seed_i in range(n_seeds):
            rng = seeds.rng("sample.extent", 100 + seed_i)
            per = max(budget // len(take), 20)
            Xs, ys, xys = [], [], []
            for s in take:
                inside = np.flatnonzero(s["keep"])
                m = inside.size
                idx = inside[rng.choice(m, size=min(per, m), replace=False)]
                Xs.append(np.column_stack([s["columns"][c][idx] for c in columns]))
                ys.append(s["y"][idx])
                xys.append(s["xy"][idx])
            X = np.vstack(Xs); y = np.concatenate(ys); xy = np.vstack(xys)
            finite = np.isfinite(X).all(axis=1)
            X, y, xy = X[finite], y[finite], xy[finite]
            if len(np.unique(y)) < 2:
                continue
            groups = pc.spatial_blocks(xy, protocol.block_size_km * 1000.0)
            from sklearn.model_selection import GroupKFold
            for tr, te in GroupKFold(n_splits=min(protocol.n_outer, len(np.unique(groups)))).split(X, y, groups):
                assert_index_disjoint(tr, te); assert_groups_disjoint(groups, tr, te)
                break
            rows.append(pc.evaluate(X, y, xy, protocol=protocol, seed=seed_i))
        if not rows:
            continue
        table.add(extent_km2=extent, feature_set=set_name, n_features=len(columns),
                  n_units=len(take), radius_km=round(radius_m / 1000.0, 1),
                  resolution_m=30.0,
                  roc_auc_mean=round(float(np.mean([r.roc_auc for r in rows])), 6),
                  roc_auc_sd=round(float(np.std([r.roc_auc for r in rows])), 6),
                  pr_auc_mean=round(float(np.mean([r.pr_auc for r in rows])), 6),
                  brier_mean=round(float(np.mean([r.brier for r in rows])), 6),
                  prevalence=round(float(np.mean([r.prevalence for r in rows])), 6),
                  n_cells=int(np.mean([r.n_cells for r in rows])),
                  n_blocks=int(np.mean([r.n_blocks for r in rows])),
                  cells_per_block=round(float(np.mean([r.n_cells / max(r.n_blocks, 1) for r in rows])), 3),
                  n_seeds=len(rows), block_size_km=protocol.block_size_km,
                  buffer_m=protocol.buffer_m, estimator=protocol.estimator)
        progress(n, len(jobs), t0,
                 f"{extent:.0e} {set_name} AUC={table.rows[-1]['roc_auc_mean']:.4f}")

    path = table.write()
    print(f"r1: wrote {path} ({len(table.rows)} rows) in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
