#!/usr/bin/env python3
"""R4: train on one label product, test on another with different provenance.

Alternative A4 says the result is an artefact of noise in the surface-water
record the labels come from. The answer is to score the same models against
labels from a different sensor, a different revisit, a different period and a
different algorithm, on the same cells.

    training labels   JRC Global Surface Water, Landsat, 30 m, 1984-2021
    testing labels    Global Flood Database v3, MODIS, 250 m, per event

INDEPENDENCE, QUALIFIED. The flood database carries a jrc_perm_water band, so
its own processing used the JRC record to mask permanent water. Only the
flooded band is read here and no JRC band is used, but the two label sets are
not independent end to end. They differ in sensor, revisit, period and
algorithm; they share a permanent-water mask. Saying "independent" without that
sentence would be overclaiming, and a reader opening the product would find it.

Reuses R3's per-basin cache, and recovers each basin's projection from
window_for rather than re-routing, since that function is deterministic given
the geometry and the declared buffer.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from _runner import Table, load_experiments, progress, protocol_from_config

import provclose as pc

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.projection import window_for  # noqa: E402

R3_CACHE = REPO_ROOT / "data" / "interim" / "r3_basins"
FOOTPRINTS = REPO_ROOT / "data" / "interim" / "gfd_footprints.json"
GFD_ROOT = "https://storage.googleapis.com/gfd_v3"


def list_events() -> list[str]:
    names, token = [], ""
    while True:
        url = (f"https://storage.googleapis.com/storage/v1/b/gfd_v3/o"
               f"?maxResults=1000&fields=items(name),nextPageToken")
        if token:
            url += f"&pageToken={token}"
        out = subprocess.run(["curl", "-s", "--max-time", "60", url],
                             capture_output=True, text=True)
        payload = json.loads(out.stdout)
        names.extend(i["name"] for i in payload.get("items", [])
                     if i["name"].endswith(".tif"))
        token = payload.get("nextPageToken")
        if not token:
            break
    return sorted(names)


def footprints() -> dict[str, list[float]]:
    """Bounds of every event, read from headers only and cached."""
    if FOOTPRINTS.is_file():
        return json.loads(FOOTPRINTS.read_text())
    import rasterio

    names = list_events()
    print(f"  indexing {len(names)} flood events by header", flush=True)
    out, started = {}, time.time()
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        for i, name in enumerate(names, start=1):
            try:
                with rasterio.open(f"/vsicurl/{GFD_ROOT}/{name}") as src:
                    out[name] = [float(v) for v in src.bounds]
            except Exception:
                continue
            if i % 100 == 0:
                print(f"    {i}/{len(names)} in {(time.time()-started)/60:.1f} min", flush=True)
    FOOTPRINTS.parent.mkdir(parents=True, exist_ok=True)
    FOOTPRINTS.write_text(json.dumps(out))
    return out


def independent_labels(geometry, spec, xy, index) -> tuple[np.ndarray, int]:
    """Flooded in at least one overlapping event, sampled at the given cells."""
    import pyproj
    import rasterio

    west, south, east, north = geometry.bounds
    overlapping = [n for n, (w, s, e, nn) in index.items()
                   if not (e < west or w > east or nn < south or s > north)]
    if not overlapping:
        return np.zeros(len(xy), dtype=int), 0

    to_geo = pyproj.Transformer.from_crs(spec.epsg, 4326, always_xy=True)
    lon, lat = to_geo.transform(xy[:, 0], xy[:, 1])
    points = list(zip(lon, lat))

    flooded = np.zeros(len(xy), dtype=bool)
    used = 0
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        for name in overlapping:
            try:
                with rasterio.open(f"/vsicurl/{GFD_ROOT}/{name}") as src:
                    # Band 1 is `flooded`. No JRC band is read; see the module
                    # docstring on what independence does and does not mean.
                    vals = np.array([v[0] for v in src.sample(points, indexes=[1])],
                                    dtype=float)
            except Exception:
                continue
            used += 1
            flooded |= np.isfinite(vals) & (vals > 0)
    return flooded.astype(int), used


def main(quick: bool = False) -> int:
    import geopandas as gpd, pandas as pd, glob
    from sklearn.metrics import average_precision_score, roc_auc_score

    cfg_all = load_experiments()
    cfg = cfg_all["r4"]
    seeds = pc.seeds.load()
    protocol = protocol_from_config(cfg_all)
    n_seeds = 2 if quick else int(cfg["n_seeds"])

    resolved = yaml.safe_load((REPO_ROOT / "config" / "basins.yaml").read_text())["resolved"]
    meta = {b["hybas_id"]: b for b in resolved["basins"]}
    files = sorted(R3_CACHE.glob("*.pkl"))
    if not files:
        sys.exit("r4: R3's cache is empty; run experiments/r3_ablation.py first")
    samples = [pickle.loads(f.read_bytes()) for f in files]
    if quick:
        samples = samples[:2]

    frames = [gpd.read_file(p) for p in
              sorted(glob.glob(str(REPO_ROOT / "data/raw/hybas_*_lev06_v1c.zip")))]
    units = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)

    index = footprints()
    print(f"{len(index)} flood events indexed, {len(samples)} basins", flush=True)

    table = Table("r4_indep_labels.csv",
                  "R4. Trained on JRC surface water, tested on Global Flood "
                  "Database v3. Different sensor, revisit, period and algorithm; "
                  "the two share a permanent-water mask, which is stated rather "
                  "than glossed.")

    started = time.time()
    for n, s in enumerate(samples, start=1):
        hid = s["hybas_id"]
        geom = units[units["HYBAS_ID"] == hid].iloc[0].geometry
        spec = window_for(geom, hid, buffer_km=6.0, resolution_m=30.0)
        y_indep, n_events = independent_labels(geom, spec, s["xy"], index)

        b = meta[hid]
        row = dict(hybas_id=hid, continent=b["continent"], koppen_group=b["koppen_group"],
                   flood_mechanism=b["flood_mechanism"], n_events=n_events,
                   n_cells=int(len(s["y"])),
                   prevalence_training_labels=round(float(s["y"].mean()), 6),
                   prevalence_independent_labels=round(float(y_indep.mean()), 6),
                   agreement=round(float((y_indep == s["y"]).mean()), 6))

        if n_events == 0 or len(np.unique(y_indep)) < 2:
            row["note"] = ("no overlapping flood event" if n_events == 0
                           else "independent labels are single class in this basin")
            table.add(**row)
            progress(n, len(samples), started, f"{hid} {row['note']}")
            continue

        auc_train_labels, auc_indep, pr_indep = [], [], []
        for seed_i in range(n_seeds):
            keep = np.isfinite(s["X"]).all(axis=1)
            origin = tuple(seeds.rng("split.block_origin", seed_i)
                           .uniform(0, protocol.block_size_km * 1000.0, size=2))
            scored = pc.evaluate(s["X"][keep], s["y"][keep], s["xy"][keep],
                                 protocol=protocol, seed=seed_i, block_origin=origin)
            auc_train_labels.append(scored.roc_auc)

            model = pc.make_estimator(protocol.estimator,
                                      seeds.derive(f"model.{protocol.estimator}", seed_i),
                                      protocol.n_estimators)
            model.fit(s["X"][keep], s["y"][keep])
            p = model.predict_proba(s["X"][keep])[:, 1]
            auc_indep.append(float(roc_auc_score(y_indep[keep], p)))
            pr_indep.append(float(average_precision_score(y_indep[keep], p)))

        row.update(auc_on_training_labels=round(float(np.mean(auc_train_labels)), 6),
                   auc_on_independent_labels=round(float(np.mean(auc_indep)), 6),
                   pr_auc_on_independent_labels=round(float(np.mean(pr_indep)), 6),
                   drop=round(float(np.mean(auc_train_labels) - np.mean(auc_indep)), 6),
                   n_seeds=n_seeds, note="")
        table.add(**row)
        progress(n, len(samples), started,
                 f"{hid} {n_events} events  GSW={row['auc_on_training_labels']:.4f} "
                 f"GFD={row['auc_on_independent_labels']:.4f}")

    path = table.write()
    scored = [r for r in table.rows if r.get("auc_on_independent_labels")]
    if scored:
        a = np.array([r["auc_on_independent_labels"] for r in scored])
        d = np.array([r["drop"] for r in scored])
        print(f"\nscored on independent labels in {len(scored)} of {len(table.rows)} basins")
        print(f"  AUC median {np.median(a):.4f}  range {a.min():.4f}-{a.max():.4f}")
        print(f"  drop from training labels: median {np.median(d):.4f}  max {d.max():.4f}")
    print(f"r4: wrote {path} ({len(table.rows)} rows) in {(time.time()-started)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
