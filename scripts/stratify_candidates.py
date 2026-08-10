#!/usr/bin/env python3
"""Compute the stratification variables for every candidate basin.

Executes step 1 of the frozen rule in config/basins.yaml: build the candidate
pool, and compute for each candidate the five stratification variables and the
four exclusion metrics. It selects nothing. Selection is scripts/resolve_basins.py,
which runs after this and reads its output.

Resumable and parallel. Every candidate is independent, so the work splits
cleanly and a run that dies picks up where it stopped. Parallelism changes no
value: it is the same rule, computed faster, on a job that is network bound.

    python3 scripts/stratify_candidates.py --workers 6

INTERPRETATIONS

The frozen rule leaves three things to the implementation. Each is decided
here, once, and recorded in the output header so a reader sees them without
reading this file.

1. "within the window" means the analysis window the rule defines: the basin
   dilated by the declared buffer. It is the only window the rule defines.

2. The wet-season concentration index is the fraction of mean annual
   precipitation falling in the wettest six consecutive months. Uniform
   rainfall gives 0.5 and a perfectly seasonal regime gives 1.0, which puts
   the declared threshold of 0.6 on a scale where it means something.

3. "any basin cell within 25 km of the coastline and below 10 m" is evaluated
   as: the basin comes within 25 km of the coastline, and its minimum
   elevation is below 10 m. Testing the conjunction cell by cell would need a
   coastline distance raster per basin for a variable the rule already calls a
   coarse proxy.
"""

from __future__ import annotations

import argparse
import csv
import glob
import multiprocessing as mp
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

RAW = REPO_ROOT / "data" / "raw"
CACHE = REPO_ROOT / "data" / "interim" / "basin_stratification.csv"
KOPPEN = f"zip://{RAW / 'koppen_geiger_tif.zip'}!/1991_2020/koppen_geiger_0p00833333.tif"
CLIMATE = REPO_ROOT / "data" / "interim" / "1991_2020" / "ensemble_mean_1p0.nc"
COASTLINE = RAW / "ne_10m_coastline.zip"

# Beck et al. class codes 1-30 in the standard Koppen-Geiger ordering.
KOPPEN_GROUP = {**{c: "A" for c in range(1, 4)},
                **{c: "B" for c in range(4, 8)},
                **{c: "C" for c in range(8, 17)},
                **{c: "D" for c in range(17, 29)},
                **{c: "E" for c in range(29, 31)}}

FIELDS = [
    "hybas_id", "region", "area_km2", "centroid_lon", "centroid_lat",
    "longitudinal_fall_m_per_km", "total_relief_m", "koppen_class",
    "koppen_group", "koppen_source", "flood_mechanism", "continent",
    "wet_season_concentration", "mean_elevation_m", "min_elevation_m",
    "coast_distance_km", "dem_missing_fraction", "gsw_missing_fraction",
    "ice_or_snow_fraction", "window_cells", "cell_size_m", "seconds", "error",
]

_STATE: dict = {}


# --------------------------------------------------------------------------

def load_rule() -> dict:
    import yaml
    return yaml.safe_load((REPO_ROOT / "config" / "basins.yaml").read_text())


def build_pool(rule: dict) -> list[dict]:
    """Area and antimeridian exclusions only. The rest need rasters."""
    import geopandas as gpd

    lo = rule["candidates"]["area_km2"]["min"]
    hi = rule["candidates"]["area_km2"]["max"]
    out = []
    for path in sorted(glob.glob(str(RAW / "hybas_*_lev06_v1c.zip"))):
        region = Path(path).name.split("_")[1]
        frame = gpd.read_file(path)
        bounds = frame.geometry.bounds
        keep = ((frame["SUB_AREA"] >= lo) & (frame["SUB_AREA"] <= hi)
                & ((bounds["maxx"] - bounds["minx"]) < 180))
        for _, row in frame[keep.to_numpy()].iterrows():
            out.append({"hybas_id": int(row["HYBAS_ID"]), "region": region,
                        "area_km2": float(row["SUB_AREA"]),
                        "wkb": row.geometry.wkb})
    out.sort(key=lambda r: r["hybas_id"])
    return out


def _init_worker(buffer_km: float, resolution_m: float) -> None:
    """Open the global layers once per worker rather than once per basin."""
    import geopandas as gpd
    import xarray as xr

    _STATE["buffer_km"] = buffer_km
    _STATE["resolution_m"] = resolution_m
    _STATE["coast"] = gpd.read_file(COASTLINE).to_crs(epsg=4326)
    climate = xr.open_dataset(CLIMATE)
    precip = climate["precipitation"].to_numpy()  # (12, lat, lon)
    _STATE["precip"] = precip
    _STATE["clim_lat"] = climate["lat"].to_numpy()
    _STATE["clim_lon"] = climate["lon"].to_numpy()


def wet_season_concentration(precip_months: np.ndarray) -> float:
    """Share of annual rainfall in the wettest six consecutive months."""
    total = float(precip_months.sum())
    if total <= 0:
        return float("nan")
    doubled = np.concatenate([precip_months, precip_months])
    windows = [doubled[i:i + 6].sum() for i in range(12)]
    return float(max(windows) / total)


def main_stem_fall(routed, cell_size_m: float, basin_mask: np.ndarray) -> float:
    """Fall per kilometre along the flow path with the largest contributing area.

    Walks upstream from the basin outlet, taking at each step the donor with
    the largest accumulation, which is the main stem by the rule's definition.
    """
    flowacc = routed.flowacc
    n_rows, n_cols = flowacc.shape
    inside = basin_mask & routed.valid
    if not inside.any():
        return float("nan")

    flat_outlet = int(np.argmax(np.where(inside, flowacc, -np.inf)))
    receivers = routed.receivers
    z = routed.z_filled.ravel()

    current = flat_outlet
    length_m = 0.0
    seen = {current}
    while True:
        r, c = divmod(current, n_cols)
        best, best_acc = -1, -np.inf
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if not (0 <= nr < n_rows and 0 <= nc < n_cols):
                    continue
                n = nr * n_cols + nc
                if n in seen or receivers[n] != current:
                    continue
                if flowacc[nr, nc] > best_acc:
                    best, best_acc = n, flowacc[nr, nc]
        if best < 0:
            break
        br, bc = divmod(best, n_cols)
        length_m += cell_size_m * (1.4142135623730951 if (br != r and bc != c) else 1.0)
        seen.add(best)
        current = best

    if length_m <= 0:
        return float("nan")
    return float((z[current] - z[flat_outlet]) / (length_m / 1000.0))


def stratify(candidate: dict) -> dict:
    """Every declared variable for one candidate. Never raises."""
    from shapely import wkb as shapely_wkb

    started = time.time()
    row = {f: "" for f in FIELDS}
    row.update(hybas_id=candidate["hybas_id"], region=candidate["region"],
               area_km2=round(candidate["area_km2"], 2),
               continent=candidate["region"])
    try:
        import rasterio
        from rasterio.features import rasterize
        import geopandas as gpd

        from pipeline.basin import WATER_DERIVED_LANDCOVER  # noqa: F401
        from pipeline.hydrology import route
        from pipeline.projection import window_for
        from pipeline.sources import read_window, tiles_for_bounds

        geom = shapely_wkb.loads(candidate["wkb"])
        centroid = geom.centroid
        row["centroid_lon"] = round(float(centroid.x), 5)
        row["centroid_lat"] = round(float(centroid.y), 5)

        spec = window_for(geom, candidate["hybas_id"],
                          buffer_km=_STATE["buffer_km"],
                          resolution_m=_STATE["resolution_m"])
        row["window_cells"] = int(spec.shape[0] * spec.shape[1])
        row["cell_size_m"] = spec.resolution_m

        dem = read_window(tiles_for_bounds(spec.bounds_geographic, "dem"), spec)
        landcover = read_window(tiles_for_bounds(spec.bounds_geographic, "landcover"),
                                spec, resampling="nearest")
        water = read_window(tiles_for_bounds(spec.bounds_geographic, "water"),
                            spec, resampling="nearest")

        z = dem.data
        row["dem_missing_fraction"] = round(float(np.isnan(z).mean()), 5)
        row["gsw_missing_fraction"] = round(float(np.isnan(water.data).mean()), 5)
        row["ice_or_snow_fraction"] = round(float(np.nanmean(landcover.data == 70)), 5)
        row["mean_elevation_m"] = round(float(np.nanmean(z)), 2)
        row["min_elevation_m"] = round(float(np.nanmin(z)), 2)
        row["total_relief_m"] = round(float(np.nanpercentile(z, 99)
                                            - np.nanpercentile(z, 1)), 2)

        projected = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(epsg=spec.epsg)
        basin_mask = rasterize([(projected.iloc[0], 1)], out_shape=spec.shape,
                               transform=dem.transform, fill=0,
                               dtype="uint8").astype(bool)

        routed = route(z, cell_size_m=spec.resolution_m, target_density=1.0,
                       basin_mask=basin_mask)
        row["longitudinal_fall_m_per_km"] = round(
            main_stem_fall(routed, spec.resolution_m, basin_mask), 5)

        # Koppen: centroid class, or the areal mode if the centroid class does
        # not cover half the basin.
        with rasterio.open(KOPPEN) as src:
            window = rasterio.windows.from_bounds(*geom.bounds, src.transform)
            patch = src.read(1, window=window, boundless=True, fill_value=0)
            centroid_class = int(list(src.sample([(centroid.x, centroid.y)]))[0][0])
        valid_classes = patch[(patch >= 1) & (patch <= 30)]
        if valid_classes.size and centroid_class in KOPPEN_GROUP:
            share = float((valid_classes == centroid_class).mean())
        else:
            share = 0.0
        if share >= 0.5:
            koppen_class, source = centroid_class, "centroid"
        elif valid_classes.size:
            koppen_class = int(np.bincount(valid_classes.ravel()).argmax())
            source = "areal_mode"
        else:
            koppen_class, source = 0, "unavailable"
        row["koppen_class"] = koppen_class
        row["koppen_group"] = KOPPEN_GROUP.get(koppen_class, "")
        row["koppen_source"] = source

        lat_i = int(np.abs(_STATE["clim_lat"] - centroid.y).argmin())
        lon_i = int(np.abs(_STATE["clim_lon"] - centroid.x).argmin())
        wsc = wet_season_concentration(_STATE["precip"][:, lat_i, lon_i])
        row["wet_season_concentration"] = round(wsc, 4) if np.isfinite(wsc) else ""

        # In metres, in the basin's own UTM zone. Measuring in degrees and
        # scaling by 111.32 km is wrong away from the equator, because a degree
        # of longitude shrinks with latitude, and it is wrong by a factor of
        # two by 60 degrees north.
        west, south, east, north = geom.bounds
        pad = 1.0  # degrees; 25 km never exceeds this at any latitude in the pool
        nearby = _STATE["coast"].cx[west - pad:east + pad, south - pad:north + pad]
        if len(nearby) == 0:
            coast_km = float("inf")
        else:
            coast_km = float(
                nearby.to_crs(epsg=spec.epsg).distance(projected.iloc[0]).min()) / 1000.0
        row["coast_distance_km"] = (round(coast_km, 2)
                                    if np.isfinite(coast_km) else "")

        group = row["koppen_group"]
        if coast_km < 25.0 and row["min_elevation_m"] < 10.0:
            mechanism = "coastal"
        elif group in ("D", "E") or row["mean_elevation_m"] > 1500.0:
            mechanism = "snowmelt"
        elif group == "A" or (group == "B" and np.isfinite(wsc) and wsc > 0.6):
            mechanism = "monsoonal"
        else:
            mechanism = "pluvial"
        row["flood_mechanism"] = mechanism

    except Exception as exc:  # a remote island may have no tile at all
        row["error"] = f"{type(exc).__name__}: {exc}"[:220]

    row["seconds"] = round(time.time() - started, 2)
    return row


# --------------------------------------------------------------------------

def already_done() -> set[int]:
    if not CACHE.is_file():
        return set()
    with CACHE.open(newline="", encoding="utf-8") as fh:
        return {int(r["hybas_id"]) for r in csv.DictReader(
            l for l in fh if not l.startswith("#")) if r.get("hybas_id")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Stratify the candidate basin pool.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="stop after N candidates")
    args = ap.parse_args(argv)

    rule = load_rule()
    buffer_km = float(rule["window"]["buffer_km"])
    resolution_m = 90.0  # the rule's selection resolution

    pool = build_pool(rule)
    done = already_done()
    todo = [c for c in pool if c["hybas_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"pool {len(pool):,} candidates, {len(done):,} already done, "
          f"{len(todo):,} to do, {args.workers} workers", flush=True)
    if not todo:
        print("nothing to do")
        return 0

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    fresh = not CACHE.is_file()
    started = time.time()
    with CACHE.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        if fresh:
            fh.write("# Stratification of every candidate basin, per the frozen rule in\n"
                     "# config/basins.yaml. Selects nothing. Interpretations: window means\n"
                     "# the basin dilated by the declared buffer; wet_season_concentration\n"
                     "# is the share of annual rainfall in the wettest six consecutive\n"
                     "# months; coastal means the basin comes within 25 km of the coast and\n"
                     "# its minimum elevation is below 10 m.\n")
            writer.writeheader()
            fh.flush()

        context = mp.get_context("spawn")
        with context.Pool(args.workers, initializer=_init_worker,
                          initargs=(buffer_km, resolution_m)) as workers:
            for n, row in enumerate(
                    workers.imap_unordered(stratify, todo, chunksize=1), start=1):
                writer.writerow(row)
                fh.flush()
                if n % 25 == 0 or n == len(todo):
                    elapsed = time.time() - started
                    rate = elapsed / n
                    print(f"  [{n:>6,}/{len(todo):,}] {elapsed/3600:5.2f} h elapsed, "
                          f"{rate*(len(todo)-n)/3600:5.2f} h left, "
                          f"{rate:4.1f} s/candidate", flush=True)

    print(f"wrote {CACHE} in {(time.time()-started)/3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
