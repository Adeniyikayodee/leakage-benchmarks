#!/usr/bin/env python3
"""R0: re-derive the opening observation. PLAN.md Phase 5, DECISIONS.md C3.

The observation this paper opens on was recorded in prose, in a docstring, with
no run behind it. A paper about provenance cannot quote a number that has none,
so both configurations are re-derived here under the full section 1.4 protocol
and the recollection is never printed.

TWO AXES, NOT SYMMETRIC

    label side    Permanent water is excluded from both classes. The
                  evaluation population changes, so the estimand changes. The
                  two label definitions are two different tasks and their
                  metrics are reported separately, never differenced.

    feature side  The water-derived land-cover classes are dropped. The
                  estimand is untouched, so delta_1, delta_C and R are defined,
                  and are computed within each label definition.

An analyst repairing this benchmark does both at once, reports one AUC before
and one after, and differences them. That is two errors in one number: a
category error across the estimand, and a redundancy failure on the side where
differencing is legal. R0 measures both.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import yaml

from _runner import Table, load_experiments, progress, protocol_from_config

import provclose as pc
from provclose.dag import NodeKind, ProvenanceDAG
from provclose.redundancy import redundancy_ratio, seed_sd

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from leakcheck import assert_groups_disjoint, assert_index_disjoint  # noqa: E402
from pipeline.basin import load_basin  # noqa: E402
from pipeline.hydrology import route  # noqa: E402

TERRAIN = ("elevation", "slope", "hand", "logacc", "dist_channel", "twi", "curvature")


def build_dag(landcover_codes: list[int], leaking: list[int]) -> ProvenanceDAG:
    """The declared graph. Land cover derived from water observation descends
    from the same node the label does; terrain descends from elevation."""
    dag = ProvenanceDAG()
    dag.add_node("gsw_observation", NodeKind.SOURCE, "observed surface water")
    dag.add_node("dem", NodeKind.SOURCE, "Copernicus elevation")
    dag.add_node("worldcover", NodeKind.SOURCE, "ESA land cover")
    dag.add_node("y", NodeKind.LABEL, "seasonally wet")
    dag.add_edge("gsw_observation", "y")
    for name in TERRAIN:
        dag.add_node(name, NodeKind.FEATURE, "terrain descriptor")
        dag.add_edge("dem", name)
    for code in landcover_codes:
        dag.add_node(f"lc_{code}", NodeKind.FEATURE, f"WorldCover class {code}")
        dag.add_edge("worldcover", f"lc_{code}")
        if code in leaking:
            # This class is DEFINED from surface-water observation, so it
            # descends from the node the label descends from. That edge is the
            # whole reason the closure is non-trivial here.
            dag.add_edge("gsw_observation", f"lc_{code}")
    dag.validate()
    return dag


def landcover_codes(window) -> list[int]:
    finite = window.landcover[np.isfinite(window.landcover)]
    return sorted(int(c) for c in np.unique(finite) if 10 <= c <= 100)


def design_matrix(window, routed, rows: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build the design matrix for `rows` only, one layer at a time.

    The first version stacked every layer over the whole window and then
    indexed. On the 500 km2 window that is fine. On the 20,827 km2 basin it is
    53 million cells: fifteen float64 layers is 6 GB, column_stack makes a
    second copy, and the process was killed by the kernel part way through the
    fourth row.

    Nothing needs the full matrix. At most twenty seeds by eight thousand cells
    are ever scored, so each layer is computed, sampled at `rows`, and dropped
    before the next one is built. Peak memory becomes one layer rather than
    thirty, and the values are identical: sampling a raveled layer is the same
    arithmetic as raveling a stack and sampling it.
    """
    from scipy import ndimage

    cell = window.spec.resolution_m
    dy, dx = np.gradient(routed.z_filled, cell)
    slope = np.hypot(dx, dy)
    del dy, dx

    columns, names = [], []

    def take(name, array):
        columns.append(np.asarray(array).ravel()[rows].astype(np.float64))
        names.append(name)

    take("elevation", window.dem)
    take("slope", slope)
    take("hand", routed.hand)
    with np.errstate(divide="ignore", invalid="ignore"):
        take("logacc", np.log10(routed.flowacc))
        take("twi", np.log(routed.flowacc * cell / np.maximum(slope, 1e-4)))
    del slope
    take("dist_channel", ndimage.distance_transform_edt(~routed.drainage) * cell)
    take("curvature", ndimage.laplace(routed.z_filled) / cell ** 2)
    for code in landcover_codes(window):
        take(f"lc_{code}", window.landcover == code)
    return np.column_stack(columns), tuple(names)


def label_pool(window, routed, cfg, leaky_labels: bool):
    """Positives, negatives, and the cells eligible to be either.

    The label-side intervention is exactly this function's `leaky_labels` flag:
    with it set, permanent water counts as a positive, which is the model
    relocating a river nobody needs a model to find.
    """
    occ = window.occurrence
    labels = cfg["labels"]
    lo, hi = labels["positive_occurrence"]
    finite = np.isfinite(occ) & np.isfinite(window.dem) & routed.valid
    permanent = finite & (occ >= labels["permanent_occurrence"])
    seasonal = finite & (occ >= lo) & (occ < hi)
    positive = (seasonal | permanent) if leaky_labels else seasonal
    negative = finite & (occ < labels["negative_occurrence_below"])
    return positive.ravel(), negative.ravel()


def draw(positive, negative, n_cells, rng):
    pos, neg = np.flatnonzero(positive), np.flatnonzero(negative)
    half = n_cells // 2
    if pos.size < half or neg.size < half:
        half = min(pos.size, neg.size, half)
    if half < 50:
        raise ValueError(f"label pool too small: {pos.size} positive, {neg.size} negative")
    picked = np.concatenate([rng.choice(pos, half, replace=False),
                             rng.choice(neg, half, replace=False)])
    picked.sort()
    return picked


def existing_rows(table) -> set[tuple[str, str]]:
    """Rows already computed, from the partial file. A run that dies at hour
    three should not start again from hour zero."""
    import csv as _csv

    if not table.partial.is_file():
        return set()
    with table.partial.open(newline="", encoding="utf-8") as fh:
        rows = list(_csv.DictReader(l for l in fh if not l.startswith("#")))
    table.rows.extend(rows)
    return {(r["window"], r["label_definition"]) for r in rows}


def main(quick: bool = False) -> int:
    cfg_all = load_experiments()
    cfg = cfg_all["r0"]
    protocol = protocol_from_config(cfg_all)
    seeds = pc.seeds.load()
    n_cells = int(cfg["n_cells"])
    leaking = list(cfg["leaking_landcover_classes"])
    identified = cfg["identified_leak"]

    n_seeds = 2 if quick else seeds.n_seeds
    n_block_seeds = 1 if quick else seeds.n_block_seeds

    import geopandas as gpd, pandas as pd, glob
    from shapely.geometry import Point, box

    lon, lat = cfg["site"]
    half = float(np.sqrt(cfg["windows"]["ward_scale_km2"]) / 2.0) / 111.32
    frames = [gpd.read_file(p) for p in sorted(glob.glob(str(REPO_ROOT / "data/raw/hybas_*_lev06_v1c.zip")))]
    units = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    basin = units[units["HYBAS_ID"] == cfg["windows"]["basin_hybas_id"]].iloc[0]

    windows = {
        "ward_scale": box(lon - half, lat - half, lon + half, lat + half),
        "basin": basin.geometry,
    }
    if quick:
        windows = {"ward_scale": windows["ward_scale"]}

    table = Table("r0_baseline.csv",
                  "R0. Label-side and feature-side interventions on one real case. "
                  "The two label definitions are two different tasks: their metrics "
                  "are reported separately and are NEVER differenced. delta_1, "
                  "delta_C and R are computed within each label definition only.")

    started = time.time()
    jobs = [(w, leaky) for w in windows for leaky in (True, False)]
    done = existing_rows(table)
    if done:
        print(f"resuming: {len(done)} row(s) already on disk, "
              f"{len(jobs) - len(done)} to compute")
        jobs = [(w, l) for w, l in jobs
                if (w, "leaky" if l else "repaired") not in done]
    for n, (window_name, leaky) in enumerate(jobs, start=1):
        geom = windows[window_name]
        bw = load_basin(geom, 0, buffer_km=6.0, resolution_m=30.0)
        routed = route(bw.dem, cell_size_m=30.0,
                       target_density=float(cfg_all["protocol"]["reference_drainage_density_km_per_km2"]),
                       basin_mask=bw.basin_mask)
        codes = landcover_codes(bw)
        dag = build_dag(codes, leaking)
        positive, negative = label_pool(bw, routed, cfg, leaky)
        # The draw is balanced, so the sample prevalence is one half by
        # construction and says nothing. The prevalence that matters for a
        # paper arguing that ROC-AUC hides imbalance is the one in the ground,
        # so both are recorded.
        natural = float(positive.sum() / max(positive.sum() + negative.sum(), 1))
        n_cols = bw.dem.shape[1]

        # Every cell any seed will draw, gathered before the matrix is built.
        picks = {i: draw(positive, negative, n_cells,
                         seeds.rng("sample.label_pool", i)) for i in range(n_seeds)}
        union = np.unique(np.concatenate(list(picks.values())))
        X, names = design_matrix(bw, routed, union)
        position = {cell: k for k, cell in enumerate(union)}
        present = [f"lc_{c}" for c in leaking if f"lc_{c}" in names]
        closure = tuple(sorted(dag.closure([identified]))) if identified in names else ()

        subsets = {"all": names,
                   "minus_identified": tuple(f for f in names if f != identified),
                   "minus_closure": tuple(f for f in names if f not in closure)}
        scores: dict[str, list[float]] = {k: [] for k in subsets}
        prevalence = extra = None

        for seed_i in range(n_seeds):
            picked = picks[seed_i]
            local = np.array([position[c] for c in picked])
            finite_rows = np.isfinite(X[local]).all(axis=1)
            picked, local = picked[finite_rows], local[finite_rows]
            y = positive[picked].astype(int)
            xy = np.column_stack([(picked % n_cols), (picked // n_cols)]).astype(float) * 30.0
            for block_i in range(n_block_seeds):
                origin_rng = seeds.rng("split.block_origin", block_i)
                origin = tuple(origin_rng.uniform(0, protocol.block_size_km * 1000.0, size=2))
                groups = pc.spatial_blocks(xy, protocol.block_size_km * 1000.0, origin)
                from sklearn.model_selection import GroupKFold
                for tr, te in GroupKFold(n_splits=min(protocol.n_outer, len(np.unique(groups)))).split(xy, y, groups):
                    assert_index_disjoint(tr, te)
                    assert_groups_disjoint(groups, tr, te)
                    break
                for key, subset in subsets.items():
                    idx = [names.index(f) for f in subset]
                    s = pc.evaluate(X[local][:, idx], y, xy, protocol=protocol,
                                    seed=seed_i, block_origin=origin)
                    scores[key].append(s.roc_auc)
                    if key == "all" and prevalence is None:
                        prevalence, extra = s.prevalence, s

        m_all = float(np.mean(scores["all"]))
        d1 = m_all - float(np.mean(scores["minus_identified"]))
        dc = m_all - float(np.mean(scores["minus_closure"]))
        sd = seed_sd(scores["all"])
        ratio = redundancy_ratio(d1, dc, side="feature")

        table.add(
            window=window_name, label_definition="leaky" if leaky else "repaired",
            estimand_note=("permanent water counted positive"
                           if leaky else "permanent water excluded from both classes"),
            auc_mean=round(m_all, 4), auc_sd=round(sd, 4),
            auc_minus_identified=round(float(np.mean(scores["minus_identified"])), 4),
            auc_minus_closure=round(float(np.mean(scores["minus_closure"])), 4),
            delta_one=round(d1, 6), delta_closure=round(dc, 6),
            R="NA" if ratio is None else round(ratio, 4),
            below_noise_floor=bool(abs(d1) < 0.5 * sd),
            half_seed_sd=round(0.5 * sd, 6),
            pr_auc=round(extra.pr_auc, 4), brier=round(extra.brier, 4),
            prevalence_sampled=round(prevalence, 4),
            prevalence_natural=round(natural, 6),
            n_positive_pool=int(positive.sum()), n_negative_pool=int(negative.sum()),
            n_cells=int(n_cells),
            n_seeds=n_seeds, n_block_seeds=n_block_seeds,
            n_evaluations=len(scores["all"]),
            identified_leak=identified, closure=" ".join(closure),
            landcover_present=" ".join(present),
            block_size_km=protocol.block_size_km, buffer_m=protocol.buffer_m,
            nested_cv=protocol.nested, estimator=protocol.estimator,
            window_cells=int(bw.dem.size), depression_fraction=round(routed.depression_fraction, 4),
            initiation_cells=routed.initiation_cells,
            realised_density=round(routed.realised_density_km_per_km2, 4))

        progress(n, len(jobs), started,
                 f"{window_name}/{'leaky' if leaky else 'repaired'} "
                 f"AUC={m_all:.4f} d1={d1:+.5f} dC={dc:+.5f}")

    path = table.write()
    print(f"r0: wrote {path} ({len(table.rows)} rows) in {(time.time()-started)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
