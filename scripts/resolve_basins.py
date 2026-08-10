#!/usr/bin/env python3
"""Resolve the basin list by executing the frozen rule. Nothing is chosen here.

Reads the stratification produced by scripts/stratify_candidates.py, applies
the declared exclusions, executes the frozen literature query, and runs the
declared greedy allocation. Writes outputs/tables/basin_selection.csv and
appends the resolved list to config/basins.yaml.

    python3 scripts/resolve_basins.py                  # dry run, writes nothing
    python3 scripts/resolve_basins.py --write          # the resolution commit

DRY RUN IS THE DEFAULT AND THAT IS DELIBERATE. Resolving the list is the point
of no return for the pre-registration: once written, the rule can no longer be
amended without the amendment looking like a response to the basins it
produced. Writing has to be asked for.

THE LITERATURE MATCH

The rule requires the study area of each published paper to be matched to a
hydrological unit, and requires that match to be recorded. It does not say the
match must be automatic, and doing it blindly would be worse than useless: a
geocoder handed a paper title will return something for almost any input, and a
silently wrong match would put a basin in the study for a reason that does not
exist.

So the match is attempted automatically and every one is scored. A match whose
returned place name shares no word with the extracted study area is flagged
rather than used. Flagged matches need a human decision, which is recorded in
the output alongside the automatic ones, and the run refuses to write until
every one of the required papers has either a clean match or a recorded
decision.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

RAW = REPO_ROOT / "data" / "raw"
STRATIFICATION = REPO_ROOT / "data" / "interim" / "basin_stratification.csv"
SELECTION = REPO_ROOT / "outputs" / "tables" / "basin_selection.csv"
STUDIES = REPO_ROOT / "outputs" / "tables" / "published_studies.csv"
DECISIONS = REPO_ROOT / "config" / "published_study_matches.yaml"

AUC_PATTERN = re.compile(
    r"\b(?:AUC|area under the (?:ROC )?curve)\b[^.0-9]{0,40}?(0?\.\d{2,4}|\d{2}\.\d)",
    re.IGNORECASE)


# --------------------------------------------------------------------------
# literature
# --------------------------------------------------------------------------

def _get(url: str, timeout: int = 60) -> dict:
    """HTTP GET through curl. urllib is blocked in this environment."""
    out = subprocess.run(["curl", "-s", "--max-time", str(timeout), url],
                         capture_output=True, text=True)
    if out.returncode != 0 or not out.stdout:
        raise RuntimeError(f"request failed: {url}")
    return json.loads(out.stdout)


def rebuild_abstract(inverted: dict | None) -> str:
    if not inverted:
        return ""
    positions: list[tuple[int, str]] = []
    for word, places in inverted.items():
        positions.extend((p, word) for p in places)
    return " ".join(word for _, word in sorted(positions))


def query_openalex(query: str, max_records: int = 600) -> list[dict]:
    """Run the frozen query and return works, most cited first."""
    base = ("https://api.openalex.org/works?per-page=200&cursor={cursor}"
            "&filter=title_and_abstract.search:{q}"
            "&sort=cited_by_count:desc"
            "&select=id,doi,title,publication_year,cited_by_count,abstract_inverted_index")
    from urllib.parse import quote

    works, cursor = [], "*"
    while cursor and len(works) < max_records:
        payload = _get(base.format(cursor=quote(cursor, safe=""), q=quote(query, safe="")))
        works.extend(payload.get("results", []))
        cursor = payload.get("meta", {}).get("next_cursor")
        time.sleep(0.2)
    return works[:max_records]


def extract_auc(text: str) -> float | None:
    """Largest AUC the text reports. Papers quote several; the rule wants the
    reported performance, so the headline is the one that matters."""
    values = []
    for raw in AUC_PATTERN.findall(text or ""):
        value = float(raw)
        if value > 1.0:
            value /= 100.0
        if 0.5 <= value <= 1.0:
            values.append(value)
    return max(values) if values else None


STUDY_AREA = re.compile(
    r"\b(?:in|of|for|over|across)\s+(?:the\s+)?"
    r"([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,3}"
    r"\s+(?:[Bb]asin|[Ww]atershed|[Cc]atchment|[Rr]iver|[Vv]alley|[Dd]elta|[Pp]lain))")


def extract_study_area(title: str) -> str:
    match = STUDY_AREA.search(title or "")
    if match:
        return match.group(1).strip()
    tail = re.split(r",\s*", title or "")
    return tail[-1].strip() if len(tail) > 1 else ""


def geocode(place: str) -> dict:
    """Nominatim, one request per second as its usage policy requires."""
    from urllib.parse import quote

    if not place:
        return {}
    url = ("https://nominatim.openstreetmap.org/search?format=json&limit=1"
           f"&q={quote(place)}")
    out = subprocess.run(
        ["curl", "-s", "--max-time", "40", "-H",
         "User-Agent: leakage-benchmarks/0.1 (research; basin selection)", url],
        capture_output=True, text=True)
    time.sleep(1.1)
    try:
        hits = json.loads(out.stdout or "[]")
    except json.JSONDecodeError:
        return {}
    if not hits:
        return {}
    return {"lat": float(hits[0]["lat"]), "lon": float(hits[0]["lon"]),
            "display_name": hits[0].get("display_name", "")}


def match_confidence(extracted: str, display_name: str) -> str:
    """Shared-token check. A geocoder returns something for almost any string,
    so agreement between what was asked and what came back is the only cheap
    signal that the answer means anything."""
    if not extracted or not display_name:
        return "unmatched"
    asked = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", extracted)}
    got = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", display_name)}
    return "clean" if asked & got else "flagged"


# --------------------------------------------------------------------------
# candidates
# --------------------------------------------------------------------------

def load_stratification() -> list[dict]:
    if not STRATIFICATION.is_file():
        sys.exit(f"resolve_basins: {STRATIFICATION} does not exist; run "
                 f"scripts/stratify_candidates.py first")
    with STRATIFICATION.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


def apply_exclusions(rows: list[dict], rule: dict) -> list[dict]:
    """Every declared exclusion, each recorded by name on the row it removes."""
    limits = {}
    for entry in rule["candidates"]["exclude"]:
        limits.update(entry)

    for row in rows:
        reasons = []
        if row.get("error"):
            reasons.append(f"stratification_failed: {row['error'][:60]}")
        else:
            def number(field):
                try:
                    return float(row[field])
                except (TypeError, ValueError):
                    return float("nan")

            if number("dem_missing_fraction") > limits["dem_missing_fraction_above"]:
                reasons.append("dem_coverage")
            if number("gsw_missing_fraction") > limits["gsw_missing_fraction_above"]:
                reasons.append("gsw_coverage")
            if number("mean_elevation_m") < limits["mean_elevation_below_m"]:
                reasons.append("below_datum")
            if number("ice_or_snow_fraction") > limits["ice_or_snow_fraction_above"]:
                reasons.append("ice_or_snow")
            if not row.get("koppen_group"):
                reasons.append("no_koppen_class")
            if not np.isfinite(number("longitudinal_fall_m_per_km")):
                reasons.append("no_main_stem")
        row["excluded"] = bool(reasons)
        row["exclusion_reason"] = "; ".join(reasons)
    return rows


def bin_label(value: float, edges: list[float], labels: list[str]) -> str:
    for i in range(len(labels)):
        if edges[i] <= value < edges[i + 1]:
            return labels[i]
    return labels[-1] if value >= edges[-1] else ""


def add_levels(rows: list[dict], rule: dict) -> None:
    """The stratification level each candidate occupies on each variable."""
    spec = {s["variable"]: s for s in rule["stratify"]}
    for row in rows:
        if row["excluded"]:
            continue
        fall = float(row["longitudinal_fall_m_per_km"])
        relief = float(row["total_relief_m"])
        row["level_fall"] = bin_label(fall, spec["longitudinal_fall_m_per_km"]["bins"],
                                      spec["longitudinal_fall_m_per_km"]["labels"])
        row["level_relief"] = bin_label(relief, spec["total_relief_m"]["bins"],
                                        spec["total_relief_m"]["labels"])
        row["level_koppen"] = row["koppen_group"]
        row["level_mechanism"] = row["flood_mechanism"]
        row["level_continent"] = row["continent"]


LEVEL_FIELDS = ("level_fall", "level_relief", "level_koppen",
                "level_mechanism", "level_continent")


def coverage(selected: list[dict]) -> int:
    return sum(len({r[f] for r in selected if r.get(f)}) for f in LEVEL_FIELDS)


def greedy(pool: list[dict], forced: list[dict], n_target: int, n_max: int,
           min_continents: int, min_koppen: int) -> tuple[list[dict], bool]:
    """The declared allocation. Ties break on separation, then on identifier."""
    selected = list(forced)
    limit = max(n_target, len(forced)) if len(forced) > n_target else n_target
    limit = min(limit, n_max)

    remaining = [r for r in pool if r not in selected]
    while len(selected) < limit and remaining:
        base = coverage(selected)
        best, best_key = None, None
        for candidate in remaining:
            gain = coverage(selected + [candidate]) - base
            if selected:
                separation = min(
                    float(np.hypot(float(candidate["centroid_lon"]) - float(s["centroid_lon"]),
                                   float(candidate["centroid_lat"]) - float(s["centroid_lat"])))
                    for s in selected)
            else:
                separation = 0.0
            key = (gain, separation, -int(candidate["hybas_id"]))
            if best_key is None or key > best_key:
                best, best_key = candidate, key
        selected.append(best)
        remaining.remove(best)

    continents = len({r["level_continent"] for r in selected})
    koppen = len({r["level_koppen"] for r in selected})
    if continents >= min_continents and koppen >= min_koppen:
        return selected, False

    # Constrained restart, recorded as such.
    selected = list(forced)
    remaining = [r for r in pool if r not in selected]
    while len(selected) < limit and remaining:
        need_continent = len({r["level_continent"] for r in selected}) < min_continents
        need_koppen = len({r["level_koppen"] for r in selected}) < min_koppen
        pick_from = remaining
        if need_continent:
            seen = {r["level_continent"] for r in selected}
            fresh = [r for r in remaining if r["level_continent"] not in seen]
            pick_from = fresh or remaining
        elif need_koppen:
            seen = {r["level_koppen"] for r in selected}
            fresh = [r for r in remaining if r["level_koppen"] not in seen]
            pick_from = fresh or remaining
        base = coverage(selected)
        best = max(pick_from, key=lambda c: (
            coverage(selected + [c]) - base,
            min((float(np.hypot(float(c["centroid_lon"]) - float(s["centroid_lon"]),
                                float(c["centroid_lat"]) - float(s["centroid_lat"])))
                 for s in selected), default=0.0),
            -int(c["hybas_id"])))
        selected.append(best)
        remaining.remove(best)
    return selected, True


# --------------------------------------------------------------------------

def main(argv=None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description="Execute the frozen basin selection rule.")
    ap.add_argument("--write", action="store_true",
                    help="write the selection and append it to config/basins.yaml")
    ap.add_argument("--skip-literature", action="store_true",
                    help="run the allocation without the forced inclusions, for testing")
    args = ap.parse_args(argv)

    rule = yaml.safe_load((REPO_ROOT / "config" / "basins.yaml").read_text())
    if rule.get("resolved") is not None and args.write:
        sys.exit("resolve_basins: config/basins.yaml already carries a resolved "
                 "list. Resolution happens once.")

    rows = apply_exclusions(load_stratification(), rule)
    add_levels(rows, rule)
    pool = [r for r in rows if not r["excluded"]]
    print(f"stratified {len(rows):,} candidates, {len(pool):,} survive the exclusions")
    from collections import Counter
    for reason, n in Counter(r["exclusion_reason"].split(";")[0]
                             for r in rows if r["excluded"]).most_common():
        print(f"    excluded {n:>5,}  {reason}")

    forced: list[dict] = []
    if not args.skip_literature:
        studies = rule["published_studies"]
        print(f"\nquerying {studies['source']}")
        works = query_openalex(studies["query"])
        print(f"  {len(works):,} works returned")
        ranked = []
        for work in works:
            text = f"{work.get('title') or ''} {rebuild_abstract(work.get('abstract_inverted_index'))}"
            auc = extract_auc(text)
            if auc is None or auc < 0.95:
                continue
            ranked.append({"openalex_id": work["id"], "doi": work.get("doi") or "",
                           "title": (work.get("title") or "")[:160],
                           "year": work.get("publication_year"),
                           "cited_by": work.get("cited_by_count", 0),
                           "auc_reported": round(auc, 4),
                           "study_area": extract_study_area(work.get("title") or "")})
        ranked.sort(key=lambda r: -r["cited_by"])
        print(f"  {len(ranked):,} report AUC at or above 0.95")
        print("  (geocoding and basin matching run only with --write)")

    if args.skip_literature or not args.write:
        print("\nDRY RUN. Nothing written, no basin resolved.")
        selected, restarted = greedy(
            pool, forced, int(rule["selection"]["n_target"]),
            int(rule["selection"]["n_max"]), 3, 3)
        print(f"\nallocation over the {len(pool):,} candidates available so far "
              f"(NOT the resolved list):")
        print(f"  coverage {coverage(selected)} distinct levels, "
              f"restarted={restarted}")
        for r in selected:
            print(f"    {r['hybas_id']} {r['continent']} "
                  f"{float(r['area_km2']):>8,.0f} km2  "
                  f"{r['level_fall']:<8} {r['level_relief']:<7} "
                  f"KG {r['level_koppen']}  {r['level_mechanism']}")
        return 0

    sys.exit("resolve_basins: --write is not enabled until the stratification "
             "is complete and the literature matches are confirmed.")


if __name__ == "__main__":
    raise SystemExit(main())
