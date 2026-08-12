#!/usr/bin/env python3
"""L1: what published flood-susceptibility models report, against their extent.

A CONVENIENCE SAMPLE. One coder, one query, title and abstract only. This is
not a systematic review and the paper does not call it one. It is motivation
for the question and it carries no prevalence claim: nothing here says what
fraction of the literature does anything.

Every field has a coverage fraction, reported beside it. A paper whose abstract
does not state its validation scheme is recorded as unstated rather than
guessed at, and how many do that is itself the most useful number the sample
produces.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from _runner import Table, load_experiments

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

AUC = re.compile(
    r"\b(?:AUC|AUROC|area under the (?:ROC )?curve)\b[^.0-9]{0,40}?(0?\.\d{2,4}|\d{2}\.\d)",
    re.IGNORECASE)

# Area, with the unit attached. Ordered so the larger unit is tried first, or
# "square kilometres" would match the "kilometres" pattern.
AREA = [
    (re.compile(r"([\d,]+(?:\.\d+)?)\s*(?:km2|km\^2|km²|square kilomet(?:er|re)s?)",
                re.IGNORECASE), 1.0),
    (re.compile(r"([\d,]+(?:\.\d+)?)\s*(?:ha\b|hectares?)", re.IGNORECASE), 0.01),
    (re.compile(r"([\d,]+(?:\.\d+)?)\s*(?:m2|m\^2|m²|square met(?:er|re)s?)",
                re.IGNORECASE), 1e-6),
]


def get(url: str) -> dict:
    out = subprocess.run(["curl", "-s", "--max-time", "60", url],
                         capture_output=True, text=True)
    return json.loads(out.stdout or "{}")


def rebuild_abstract(inverted) -> str:
    if not inverted:
        return ""
    pos = [(p, w) for w, places in inverted.items() for p in places]
    return " ".join(w for _, w in sorted(pos))


def extract_auc(text: str):
    values = []
    for raw in AUC.findall(text or ""):
        v = float(raw)
        if v > 1.0:
            v /= 100.0
        if 0.5 <= v <= 1.0:
            values.append(v)
    return max(values) if values else None


def extract_area_km2(text: str):
    """Largest area mentioned, in square kilometres.

    Largest, not first: abstracts often give a sub-catchment before the region.
    A study reporting several areas is reporting the extent of the largest, and
    taking the first would systematically understate it.
    """
    best = None
    for pattern, factor in AREA:
        for raw in pattern.findall(text or ""):
            try:
                v = float(raw.replace(",", "")) * factor
            except ValueError:
                continue
            if 0.1 <= v <= 1e7 and (best is None or v > best):
                best = v
    return best


def classify(text: str, patterns: dict) -> str:
    low = (text or "").lower()
    for name, needles in patterns.items():
        if any(n.lower() in low for n in needles):
            return name
    return "unstated"


def main(quick: bool = False) -> int:
    cfg = load_experiments()["l1"]
    base = ("https://api.openalex.org/works?per-page=200&cursor={cursor}"
            "&filter=title_and_abstract.search:{q}&sort=cited_by_count:desc"
            "&select=id,doi,title,publication_year,cited_by_count,abstract_inverted_index")
    from urllib.parse import quote

    works, cursor = [], "*"
    limit = 200 if quick else int(cfg["max_records"])
    while cursor and len(works) < limit:
        payload = get(base.format(cursor=quote(cursor, safe=""),
                                  q=quote(cfg["query"], safe="")))
        works.extend(payload.get("results", []))
        cursor = payload.get("meta", {}).get("next_cursor")
        time.sleep(0.2)
    works = works[:limit]
    print(f"{len(works)} works from the query", flush=True)

    table = Table("l1_literature.csv",
                  "L1 CONVENIENCE SAMPLE. Not a systematic review, one coder, "
                  "title and abstract only, no prevalence claim. Fields are blank "
                  "where the abstract does not state them; the coverage fractions "
                  "are printed by the script and reported in the paper.")

    for w in works:
        text = f"{w.get('title') or ''} {rebuild_abstract(w.get('abstract_inverted_index'))}"
        auc = extract_auc(text)
        area = extract_area_km2(text)
        table.add(openalex_id=w["id"].rsplit("/", 1)[-1], doi=w.get("doi") or "",
                  year=w.get("publication_year"), cited_by=w.get("cited_by_count", 0),
                  title=(w.get("title") or "")[:140].replace(",", " "),
                  reported_auc=round(auc, 4) if auc else "",
                  study_area_km2=round(area, 2) if area else "",
                  validation_scheme=classify(text, cfg["validation_patterns"]),
                  label_source=classify(text, cfg["label_patterns"]),
                  has_abstract=bool(w.get("abstract_inverted_index")))

    path = table.write()
    rows = table.rows
    n = len(rows)
    with_auc = [r for r in rows if r["reported_auc"] != ""]
    with_area = [r for r in rows if r["study_area_km2"] != ""]
    both = [r for r in rows if r["reported_auc"] != "" and r["study_area_km2"] != ""]

    print(f"\ncoverage, from title and abstract only:")
    print(f"  abstract present   {sum(1 for r in rows if r['has_abstract'])/n*100:5.1f}%")
    print(f"  reported AUC       {len(with_auc)/n*100:5.1f}%  ({len(with_auc)})")
    print(f"  study area         {len(with_area)/n*100:5.1f}%  ({len(with_area)})")
    print(f"  both, plottable    {len(both)/n*100:5.1f}%  ({len(both)})")
    for field, key in (("validation scheme", "validation_scheme"),
                       ("label source", "label_source")):
        from collections import Counter
        counts = Counter(r[key] for r in rows)
        share = {k: f"{v/n*100:.0f}%" for k, v in counts.most_common()}
        print(f"  {field:<18} {share}")

    if with_auc:
        a = np.array([r["reported_auc"] for r in with_auc])
        print(f"\nreported AUC: median {np.median(a):.3f}  "
              f"at or above 0.95: {int((a >= 0.95).sum())} of {len(a)} "
              f"({(a >= 0.95).mean()*100:.0f}%)")
    if both:
        ar = np.array([r["study_area_km2"] for r in both])
        au = np.array([r["reported_auc"] for r in both])
        print(f"plottable against extent: {len(both)} points, "
              f"area {ar.min():,.0f} to {ar.max():,.0f} km2")
        print(f"  Spearman(area, AUC) = {__import__('scipy.stats', fromlist=['spearmanr']).spearmanr(ar, au).statistic:+.3f}")
    print(f"l1: wrote {path} ({n} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(quick="--quick" in sys.argv))
