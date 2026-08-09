"""One-call audit report.

The shippable surface of the package. An analyst hands over a design matrix, a
target, coordinates, a declared provenance DAG, and the leaks they believe they
have found. The report answers the question a single metric cannot: whether the
repair they are about to make would be informative if it worked.

What it prints is PLAN.md section 7's recommendation, in the order that
recommendation gives. Not a scalar. The ablation ladder, R with its scope
condition, the evaluation extent beside every metric, and calibration next to
discrimination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ._evaluate import Protocol, evaluate
from .dag import ProvenanceDAG
from .redundancy import DEFAULT_DELTA_C_FLOOR, RedundancyResult, assess

__all__ = ["AuditReport", "audit"]


@dataclass(frozen=True)
class AuditReport:
    """The full diagnostic for one benchmark."""

    redundancy: RedundancyResult
    ladder: tuple[tuple[str, float, float], ...]  # (rung, roc_auc, pr_auc)
    prevalence: float
    roc_auc: float
    pr_auc: float
    brier: float
    extent_km2: float | None
    closure: frozenset[str]
    identified_leaks: frozenset[str]
    n_cells: int
    n_blocks: int
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        row = self.redundancy.as_row()
        row.update({
            "roc_auc": round(self.roc_auc, 6),
            "pr_auc": round(self.pr_auc, 6),
            "brier": round(self.brier, 6),
            "prevalence": round(self.prevalence, 6),
            "extent_km2": self.extent_km2,
            "n_cells": self.n_cells,
            "n_blocks": self.n_blocks,
            "closure": " ".join(sorted(self.closure)),
            "identified_leaks": " ".join(sorted(self.identified_leaks)),
        })
        return row

    def to_markdown(self) -> str:
        r = self.redundancy
        ratio = "NA" if r.ratio is None else f"{r.ratio:.3f}"
        lines = [
            "## Audit",
            "",
            f"Evaluated on {self.n_cells:,} cells in {self.n_blocks:,} spatial blocks"
            + (f", extent {self.extent_km2:,.0f} km2." if self.extent_km2 else "."),
            f"Class prevalence {self.prevalence:.3f}.",
            "",
            f"ROC-AUC {self.roc_auc:.4f}, PR-AUC {self.pr_auc:.4f}, "
            f"Brier {self.brier:.4f}.",
            "",
            "### Redundancy",
            "",
            f"Identified leaks: {', '.join(sorted(self.identified_leaks))}.",
            f"Provenance closure: {', '.join(sorted(self.closure))}.",
            "",
            f"delta_1 = {r.delta_one:.4f}, delta_C = {r.delta_closure:.4f}, "
            f"R = {ratio}, seed sd = {r.sd_seed:.4f} over {r.n_seeds} seeds.",
            "",
        ]
        if r.reason:
            lines += [f"R is undefined here. {r.reason}.", ""]
        elif r.below_noise_floor:
            lines += [
                f"delta_1 is below half the seed standard deviation "
                f"({r.delta_one:.4f} against {0.5 * r.sd_seed:.4f}), so removing "
                f"the identified leak moved the metric by an amount this "
                f"evaluation cannot distinguish from zero. That is not evidence "
                f"the benchmark is clean. Removing the closure moved it by "
                f"{r.delta_closure:.4f}.",
                "",
            ]
        lines += ["### Ablation ladder", "", "| Rung | ROC-AUC | PR-AUC |", "|---|---|---|"]
        for rung, roc, pr in self.ladder:
            lines.append(f"| {rung} | {roc:.4f} | {pr:.4f} |")
        if self.warnings:
            lines += ["", "### Warnings", ""] + [f"- {w}" for w in self.warnings]
        return "\n".join(lines)


def audit(
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Sequence[str],
    dag: ProvenanceDAG,
    leaks: Sequence[str],
    coords: np.ndarray,
    protocol: Protocol | None = None,
    seed_indices: Sequence[int] = (0, 1, 2, 3, 4),
    extent_km2: float | None = None,
    floor: float = DEFAULT_DELTA_C_FLOOR,
) -> AuditReport:
    """Run the full diagnostic and return a report."""
    protocol = protocol or Protocol()
    feature_names = tuple(feature_names)
    X = np.asarray(X, dtype=float)

    def score_full(names, seed_index):
        idx = [feature_names.index(n) for n in names]
        return evaluate(X[:, idx], y, coords, protocol=protocol, seed=int(seed_index))

    def score(names, seed_index):
        return score_full(names, seed_index).roc_auc

    result = assess(score, feature_names, dag, leaks,
                    seed_indices=seed_indices, floor=floor)
    closure = dag.closure(leaks)

    headline = score_full(feature_names, seed_indices[0])
    rungs = [
        ("all features", feature_names),
        ("minus identified leaks", tuple(f for f in feature_names if f not in set(leaks))),
        ("minus provenance closure", tuple(f for f in feature_names if f not in closure)),
    ]
    ladder = []
    for name, subset in rungs:
        if not subset:
            continue
        s = score_full(subset, seed_indices[0])
        ladder.append((name, s.roc_auc, s.pr_auc))

    warnings = []
    if result.ratio is not None and result.ratio >= 0.8:
        warnings.append(
            "R is at or above 0.8: single-leak removal recovers almost none of "
            "the closure's effect, so a stable metric under that repair says "
            "nothing about whether the benchmark is clean.")
    if result.below_noise_floor:
        warnings.append(
            "delta_1 is below half the seed standard deviation. Do not read the "
            "metric holding still as an all-clear.")
    if headline.prevalence < 0.05 or headline.prevalence > 0.95:
        warnings.append(
            f"class prevalence is {headline.prevalence:.3f}; ROC-AUC is "
            f"insensitive at this imbalance and PR-AUC is the one to read.")

    return AuditReport(
        redundancy=result,
        ladder=tuple(ladder),
        prevalence=headline.prevalence,
        roc_auc=headline.roc_auc,
        pr_auc=headline.pr_auc,
        brier=headline.brier,
        extent_km2=extent_km2,
        closure=closure,
        identified_leaks=frozenset(leaks),
        n_cells=headline.n_cells,
        n_blocks=headline.n_blocks,
        warnings=tuple(warnings),
    )
