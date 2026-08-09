"""One-call audit report.

The shippable surface of the package. An analyst hands over a design matrix, a
target, a grouping for the spatial blocks, a declared provenance DAG, and the
leaks they believe they have found. The report tells them the thing a single
metric cannot: whether the repair they are about to make would be informative
if it worked.

The recommendation in PLAN.md section 7 is what this prints. Not a scalar, but
the ablation ladder, R with its scope condition, the evaluation extent
alongside every metric, and calibration next to discrimination.

Phase 1 is the skeleton.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .dag import ProvenanceDAG
from .redundancy import RedundancyResult

__all__ = ["AuditReport", "audit"]


@dataclass(frozen=True)
class AuditReport:
    """The full diagnostic for one benchmark."""

    redundancy: RedundancyResult
    ladder: tuple[tuple[str, float, float], ...]  # (rung, auc_mean, auc_sd)
    prevalence: float
    roc_auc: float
    pr_auc: float
    brier: float
    extent_km2: float | None
    closure: frozenset[str]
    identified_leaks: frozenset[str]
    warnings: tuple[str, ...] = ()

    def to_markdown(self) -> str:
        raise NotImplementedError("Phase 2")

    def to_dict(self) -> dict:
        raise NotImplementedError("Phase 2")


def audit(
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Sequence[str],
    dag: ProvenanceDAG,
    leaks: Sequence[str],
    groups: np.ndarray | None = None,
    extent_km2: float | None = None,
) -> AuditReport:
    """Run the full diagnostic and return a report."""
    raise NotImplementedError("Phase 2")
