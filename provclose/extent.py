"""Support collapse: what the evaluation extent does to a metric.

Over a small enough domain, a feature that carries no causal information can
still be a near-lookup for the label, because the domain does not contain the
counterexamples. Absolute elevation over one floodplain window is the worked
case. The metric earned that way is a property of the extent, not of the
model, and it does not survive a wider domain.

The design control is constant-N subsampling (DECISIONS.md C6). Drawing the
same number of cells at every extent is what makes the extent effect
identifiable, because otherwise a falling curve is equally well explained by
sample size. The draw is stratified by label so prevalence is held too.

Phase 1 is the skeleton.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

__all__ = ["ExtentSpec", "ExtentPoint", "nested_extents", "subsample_constant_n"]


@dataclass(frozen=True)
class ExtentSpec:
    """One rung of the nested-extent ladder."""

    extent_km2: float
    resolution_m: float
    cells_drawn: int
    stratify_by: str = "label"


@dataclass(frozen=True)
class ExtentPoint:
    """One measured rung, as written to the output CSV."""

    extent_km2: float
    resolution_m: float
    cells_drawn: int
    prevalence: float
    roc_auc: float
    pr_auc: float
    brier: float
    sd_seed: float


def nested_extents(
    centre: tuple[float, float],
    extents_km2: Sequence[float],
    resolution_m: float,
) -> list[ExtentSpec]:
    """Concentric windows about a fixed centre, smallest first.

    Nested rather than disjoint, so every larger window contains every smaller
    one and the curve cannot be explained by having moved to different ground.
    """
    raise NotImplementedError("Phase 2")


def subsample_constant_n(
    labels: np.ndarray,
    n: int,
    rng: np.random.Generator,
    *,
    stratify: bool = True,
) -> np.ndarray:
    """Draw exactly ``n`` indices, holding prevalence fixed when ``stratify``.

    Raises when the pool cannot supply ``n``, rather than quietly returning a
    smaller sample and reintroducing the confound the constant-N design exists
    to remove.
    """
    raise NotImplementedError("Phase 2")
