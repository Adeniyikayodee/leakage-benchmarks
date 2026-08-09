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


class SampleTooSmall(ValueError):
    """Raised when the pool cannot supply the declared constant-N budget."""


def nested_extents(
    centre: tuple[float, float],
    extents_km2: Sequence[float],
    resolution_m: float,
    cells_drawn: int,
) -> list[ExtentSpec]:
    """Concentric windows about a fixed centre, smallest first.

    Nested rather than disjoint, so every larger window contains every smaller
    one and a falling curve cannot be explained by having moved to different
    ground. Resolution is held fixed across the ladder, which is what keeps the
    extent effect from being read off a change of pixel size.
    """
    extents = sorted(float(e) for e in extents_km2)
    if extents and extents[0] <= 0:
        raise ValueError("extents must be positive")
    return [ExtentSpec(extent_km2=e, resolution_m=float(resolution_m),
                       cells_drawn=int(cells_drawn)) for e in extents]


def window_bounds(centre: tuple[float, float], extent_km2: float) -> tuple[float, float, float, float]:
    """Square window of the given area about ``centre``, in metres."""
    half = float(np.sqrt(extent_km2 * 1e6)) / 2.0
    return (centre[0] - half, centre[1] - half, centre[0] + half, centre[1] + half)


def subsample_constant_n(
    labels: np.ndarray,
    n: int,
    rng: np.random.Generator,
    *,
    stratify: bool = True,
    prevalence: float | None = None,
) -> np.ndarray:
    """Draw exactly ``n`` indices, holding prevalence fixed when ``stratify``.

    The control that makes the extent effect identifiable, per DECISIONS.md C6.
    Without it a falling curve is equally well explained by sample size, and the
    figure means nothing.

    Raises when the pool cannot supply ``n``. Quietly returning a smaller sample
    would put back exactly the confound this function exists to remove, and it
    would do it silently, which is worse.
    """
    labels = np.asarray(labels).astype(int)
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if n > labels.size:
        raise SampleTooSmall(
            f"asked for {n:,} cells from a pool of {labels.size:,}")

    if not stratify:
        return np.sort(rng.choice(labels.size, size=n, replace=False))

    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    target = float(labels.mean() if prevalence is None else prevalence)
    n_pos = int(round(n * target))
    n_neg = n - n_pos
    if n_pos > positives.size or n_neg > negatives.size:
        raise SampleTooSmall(
            f"asked for {n_pos:,} positives and {n_neg:,} negatives from a pool "
            f"of {positives.size:,} and {negatives.size:,}")

    picked = np.concatenate([
        rng.choice(positives, size=n_pos, replace=False),
        rng.choice(negatives, size=n_neg, replace=False),
    ])
    picked.sort()
    return picked
