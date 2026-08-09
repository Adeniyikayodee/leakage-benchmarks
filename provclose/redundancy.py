"""The redundancy estimator.

    delta_1 = M(S) - M(S \\ L)          remove one identified shortcut
    delta_C = M(S) - M(S \\ C(L))       remove its provenance closure
    R       = 1 - delta_1 / delta_C

R near 1 means single-leak removal recovered almost none of the drop that
closing the whole pathway recovers. That is the regime where a repair leaves
the metric unmoved and the analyst reads the stability as an all-clear.

SCOPE CONDITION (DECISIONS.md C4). All three quantities are defined for
FEATURE-SIDE interventions only: interventions that drop columns from S and
leave the estimand untouched. A LABEL-SIDE intervention changes the label
definition or the evaluation population, so the two metrics are computed on
two different tasks and differencing them is a category error. This module
raises rather than returning a number, because returning one would make the
error invisible, and the paper's own subject is errors that stay invisible.

``assess`` takes the evaluation protocol as a callable rather than assuming
one, so the same assessment runs on a synthetic grid, on a basin, or on the
tabular toy example in the package README.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

import numpy as np

__all__ = [
    "InterventionSide",
    "LabelSideIntervention",
    "RedundancyResult",
    "DEFAULT_DELTA_C_FLOOR",
    "delta_one",
    "delta_closure",
    "redundancy_ratio",
    "seed_sd",
    "assess",
]

DEFAULT_DELTA_C_FLOOR = 0.05
"""Below this, the benchmark has no shortcut worth auditing and R is undefined.

Mirrors `redundancy.delta_c_floor` in the frozen config/synth.yaml. Phase 2
reads the frozen value rather than this constant; the constant exists so the
module is usable standalone, which the package README's toy example needs.
"""


class InterventionSide(str, Enum):
    """Which side of the problem an intervention touches."""

    FEATURE = "feature"  # drops columns from S; estimand unchanged
    LABEL = "label"  # changes labels or evaluation population; estimand changes


class LabelSideIntervention(ValueError):
    """Raised when a difference of metrics is requested across a label-side change.

    Not a warning. A metric before and after a label-side repair describes two
    different tasks, and no amount of care in the differencing makes them
    comparable. Report the two task metrics separately.
    """


@dataclass(frozen=True)
class RedundancyResult:
    """Everything the paper reports for one configuration.

    ``ratio`` is None when ``delta_closure`` sits at or below the floor.
    ``reason`` says why, so a table of NA values still explains itself.
    """

    delta_one: float
    delta_closure: float
    ratio: float | None
    sd_seed: float
    n_seeds: int
    floor: float = DEFAULT_DELTA_C_FLOOR
    side: InterventionSide = InterventionSide.FEATURE
    reason: str = ""
    per_seed: tuple[float, ...] = field(default=())
    per_seed_delta_one: tuple[float, ...] = field(default=())
    per_seed_delta_closure: tuple[float, ...] = field(default=())
    closure: tuple[str, ...] = field(default=())
    identified_leaks: tuple[str, ...] = field(default=())

    def as_row(self) -> dict:
        """One flat record, for the output CSV. NA where R is undefined."""
        return {
            "delta_one": round(self.delta_one, 6),
            "delta_closure": round(self.delta_closure, 6),
            "R": "NA" if self.ratio is None else round(self.ratio, 6),
            "sd_seed": round(self.sd_seed, 6),
            "n_seeds": self.n_seeds,
            "delta_c_floor": self.floor,
            "intervention_side": self.side.value,
            "below_noise_floor": bool(self.below_noise_floor),
            "n_closure": len(self.closure),
            "n_identified": len(self.identified_leaks),
            "reason": self.reason,
        }

    @property
    def defined(self) -> bool:
        return self.ratio is not None

    @property
    def below_noise_floor(self) -> bool:
        """Whether delta_1 is indistinguishable from zero at the paper's test.

        The claim printed in the manuscript is ``delta_1 < 0.5 * sd_seed``.
        It is a property of the measurement, so it lives with the measurement.
        """
        return abs(self.delta_one) < 0.5 * self.sd_seed


def redundancy_ratio(
    delta_one_value: float,
    delta_closure_value: float,
    *,
    side: InterventionSide | str = InterventionSide.FEATURE,
    floor: float = DEFAULT_DELTA_C_FLOOR,
) -> float | None:
    """R = 1 - delta_1 / delta_C, or None when delta_C is at or below the floor.

    Raises ``LabelSideIntervention`` for a label-side intervention. See the
    module docstring; this is the scope condition, not a nicety.
    """
    side = InterventionSide(side)
    if side is InterventionSide.LABEL:
        raise LabelSideIntervention(
            "R is defined for feature-side interventions only. This "
            "intervention changes the label definition or the evaluation "
            "population, so the two metrics describe different tasks and "
            "their difference has no interpretation. Report both task "
            "metrics separately. See DECISIONS.md C4."
        )

    for name, value in (("delta_1", delta_one_value), ("delta_C", delta_closure_value)):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
        if math.isnan(value):
            raise ValueError(f"{name} is NaN")

    if delta_closure_value <= floor:
        return None
    return 1.0 - (delta_one_value / delta_closure_value)


def seed_sd(values: Sequence[float]) -> float:
    """Standard deviation of a metric across the seed sweep.

    The noise floor of PLAN.md section 3, Q6. Population standard deviation,
    over at least two values; anything less is not a floor and raises.
    """
    n = len(values)
    if n < 2:
        raise ValueError(f"seed sd needs at least 2 values, got {n}")
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / n)


def _remove(features: Sequence[str], removed) -> tuple[str, ...]:
    removed = set(removed)
    kept = tuple(f for f in features if f not in removed)
    if not kept:
        raise ValueError("removing the closure would leave no features at all")
    return kept


def delta_one(score, features: Sequence[str], leaks: Sequence[str], seed_index: int = 0) -> float:
    """M(S) - M(S \\ L). Feature-side removal of the identified shortcuts."""
    features = tuple(features)
    return score(features, seed_index) - score(_remove(features, leaks), seed_index)


def delta_closure(score, features: Sequence[str], closure, seed_index: int = 0) -> float:
    """M(S) - M(S \\ C(L)). Feature-side removal of the provenance closure."""
    features = tuple(features)
    return score(features, seed_index) - score(_remove(features, closure), seed_index)


def assess(
    score,
    features: Sequence[str],
    dag,
    leaks: Sequence[str],
    *,
    seed_indices: Sequence[int],
    floor: float = DEFAULT_DELTA_C_FLOOR,
    side: InterventionSide | str = InterventionSide.FEATURE,
) -> RedundancyResult:
    """Run both interventions across the seed sweep and report the lot.

    ``score(feature_names, seed_index) -> float`` is the evaluation protocol,
    passed in rather than assumed, so the same assessment works on a synthetic
    grid, a basin, or the tabular toy example in the README.

    The noise floor is the spread of the full model's metric across seeds. That
    is the quantity the paper's claim is stated against, so it is the one
    reported, and it is computed from the same runs rather than from a separate
    pass that might not share their conditions.
    """
    side = InterventionSide(side)
    if side is InterventionSide.LABEL:
        raise LabelSideIntervention(
            "R is defined for feature-side interventions only. See DECISIONS.md C4."
        )

    features = tuple(features)
    closure = tuple(sorted(dag.closure(leaks)))
    if not closure:
        raise ValueError(f"the closure of {list(leaks)} is empty; check the declared DAG")

    # When the closure is exactly the identified leaks, delta_C is delta_1 by
    # definition and evaluating it again is duplicate work. This is the whole
    # phi = 0 regime, so it is worth skipping rather than paying for twice.
    same = set(closure) == set(leaks)

    full, ones, closures = [], [], []
    for i in seed_indices:
        m_all = score(features, i)
        full.append(m_all)
        drop_one = m_all - score(_remove(features, leaks), i)
        ones.append(drop_one)
        closures.append(drop_one if same
                        else m_all - score(_remove(features, closure), i))

    mean_one = float(np.mean(ones))
    mean_closure = float(np.mean(closures))
    sd = seed_sd(full) if len(full) > 1 else 0.0
    ratio = redundancy_ratio(mean_one, mean_closure, side=side, floor=floor)

    reason = ""
    if ratio is None:
        reason = (f"delta_C = {mean_closure:.4f} is at or below the floor of "
                  f"{floor}; a benchmark with no shortcut has no repair to assess")

    return RedundancyResult(
        delta_one=mean_one,
        delta_closure=mean_closure,
        ratio=ratio,
        sd_seed=sd,
        n_seeds=len(full),
        floor=floor,
        side=side,
        reason=reason,
        per_seed=tuple(full),
        per_seed_delta_one=tuple(ones),
        per_seed_delta_closure=tuple(closures),
        closure=closure,
        identified_leaks=tuple(leaks),
    )
