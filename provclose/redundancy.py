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

Phase 1 fixes the interfaces and implements the guard and the arithmetic.
The two model-fitting quantities arrive in Phase 2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

__all__ = [
    "InterventionSide",
    "LabelSideIntervention",
    "RedundancyResult",
    "DEFAULT_DELTA_C_FLOOR",
    "delta_one",
    "delta_closure",
    "redundancy_ratio",
    "seed_sd",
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


def delta_one(*args, **kwargs) -> float:
    """M(S) - M(S \\ L). Feature-side removal of one identified shortcut."""
    raise NotImplementedError("Phase 2")


def delta_closure(*args, **kwargs) -> float:
    """M(S) - M(S \\ C(L)). Feature-side removal of the provenance closure."""
    raise NotImplementedError("Phase 2")
