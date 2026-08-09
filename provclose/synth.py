"""The synthetic generator, against the frozen specification.

Everything this module does is declared in ``config/synth.yaml``, which was
committed alone as the repository's root commit, before any code existed that
could read it. That commit is the answer to "you tuned the generator until it
produced your result": at the moment the parameter grid was fixed there was
nothing to tune it against.

Three feature groups, per PLAN.md Phase 2:

* physical, genuine causal descriptors with weak but real signal;
* leaking, k noisy observations of the latent factors that generate y;
* support-collapse, absolute elevation over a domain of bounded extent.

phi is the parameter that keeps S1 from being a tautology. Each leak feature
observes a random subset of the m latent factors, and phi controls how far
those subsets overlap. At phi = 1 the features are interchangeable and
removing one recovers nothing. At phi = 0 each carries information the others
do not, and single-leak removal is informative. R against phi is a result.

Phase 1 is the skeleton. ``SynthSpec.load`` arrives in Phase 2 alongside the
generator, so that nothing reads the frozen file before there is a generator
to read it for.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["SynthSpec", "SynthDataset", "default_spec_path", "generate", "as_float_list"]


def default_spec_path() -> Path:
    return Path(__file__).resolve().parent.parent / "config" / "synth.yaml"


def as_float_list(values, *, where: str) -> list[float]:
    """Read a YAML sequence as floats, tolerating unsigned exponent notation.

    PyYAML implements YAML 1.1, whose float pattern requires a sign in the
    exponent. ``1.0e6`` therefore loads as the string ``'1.0e6'`` while
    ``1.0e+6`` loads as a number. The extent ladder in config/synth.yaml is
    written the first way.

    The frozen specification is NOT amended for this. Its root commit is the
    paper's evidence that the parameter grid predates the code, and rewriting
    it to satisfy a parser quirk would spend that evidence for nothing: the
    declared values are unambiguous and unchanged. The quirk is absorbed here,
    in one place, strictly. Anything that is not exactly a number raises.
    """
    out = []
    for i, v in enumerate(values):
        if isinstance(v, bool):
            raise TypeError(f"{where}[{i}]: expected a number, got a boolean")
        if isinstance(v, (int, float)):
            out.append(float(v))
            continue
        if isinstance(v, str):
            try:
                out.append(float(v.strip()))
                continue
            except ValueError:
                pass
        raise TypeError(f"{where}[{i}]: expected a number, got {v!r}")
    return out


@dataclass(frozen=True)
class SynthDataset:
    """One generated configuration.

    ``leak_subsets`` records which latent factors each leak feature observed.
    It is carried through to the output so the realised overlap can be checked
    against the requested phi rather than assumed.
    """

    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    groups: np.ndarray
    coords: np.ndarray
    latent: np.ndarray
    leak_subsets: tuple[frozenset[int], ...]
    k: int
    sigma: float
    phi: float
    prevalence: float


@dataclass(frozen=True)
class SynthSpec:
    """A parsed and validated ``config/synth.yaml``."""

    raw: dict

    @classmethod
    def load(cls, path: str | Path | None = None) -> "SynthSpec":
        raise NotImplementedError("Phase 2")

    def configurations(self):
        """Yield every (hurst, gradient, k, sigma, phi) point of the grid."""
        raise NotImplementedError("Phase 2")


def generate(
    spec: SynthSpec,
    *,
    k: int,
    sigma: float,
    phi: float,
    seed_index: int = 0,
) -> SynthDataset:
    """Generate one configuration. Every draw is seeded from config/seeds.yaml."""
    raise NotImplementedError("Phase 2")
