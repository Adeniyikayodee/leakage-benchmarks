"""provclose: provenance closure and redundancy diagnostics for benchmark audits.

Removing an identified leak tells you nothing when the shortcut has redundant
pathways. This package measures that: it takes a declared provenance DAG,
computes the closure of the identified leaks, and reports how much of the
closure's effect a single-leak repair actually recovers.

Public surface:

    ProvenanceDAG           declare the derivation graph, compute C(L)
    redundancy_ratio        R = 1 - delta_1 / delta_C, feature-side only
    LabelSideIntervention   raised when R is asked for across a change of estimand
    audit                   one call, full report
    seeds.load              the only sanctioned source of randomness

MIT licence. See README.md for a tabular toy example that needs no geospatial
data of any kind.
"""

from __future__ import annotations

from . import _determinism as determinism
from . import _seeds as seeds
from .audit import AuditReport, audit
from .dag import CyclicProvenance, Node, NodeKind, ProvenanceDAG, UndeclaredNode
from .extent import (ExtentPoint, ExtentSpec, SampleTooSmall, nested_extents,
                     subsample_constant_n, window_bounds)
from ._evaluate import Protocol, Score, evaluate, make_estimator, spatial_blocks
from .redundancy import (
    DEFAULT_DELTA_C_FLOOR,
    assess,
    InterventionSide,
    LabelSideIntervention,
    RedundancyResult,
    delta_closure,
    delta_one,
    redundancy_ratio,
    seed_sd,
)
from .synth import SynthDataset, SynthSpec, generate

__version__ = "0.1.0.dev0"

__all__ = [
    "__version__",
    "AuditReport",
    "CyclicProvenance",
    "DEFAULT_DELTA_C_FLOOR",
    "ExtentPoint",
    "Protocol",
    "SampleTooSmall",
    "Score",
    "ExtentSpec",
    "InterventionSide",
    "LabelSideIntervention",
    "Node",
    "NodeKind",
    "ProvenanceDAG",
    "RedundancyResult",
    "SynthDataset",
    "SynthSpec",
    "UndeclaredNode",
    "assess",
    "audit",
    "delta_closure",
    "delta_one",
    "determinism",
    "evaluate",
    "generate",
    "make_estimator",
    "nested_extents",
    "redundancy_ratio",
    "seed_sd",
    "seeds",
    "spatial_blocks",
    "subsample_constant_n",
    "window_bounds",
]
