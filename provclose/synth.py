"""The synthetic generator, against the frozen specification.

Everything this module does is declared in ``config/synth.yaml``, which was
committed alone as the repository's root commit, before any code existed that
could read it. That commit is the answer to "you tuned the generator until it
produced your result": at the moment the parameter grid was fixed there was
nothing to tune it against.

Three feature groups, per PLAN.md Phase 2.

PHYSICAL. Five terrain descriptors, each mixed with noise to a declared
signal-to-noise ratio. Genuine causal information about where water sits, and
weak, which is what a defensible model has to work with.

PROVENANCE-LEAKING. The label is a threshold on the sum of m latent factors,
which are the equal-power spatial bands of the HAND field. Each leak feature is
a noisy observation of the sum of a subset of those factors. Observing every
factor determines the label exactly; observing a subset carries part of it.

    phi controls how far the subsets overlap. At phi = 1 every leak feature
    watches the same factors, so they are interchangeable and removing one
    recovers nothing. At phi = 0 the subsets are pushed as far apart as m and
    the subset size allow, each feature carries information the others do not,
    and removing one is informative.

That is what keeps S1 from being a tautology, and it is not wired into the
estimator. It comes out of the closure: two leak features land in the same
closure exactly when their subsets intersect, so the closure shrinks as phi
falls, and R falls with it.

SUPPORT COLLAPSE. Absolute elevation. Over one window it is close to a lookup
for the label, because the window does not contain the counterexamples. The
extent ladder adds windows, each with its own regional base elevation, and the
spread of those base elevations grows as the domain's linear size to the power
of the declared Hurst exponent, which is what fractional Brownian relief does.
Cell size stays at the declared thirty metres at every rung, so extent is never
confounded with resolution. That is the same control DECISIONS.md C6 required
for R1, applied here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

from . import _seeds
from ._terrain import Terrain, build_terrain
from .dag import NodeKind, ProvenanceDAG

__all__ = ["SynthSpec", "SynthDataset", "default_spec_path", "generate",
           "as_float_list", "equal_power_bands", "leak_subsets", "build_dag"]

_TERRAIN_CACHE: dict[tuple, Terrain] = {}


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


# --------------------------------------------------------------------------
# latent factors
# --------------------------------------------------------------------------

def equal_power_bands(field: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """Split a field into ``m`` spatial bands of equal power that sum back to it.

    Radial bands in the Fourier plane, with edges placed so each band carries a
    equal share of the field's total power. Equal shares matter: on a fBm field
    the low wavenumbers hold nearly all the variance, so bands of equal width
    would make one factor decisive and the rest ornamental, and the subset
    mechanism would measure whether a subset happened to contain that one.

    The band-to-factor assignment is permuted per seed, so factor identity is
    not systematically tied to spatial scale across the sweep.
    """
    if m < 1:
        raise ValueError(f"m must be at least 1, got {m}")
    n_rows, n_cols = field.shape
    spectrum = np.fft.fft2(field)

    ky = np.fft.fftfreq(n_rows)[:, None]
    kx = np.fft.fftfreq(n_cols)[None, :]
    radius = np.hypot(np.broadcast_to(kx, field.shape), np.broadcast_to(ky, field.shape))

    order = np.argsort(radius.ravel(), kind="stable")
    power = (np.abs(spectrum) ** 2).ravel()[order]
    cumulative = np.cumsum(power)
    if cumulative[-1] <= 0:
        raise ValueError("field has no power to split")
    targets = np.linspace(0.0, cumulative[-1], m + 1)[1:-1]
    cuts = np.searchsorted(cumulative, targets)

    band_of_sorted = np.searchsorted(cuts, np.arange(radius.size), side="right")
    band = np.empty(radius.size, dtype=np.int64)
    band[order] = band_of_sorted

    permutation = rng.permutation(m)
    components = np.empty((m, n_rows, n_cols), dtype=float)
    for j in range(m):
        mask = (band == permutation[j]).reshape(field.shape)
        components[j] = np.fft.ifft2(spectrum * mask).real
    return components


def leak_subsets(
    k: int, subset_size: int, m: int, phi: float, rng: np.random.Generator
) -> tuple[frozenset[int], ...]:
    """Assign each leak feature the latent factors it observes.

    Two reference assignments, interpolated by ``phi``. The shared assignment
    gives every feature the same anchor subset. The spread assignment gives the
    first feature the anchor and draws every other feature from the complement
    of the anchor, cycling through it.

    The asymmetry is deliberate and it is what R measures. R is defined against
    an identified leak, and the question is whether THAT leak is redundant. At
    phi = 0 the identified leak watches factors no other feature watches, its
    closure is itself alone, and removing it recovers the whole of the closure's
    effect, so R is zero. At phi = 1 every feature watches the same factors, the
    closure is all of them, and removing one recovers nothing, so R is one.

    A symmetric round robin will not do this. With m = 8 factors and subsets of
    size 3, at most two features can be pairwise disjoint, so from k = 3 upward
    a round robin forces the identified leak to share with somebody and R sticks
    near one at every phi. Isolating the identified leak instead is achievable
    at any k, because the other k - 1 features only need m - s factors between
    them and may overlap each other freely.

    The realised mean pairwise overlap is measured and carried on the dataset
    rather than assumed to equal phi.
    """
    if not 0.0 <= phi <= 1.0:
        raise ValueError(f"phi must lie in [0, 1], got {phi}")
    if subset_size > m:
        raise ValueError(f"subset size {subset_size} exceeds {m} latent factors")

    anchor = list(range(subset_size))
    complement = [j for j in range(m) if j not in anchor]
    subsets = []
    for i in range(k):
        if i == 0 or not complement:
            spread = list(anchor)
        elif len(complement) >= subset_size:
            spread = [complement[((i - 1) * subset_size + t) % len(complement)]
                      for t in range(subset_size)]
        else:
            spread = (complement + anchor)[:subset_size]
        chosen: list[int] = []
        for t in range(subset_size):
            candidate = anchor[t] if rng.random() < phi else spread[t]
            if candidate in chosen:
                candidate = spread[t]
            if candidate in chosen:
                remaining = [j for j in range(m) if j not in chosen]
                candidate = int(rng.choice(remaining))
            chosen.append(candidate)
        subsets.append(frozenset(chosen))
    return tuple(subsets)


def mean_pairwise_overlap(subsets: tuple[frozenset[int], ...]) -> float:
    """Mean Jaccard overlap across leak-feature subsets. The realised phi."""
    if len(subsets) < 2:
        return float("nan")
    values = []
    for i in range(len(subsets)):
        for j in range(i + 1, len(subsets)):
            union = subsets[i] | subsets[j]
            values.append(len(subsets[i] & subsets[j]) / len(union) if union else 0.0)
    return float(np.mean(values))


# --------------------------------------------------------------------------
# the declared provenance graph
# --------------------------------------------------------------------------

DESCRIPTORS = ("slope", "curvature", "twi", "dist_channel", "logacc")


def build_dag(n_latent: int, subsets: tuple[frozenset[int], ...],
              n_physical: int) -> ProvenanceDAG:
    """The generator's own derivation graph, declared exactly as it was built."""
    dag = ProvenanceDAG()
    dag.add_node("z", NodeKind.SOURCE, "terrain elevation")
    dag.add_node("hand", NodeKind.DERIVED, "height above nearest drainage")
    for j in range(n_latent):
        dag.add_node(f"u{j}", NodeKind.DERIVED, "equal-power band of hand")
    dag.add_node("y", NodeKind.LABEL, "hand below the threshold")
    for name in DESCRIPTORS:
        dag.add_node(name, NodeKind.DERIVED, "terrain descriptor")
    for i in range(n_physical):
        dag.add_node(f"phys{i}", NodeKind.FEATURE, "descriptor plus noise")
    for i in range(len(subsets)):
        dag.add_node(f"leak{i}", NodeKind.FEATURE, "noisy sum of a latent subset")
    dag.add_node("elevation", NodeKind.FEATURE, "absolute elevation")

    dag.add_edge("z", "hand")
    for j in range(n_latent):
        dag.add_edge("hand", f"u{j}")
        dag.add_edge(f"u{j}", "y")
    for name in DESCRIPTORS:
        dag.add_edge("z", name)
    for i in range(n_physical):
        dag.add_edge(DESCRIPTORS[i % len(DESCRIPTORS)], f"phys{i}")
    for i, subset in enumerate(subsets):
        for j in sorted(subset):
            dag.add_edge(f"u{j}", f"leak{i}")
    dag.add_edge("z", "elevation")

    dag.validate()
    return dag


# --------------------------------------------------------------------------
# spec
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SynthSpec:
    """A parsed and validated ``config/synth.yaml``."""

    raw: dict

    @classmethod
    def load(cls, path: str | Path | None = None) -> "SynthSpec":
        import yaml

        p = Path(path) if path is not None else default_spec_path()
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        if raw.get("schema_version") != 1:
            raise ValueError(f"{p}: unsupported schema_version")
        if not raw.get("frozen"):
            raise ValueError(f"{p}: the generator specification is not marked frozen")
        for key in ("terrain", "label", "features", "evaluation", "redundancy", "gate_1"):
            if key not in raw:
                raise ValueError(f"{p}: missing required section {key!r}")
        return cls(raw=raw)

    # -- accessors --------------------------------------------------------

    @property
    def grid_shape(self) -> tuple[int, int]:
        grid = self.raw["terrain"]["grid"]
        return int(grid["n_rows"]), int(grid["n_cols"])

    @property
    def cell_size_m(self) -> float:
        return float(self.raw["terrain"]["grid"]["cell_size_m"])

    @property
    def base_extent_km2(self) -> float:
        rows, cols = self.grid_shape
        return (rows * self.cell_size_m) * (cols * self.cell_size_m) / 1e6

    @property
    def n_latent(self) -> int:
        return int(self.raw["label"]["n_latent_factors"])

    @property
    def subset_size(self) -> int:
        return int(self.raw["features"]["leaking"]["subset_size"])

    @property
    def extents_km2(self) -> list[float]:
        return as_float_list(self.raw["features"]["support_collapse"]["extent_km2"],
                             where="features.support_collapse.extent_km2")

    def configurations(self) -> Iterator[dict]:
        """Every (hurst, gradient, k, sigma, phi) point of the declared grid."""
        terrain = self.raw["terrain"]
        leaking = self.raw["features"]["leaking"]
        for hurst in terrain["hurst"]:
            for gradient in terrain["channel"]["gradient_m_per_km"]:
                for k in leaking["k"]:
                    for sigma in leaking["sigma"]:
                        for phi in leaking["phi"]:
                            yield {"hurst": float(hurst),
                                   "gradient_m_per_km": float(gradient),
                                   "k": int(k), "sigma": float(sigma), "phi": float(phi)}


# --------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SynthDataset:
    """One generated configuration."""

    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    coords: np.ndarray
    leak_subsets: tuple[frozenset[int], ...]
    dag: ProvenanceDAG
    k: int
    sigma: float
    phi: float
    realised_overlap: float
    prevalence: float
    extent_km2: float
    cell_size_m: float
    relief_scale: float
    relief_to_fall: float
    n_windows: int

    def leaks(self) -> tuple[str, ...]:
        return tuple(f"leak{i}" for i in range(self.k))

    def column(self, name: str) -> np.ndarray:
        return self.X[:, self.feature_names.index(name)]

    def subset(self, names: "list[str] | tuple[str, ...]") -> np.ndarray:
        idx = [self.feature_names.index(n) for n in names]
        return self.X[:, idx]


def _standardise(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    sd = a.std()
    return (a - a.mean()) / sd if sd > 0 else a - a.mean()


def _terrain_for(spec: SynthSpec, hurst: float, gradient: float,
                 seed_index: int, n_rows: int, n_cols: int) -> Terrain:
    key = (n_rows, n_cols, hurst, gradient, seed_index)
    if key not in _TERRAIN_CACHE:
        cfg = _seeds.load()
        _TERRAIN_CACHE[key] = build_terrain(
            n_rows=n_rows, n_cols=n_cols, hurst=hurst,
            gradient_m_per_km=gradient,
            initiation_threshold_cells=int(
                spec.raw["terrain"]["channel"]["initiation_threshold_cells"]),
            cell_size_m=spec.cell_size_m,
            hand_threshold_m=float(spec.raw["label"]["threshold_m"]),
            prevalence_target=float(spec.raw["label"]["prevalence_target"]),
            rng=cfg.rng("synth.terrain", seed_index),
        )
    return _TERRAIN_CACHE[key]


def generate(
    spec: SynthSpec,
    *,
    k: int,
    sigma: float,
    phi: float,
    seed_index: int = 0,
    hurst: float | None = None,
    gradient_m_per_km: float | None = None,
    extent_km2: float | None = None,
    n_cells: int = 20_000,
    grid_shape: tuple[int, int] | None = None,
) -> SynthDataset:
    """Generate one configuration. Every draw is seeded from config/seeds.yaml."""
    cfg = _seeds.load()
    n_rows, n_cols = grid_shape or spec.grid_shape
    hurst = float(hurst if hurst is not None else spec.raw["terrain"]["hurst"][1])
    gradient = float(gradient_m_per_km if gradient_m_per_km is not None
                     else spec.raw["terrain"]["channel"]["gradient_m_per_km"][1])
    extent_km2 = float(extent_km2 if extent_km2 is not None else spec.base_extent_km2)

    terrain = _terrain_for(spec, hurst, gradient, seed_index, n_rows, n_cols)
    threshold = float(spec.raw["label"]["threshold_m"])
    prevalence_target = float(spec.raw["label"]["prevalence_target"])

    hand = terrain.hand
    label = (hand < threshold).ravel().astype(int)

    # Latent factors: equal-power bands of HAND, summing back to it exactly.
    m = spec.n_latent
    components = equal_power_bands(hand, m, cfg.rng("synth.latent", seed_index))

    subsets = leak_subsets(k, spec.subset_size, m, phi,
                           cfg.rng("synth.subsets", seed_index))

    # Windows. Extent enters as the number of drainage systems in view and the
    # spread of their base elevations, never as a change of cell size.
    base_extent = (n_rows * terrain.cell_size_m) * (n_cols * terrain.cell_size_m) / 1e6
    n_windows = max(1, int(round(extent_km2 / base_extent)))
    length_ratio = float(np.sqrt(extent_km2 / base_extent))
    regional_sd = float(terrain.z.std()) * (length_ratio ** hurst)

    # Sample, stratified to the declared prevalence.
    draw_rng = cfg.rng("sample.label_pool", seed_index)
    positives = np.flatnonzero(label == 1)
    negatives = np.flatnonzero(label == 0)
    n_pos = int(round(n_cells * prevalence_target))
    n_neg = n_cells - n_pos
    if n_pos > positives.size or n_neg > negatives.size:
        scale = min(positives.size / max(n_pos, 1), negatives.size / max(n_neg, 1))
        n_pos, n_neg = int(n_pos * scale), int(n_neg * scale)
    picked = np.concatenate([
        draw_rng.choice(positives, size=n_pos, replace=False),
        draw_rng.choice(negatives, size=n_neg, replace=False),
    ])
    picked.sort()

    window_rng = cfg.rng("sample.extent", seed_index)
    window_of = window_rng.integers(0, n_windows, size=picked.size)
    regional_offset = (window_rng.normal(0.0, regional_sd, size=n_windows)[window_of]
                       if n_windows > 1 else np.zeros(picked.size))

    y = label[picked]
    coords = terrain.coordinates()[picked]
    if n_windows > 1:
        # Windows are laid out on a square lattice so blocked CV sees them as
        # separate places rather than as one window scored many times.
        side = int(np.ceil(np.sqrt(n_windows)))
        span = n_rows * terrain.cell_size_m
        coords = coords + np.column_stack([
            (window_of % side) * span, (window_of // side) * span])

    # -- features ---------------------------------------------------------
    names: list[str] = []
    columns: list[np.ndarray] = []

    physical = spec.raw["features"]["physical"]
    n_physical = int(physical["n_features"])
    snr = float(physical["signal_to_noise"][0])
    noise_rng = cfg.rng("synth.physical", seed_index)
    for i in range(n_physical):
        descriptor = getattr(terrain, DESCRIPTORS[i % len(DESCRIPTORS)]).ravel()[picked]
        signal = _standardise(descriptor)
        columns.append(snr * signal
                       + np.sqrt(max(1.0 - snr ** 2, 0.0)) * noise_rng.normal(size=len(picked)))
        names.append(f"phys{i}")

    leak_rng = cfg.rng("synth.noise", seed_index)
    flat_components = components.reshape(m, -1)[:, picked]
    for i, subset in enumerate(subsets):
        signal = _standardise(flat_components[sorted(subset)].sum(axis=0))
        columns.append(signal + sigma * leak_rng.normal(size=len(picked)))
        names.append(f"leak{i}")

    columns.append(terrain.z.ravel()[picked] + regional_offset)
    names.append("elevation")

    trend_fall = gradient * (n_rows * terrain.cell_size_m / 1000.0)
    return SynthDataset(
        X=np.column_stack(columns),
        y=y,
        feature_names=tuple(names),
        coords=coords,
        leak_subsets=subsets,
        dag=build_dag(m, subsets, n_physical),
        k=k, sigma=sigma, phi=phi,
        realised_overlap=mean_pairwise_overlap(subsets),
        prevalence=float(y.mean()),
        extent_km2=extent_km2,
        cell_size_m=terrain.cell_size_m,
        relief_scale=terrain.relief_scale,
        relief_to_fall=float(np.ptp(terrain.z) / trend_fall) if trend_fall > 0 else float("inf"),
        n_windows=n_windows,
    )
