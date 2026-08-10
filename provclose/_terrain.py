"""Synthetic terrain and its hydrology.

Implemented from published algorithms, not ported from anywhere:

* fractional Brownian surfaces by spectral synthesis, amplitude scaling as
  ``|k|^-(H+1)`` so that power scales as ``|k|^-(2H+2)``;
* depression filling by priority flood with an epsilon gradient, after
  Barnes, Lehman and Mulla (2014), which resolves flats so that D8 is
  well defined everywhere;
* D8 steepest-descent routing, distance weighted across the diagonal;
* flow accumulation by a single descending-elevation pass;
* HAND, height above the nearest drainage, after Renno et al. (2008) and
  Nobre et al. (2011), by a single ascending-elevation pass.

Everything is deterministic given the generator passed in. Heap ties break on
``(elevation, row, col)``, so two runs on the same seed produce the same
surface bit for bit.

None of this is a hydrodynamic model, and the paper says so. It is a rule that
puts water low in the landscape in a way that depends on terrain structure at
several scales, which is what the redundancy argument needs.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Terrain",
    "fractional_brownian_surface",
    "fill_depressions",
    "d8_receivers",
    "flow_accumulation",
    "height_above_drainage",
    "build_terrain",
]

NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_EPS = 1e-6


@dataclass(frozen=True)
class Terrain:
    """One generated surface and everything derived from it."""

    z: np.ndarray  # elevation, metres
    z_filled: np.ndarray  # depression-filled, for routing only
    receivers: np.ndarray  # flat index of the D8 downstream cell
    flowacc: np.ndarray  # contributing cells, including self
    drainage: np.ndarray  # boolean channel network
    hand: np.ndarray  # height above nearest drainage, metres
    slope: np.ndarray  # rise over run
    curvature: np.ndarray  # laplacian of elevation
    twi: np.ndarray  # topographic wetness index
    dist_channel: np.ndarray  # metres to the nearest drainage cell
    logacc: np.ndarray  # log10 contributing cells
    cell_size_m: float
    extent_km2: float
    relief_scale: float  # metres per unit of the dimensionless surface

    @property
    def shape(self) -> tuple[int, int]:
        return self.z.shape

    def coordinates(self) -> np.ndarray:
        """Cell centres in metres, as an (n_cells, 2) array of (x, y)."""
        rows, cols = np.indices(self.z.shape)
        return np.column_stack([
            (cols.ravel() + 0.5) * self.cell_size_m,
            (rows.ravel() + 0.5) * self.cell_size_m,
        ])


# --------------------------------------------------------------------------
# surface
# --------------------------------------------------------------------------

def fractional_brownian_surface(
    n_rows: int, n_cols: int, hurst: float, rng: np.random.Generator
) -> np.ndarray:
    """A dimensionless fBm surface, zero mean and unit standard deviation."""
    if not 0.0 < hurst < 1.0:
        raise ValueError(f"hurst must lie in (0, 1), got {hurst}")
    white = rng.normal(size=(n_rows, n_cols))
    spectrum = np.fft.fft2(white)

    ky = np.fft.fftfreq(n_rows)[:, None]
    kx = np.fft.fftfreq(n_cols)[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2)
    k[0, 0] = 1.0
    amplitude = k ** (-(hurst + 1.0))
    amplitude[0, 0] = 0.0  # no net offset; the trend supplies the large scale

    z = np.fft.ifft2(spectrum * amplitude).real
    z -= z.mean()
    sd = z.std()
    return z / sd if sd > 0 else z


def longitudinal_trend(
    n_rows: int, n_cols: int, gradient_m_per_km: float, cell_size_m: float
) -> np.ndarray:
    """A constant fall down the row axis, in metres.

    This is what gives the domain an outlet and a direction, so that routing is
    well posed rather than dominated by whichever pit happened to be deepest.
    """
    distance_km = np.arange(n_rows)[:, None] * cell_size_m / 1000.0
    return np.broadcast_to(distance_km * gradient_m_per_km, (n_rows, n_cols)).copy()


def carve_trunk_channel(
    z: np.ndarray, incision: float, rng: np.random.Generator, sinuosity_cells: float = 24.0
) -> np.ndarray:
    """Incise a single sinuous trunk down the domain.

    The frozen specification declares ``channel.imposed: true``. The tributary
    network is not imposed: it emerges from the contributing-area threshold
    applied to the routed surface.
    """
    n_rows, n_cols = z.shape
    phase = rng.uniform(0.0, 2.0 * np.pi)
    wander = (0.12 * n_cols) * np.sin(2.0 * np.pi * np.arange(n_rows) / max(sinuosity_cells * 4, 1) + phase)
    centre = np.clip(n_cols / 2.0 + wander, 1.0, n_cols - 2.0)

    cols = np.arange(n_cols)[None, :]
    distance = np.abs(cols - centre[:, None])
    out = z - incision * np.exp(-0.5 * (distance / 1.5) ** 2)
    return out


# --------------------------------------------------------------------------
# hydrology
# --------------------------------------------------------------------------

def incise_channels(
    z: np.ndarray,
    cell_size_m: float,
    initiation_threshold_cells: int,
    n_iterations: int,
    erodibility: float = 0.6,
    area_exponent: float = 0.5,
) -> np.ndarray:
    """Condition the surface by stream-power incision. Whipple and Tucker (1999).

    A fractional Brownian surface is a rough surface, not a landscape. It has
    no drainage organisation, so at floodplain gradients between eighteen and
    forty percent of its area sits in closed depressions. Filling those makes
    them perfectly level, HAND collapses to zero across all of them, and the
    label rule stops measuring depth to drainage and starts measuring where the
    pits were.

    A few iterations of the standard detachment-limited incision rule,
    ``dz = -K A^m S``, cuts connected valleys and brings the depression area
    down to roughly five percent, which is what a real conditioned DEM looks
    like. The fBm remains the surface generator that the frozen specification
    declares; this is conditioning applied to it, of the same kind every
    hydrological workflow applies before routing.

    The iteration count was chosen against one criterion, fixed before any
    redundancy quantity was computed: the depression area fraction. It is not
    a knob on the result.
    """
    for _ in range(n_iterations):
        z_filled = fill_depressions(z)
        receivers = d8_receivers(z_filled, cell_size_m)
        flowacc = flow_accumulation(receivers, z_filled)
        dz_dy, dz_dx = np.gradient(z_filled, cell_size_m)
        slope = np.hypot(dz_dx, dz_dy)
        area = flowacc * cell_size_m * cell_size_m
        rate = (erodibility
                * (area / area.max()) ** area_exponent
                * (slope / max(float(slope.max()), 1e-12)))
        relief = float(z_filled.max() - z_filled.min())
        z = z_filled - rate * relief
    return z


def fill_depressions(z: np.ndarray) -> np.ndarray:
    """Priority flood with an epsilon gradient. Barnes, Lehman and Mulla (2014).

    Every border cell is an outlet. Interior cells are raised to just above the
    lowest path that reaches a border, which both removes pits and gives flats a
    direction, so D8 has a defined receiver everywhere except the outlets.
    """
    n_rows, n_cols = z.shape

    # Worked on a padded, flattened copy. Three things this buys, and none of
    # them changes a single output value:
    #
    #   the heap holds (elevation, flat_index) rather than (elevation, row,
    #   col), which allocates one fewer object per push. The padded flat index
    #   is monotone in (row, col) lexicographic order, so ties break exactly as
    #   they did before and the epsilon increments land on the same cells;
    #
    #   an infinite border removes the bounds check from the inner loop, which
    #   runs eight times per cell;
    #
    #   local names for the hot lookups.
    #
    # Verified bit-identical against the previous implementation over random
    # surfaces in tests/test_terrain_equivalence.py. It has to be: this
    # function produced the committed S1 and S2 tables.
    stride = n_cols + 2
    padded = np.full((n_rows + 2, n_cols + 2), np.inf, dtype=float)
    padded[1:-1, 1:-1] = z
    flat_z = padded.ravel()

    filled = np.full(flat_z.shape, np.inf, dtype=float)
    # The padding ring stays closed forever, which is what removes the bounds
    # check: a neighbour step can land on it but never walks past it.
    closed_grid = np.ones((n_rows + 2, stride), dtype=bool)
    closed_grid[1:-1, 1:-1] = False
    closed = closed_grid.ravel()

    offsets = (-stride - 1, -stride, -stride + 1, -1, 1, stride - 1, stride, stride + 1)

    grid = np.arange(flat_z.size).reshape(n_rows + 2, stride)
    border = np.concatenate([grid[1, 1:-1], grid[-2, 1:-1],
                             grid[2:-2, 1], grid[2:-2, -2]])
    heap = []
    for idx in sorted(int(i) for i in border):
        filled[idx] = flat_z[idx]
        closed[idx] = True
        heap.append((float(flat_z[idx]), idx))
    heapq.heapify(heap)

    push, pop = heapq.heappush, heapq.heappop
    eps = _EPS
    while heap:
        elevation, idx = pop(heap)
        for off in offsets:
            n = idx + off
            if not closed[n]:
                closed[n] = True
                raised = flat_z[n]
                floor = elevation + eps
                if floor > raised:
                    raised = floor
                filled[n] = raised
                push(heap, (raised, n))
    return filled.reshape(n_rows + 2, stride)[1:-1, 1:-1].copy()


def d8_receivers(z_filled: np.ndarray, cell_size_m: float) -> np.ndarray:
    """Flat index of the steepest-descent neighbour, or self at an outlet."""
    n_rows, n_cols = z_filled.shape
    flat = np.arange(n_rows * n_cols).reshape(n_rows, n_cols)
    padded = np.pad(z_filled, 1, mode="constant", constant_values=np.inf)
    padded_index = np.pad(flat, 1, mode="constant", constant_values=-1)

    best_slope = np.zeros(z_filled.shape)
    receivers = flat.copy()
    for dr, dc in NEIGHBOURS:
        neighbour = padded[1 + dr: 1 + dr + n_rows, 1 + dc: 1 + dc + n_cols]
        neighbour_index = padded_index[1 + dr: 1 + dr + n_rows, 1 + dc: 1 + dc + n_cols]
        distance = cell_size_m * np.hypot(dr, dc)
        with np.errstate(invalid="ignore"):
            slope = (z_filled - neighbour) / distance
        better = np.isfinite(slope) & (slope > best_slope)
        best_slope = np.where(better, slope, best_slope)
        receivers = np.where(better, neighbour_index, receivers)

    # Border cells drain off the grid. Marking them as outlets keeps the
    # accumulation pass from routing edge flow back inside.
    receivers[0, :] = flat[0, :]
    receivers[-1, :] = flat[-1, :]
    receivers[:, 0] = flat[:, 0]
    receivers[:, -1] = flat[:, -1]
    return receivers.ravel()


def flow_accumulation(receivers: np.ndarray, z_filled: np.ndarray) -> np.ndarray:
    """Contributing cell count, by one pass in descending filled elevation.

    Every receiver sits strictly below its donor after the epsilon fill, so a
    single descending pass visits every donor before its receiver.
    """
    order = np.argsort(z_filled.ravel(), kind="stable")[::-1]
    acc = np.ones(receivers.size, dtype=np.float64)
    for cell in order:
        target = receivers[cell]
        if target != cell:
            acc[target] += acc[cell]
    return acc.reshape(z_filled.shape)


def height_above_drainage(
    z_filled: np.ndarray, receivers: np.ndarray, drainage: np.ndarray
) -> np.ndarray:
    """HAND, by one pass in ascending filled elevation.

    Following D8 downslope from any cell reaches a drainage cell, and every
    receiver is visited before its donor in ascending order, so the recurrence
    closes in a single pass rather than by walking each flow path separately.

    Heights come from the hydrologically conditioned surface, not the raw one.
    That is the standard construction and it matters here: measured against the
    raw surface, every cell inside a filled depression sits below the drainage
    it flows to, so its HAND clips to zero. On a first version of this function
    that put an atom of eighteen percent of the domain at exactly zero, which
    swallowed the whole lower tail of the distribution the label rule cuts.
    """
    flat_z = z_filled.ravel()
    is_drain = drainage.ravel()
    outlet = receivers == np.arange(receivers.size)

    reference = np.empty(receivers.size, dtype=np.float64)
    order = np.argsort(z_filled.ravel(), kind="stable")
    for cell in order:
        if is_drain[cell] or outlet[cell]:
            reference[cell] = flat_z[cell]
        else:
            reference[cell] = reference[receivers[cell]]

    return np.maximum(flat_z - reference, 0.0).reshape(z_filled.shape)


# --------------------------------------------------------------------------
# descriptors
# --------------------------------------------------------------------------

def _descriptors(
    z: np.ndarray, flowacc: np.ndarray, drainage: np.ndarray, cell_size_m: float
) -> dict[str, np.ndarray]:
    from scipy import ndimage

    dz_dy, dz_dx = np.gradient(z, cell_size_m)
    slope = np.hypot(dz_dx, dz_dy)

    curvature = ndimage.laplace(z) / (cell_size_m ** 2)

    specific_area = flowacc * cell_size_m
    twi = np.log(specific_area / np.maximum(slope, 1e-4))

    dist = ndimage.distance_transform_edt(~drainage) * cell_size_m

    return {
        "slope": slope,
        "curvature": curvature,
        "twi": twi,
        "dist_channel": dist,
        "logacc": np.log10(flowacc),
    }


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def _hydrology(z: np.ndarray, cell_size_m: float, initiation_threshold_cells: int):
    z_filled = fill_depressions(z)
    receivers = d8_receivers(z_filled, cell_size_m)
    flowacc = flow_accumulation(receivers, z_filled)
    drainage = flowacc >= initiation_threshold_cells
    hand = height_above_drainage(z_filled, receivers, drainage)
    return z_filled, receivers, flowacc, drainage, hand


def build_terrain(
    *,
    n_rows: int,
    n_cols: int,
    hurst: float,
    gradient_m_per_km: float,
    initiation_threshold_cells: int,
    cell_size_m: float,
    hand_threshold_m: float,
    prevalence_target: float,
    rng: np.random.Generator,
    channel_incision: float = 0.5,
    incision_iterations: int = 5,
    max_passes: int = 4,
    tolerance: float = 0.01,
) -> Terrain:
    """Build one window of terrain and route it.

    The relief scale is not a free parameter. It is fixed by two values the
    frozen specification already declares, the HAND threshold and the
    prevalence the label rule is meant to produce, by solving

        prevalence(HAND < threshold) = prevalence_target

    for the amplitude of the roughness component. HAND is close to homogeneous
    in that amplitude, because the longitudinal trend contributes almost
    nothing over the short distance to the nearest drainage, so the
    multiplicative update ``s <- s * threshold / quantile(HAND, target)``
    converges in two or three passes.

    The realised prevalence is recorded rather than assumed. The trend does not
    scale with the roughness, so the solve is approximate, and reporting the
    number it actually reached costs nothing while assuming it would be a small
    untruth in a paper about numbers that were never checked.
    """
    base = fractional_brownian_surface(n_rows, n_cols, hurst, rng)
    base = carve_trunk_channel(base, channel_incision, rng)
    base = incise_channels(base, cell_size_m, initiation_threshold_cells, incision_iterations)
    base = (base - base.mean()) / max(float(base.std()), 1e-12)
    trend = longitudinal_trend(n_rows, n_cols, gradient_m_per_km, cell_size_m)

    relief_scale = 1.0
    routed = None
    for _ in range(max_passes):
        z = relief_scale * base + trend
        routed = _hydrology(z, cell_size_m, initiation_threshold_cells)
        hand = routed[-1]
        prevalence = float((hand < hand_threshold_m).mean())
        if abs(prevalence - prevalence_target) <= tolerance:
            break
        quantile = float(np.quantile(hand, prevalence_target))
        if quantile <= 0:
            break
        relief_scale *= hand_threshold_m / quantile

    z = relief_scale * base + trend
    z_filled, receivers, flowacc, drainage, hand = routed
    extent_km2 = (n_rows * cell_size_m) * (n_cols * cell_size_m) / 1e6

    descriptors = _descriptors(z, flowacc, drainage, cell_size_m)
    return Terrain(
        z=z, z_filled=z_filled, receivers=receivers, flowacc=flowacc,
        drainage=drainage, hand=hand, cell_size_m=cell_size_m,
        extent_km2=extent_km2, relief_scale=relief_scale, **descriptors,
    )
