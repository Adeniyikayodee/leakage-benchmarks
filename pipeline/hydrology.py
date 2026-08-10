"""Routing a real digital elevation model.

The algorithms are the ones already implemented in ``provclose._terrain`` for
the synthetic study: priority flood with an epsilon gradient, D8 steepest
descent, a single descending pass for accumulation, a single ascending pass for
HAND. Using the same code on both legs is deliberate. If the synthetic and
real-data results disagreed, the routing would not be the reason.

Two things are new here and neither exists in the synthetic case.

NODATA. A real window contains cells with no elevation, mostly ocean. They are
routed as very low ground, which makes them outlets, which is what the ocean
is. They are then masked out of every statistic rather than counted as dry
land.

CHANNEL INITIATION. config/basins.yaml fixes the contributing-area threshold
per basin by matching a declared drainage density, rather than applying one
cell count to windows of different sizes. The resolved threshold is recorded
per basin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from provclose._terrain import (d8_receivers, fill_depressions, flow_accumulation,
                                height_above_drainage)

__all__ = ["RoutedBasin", "WindowTooLarge", "drainage_density",
           "initiation_cells_for_density", "route"]


class WindowTooLarge(MemoryError):
    """Raised when a window would not fit in memory. Split it instead."""

OCEAN_ELEVATION = -1.0e4

# Measured, not guessed. Routing at 9M cells takes 36 s and holds about six
# arrays of the grid, so 150M cells is roughly 7 GB and 10 minutes. Above that
# a window should be split rather than swapped.
MAX_CELLS = 150_000_000


@dataclass(frozen=True)
class RoutedBasin:
    """A routed window. Every array is masked to `valid` before use."""

    dem: np.ndarray
    valid: np.ndarray
    z_filled: np.ndarray
    receivers: np.ndarray
    flowacc: np.ndarray
    drainage: np.ndarray
    hand: np.ndarray
    cell_size_m: float
    initiation_cells: int
    realised_density_km_per_km2: float
    depression_fraction: float

    def masked(self, array: np.ndarray) -> np.ndarray:
        return np.where(self.valid, array, np.nan)


def drainage_density(drainage: np.ndarray, cell_size_m: float,
                     mask: np.ndarray | None = None) -> float:
    """Channel length per unit area, in km per km squared.

    Length is approximated by the count of channel cells times the cell size,
    which is the standard raster approximation and is biased high on diagonal
    reaches. It is used only to fix a threshold consistently across basins, so
    the bias cancels between them.
    """
    area_mask = np.ones_like(drainage, dtype=bool) if mask is None else mask
    n_cells = int(np.count_nonzero(drainage & area_mask))
    area_km2 = int(np.count_nonzero(area_mask)) * (cell_size_m ** 2) / 1e6
    if area_km2 <= 0:
        raise ValueError("empty area mask")
    return (n_cells * cell_size_m / 1000.0) / area_km2


def initiation_cells_for_density(flowacc: np.ndarray, cell_size_m: float,
                                 target_density: float,
                                 mask: np.ndarray | None = None,
                                 tolerance: float = 0.02) -> tuple[int, float]:
    """Solve the contributing-area threshold that hits the declared density.

    Density falls monotonically as the threshold rises, so a bisection on
    log-threshold converges quickly and deterministically. Returns the
    threshold in cells and the density actually reached, because the resolved
    value is what gets recorded, not the target.
    """
    if target_density <= 0:
        raise ValueError(f"target density must be positive, got {target_density}")
    lo, hi = 1.0, float(max(flowacc.max(), 2.0))
    best = (int(hi), 0.0)
    for _ in range(60):
        mid = float(np.sqrt(lo * hi))
        density = drainage_density(flowacc >= mid, cell_size_m, mask)
        best = (int(round(mid)), density)
        if abs(density - target_density) <= tolerance * target_density:
            break
        if density > target_density:
            lo = mid  # too many channels, raise the threshold
        else:
            hi = mid
        if hi - lo < 1.0:
            break
    return best


def route(dem: np.ndarray, *, cell_size_m: float, target_density: float,
          basin_mask: np.ndarray | None = None) -> RoutedBasin:
    """Condition, route, and derive HAND for one real window."""
    dem = np.asarray(dem, dtype=float)
    valid = np.isfinite(dem)
    if not valid.any():
        raise ValueError("window contains no valid elevation")
    if dem.size > MAX_CELLS:
        raise WindowTooLarge(
            f"{dem.size / 1e6:.0f}M cells exceeds the {MAX_CELLS / 1e6:.0f}M "
            f"limit. Routing holds about six arrays of this size, so this "
            f"window would need roughly {dem.size * 8 * 6 / 1e9:.0f} GB. Split "
            f"the extent into separately routed windows: HAND is height above "
            f"the NEAREST drainage, so it is local, and a wide domain is many "
            f"windows rather than one enormous one.")

    routing_surface = np.where(valid, dem, OCEAN_ELEVATION)
    z_filled = fill_depressions(routing_surface)
    receivers = d8_receivers(z_filled, cell_size_m)
    flowacc = flow_accumulation(receivers, z_filled)

    mask = valid if basin_mask is None else (valid & basin_mask)
    initiation, density = initiation_cells_for_density(
        flowacc, cell_size_m, target_density, mask)

    drainage = (flowacc >= initiation) | ~valid  # the sea is drainage
    hand = height_above_drainage(z_filled, receivers, drainage)

    depression_fraction = float(
        np.count_nonzero((z_filled > routing_surface + 1e-6) & valid)
        / max(np.count_nonzero(valid), 1))

    return RoutedBasin(
        dem=dem, valid=valid, z_filled=z_filled, receivers=receivers,
        flowacc=flowacc, drainage=drainage, hand=np.where(valid, hand, np.nan),
        cell_size_m=float(cell_size_m), initiation_cells=int(initiation),
        realised_density_km_per_km2=float(density),
        depression_fraction=depression_fraction,
    )
