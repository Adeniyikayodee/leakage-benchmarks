"""Guard the routing functions against being optimised into different answers.

``provclose._terrain.fill_depressions`` produced the committed S1 and S2
tables. If it ever returns something different, those tables stop being
reproducible from this repository and the paper's own reproducibility claim
fails, which would be an embarrassing way for a paper about auditability to
come apart.

So the reference implementation is frozen here, in full, and the live one is
required to match it bit for bit. It is deliberately the naive version: slow,
obvious, and easy to check by eye against Barnes, Lehman and Mulla (2014).
Anyone making the fast path faster has to keep this passing.
"""

from __future__ import annotations

import heapq

import numpy as np
import pytest

from provclose import _terrain as terrain

NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
EPS = 1e-6


def fill_depressions_reference(z: np.ndarray) -> np.ndarray:
    """Priority flood with an epsilon gradient, written the obvious way.

    Frozen. Do not optimise this one; it exists to catch optimisations of the
    other one.
    """
    n_rows, n_cols = z.shape
    filled = np.empty_like(z, dtype=float)
    closed = np.zeros(z.shape, dtype=bool)
    heap: list[tuple[float, int, int]] = []

    border = [(r, c) for r in (0, n_rows - 1) for c in range(n_cols)]
    border += [(r, c) for c in (0, n_cols - 1) for r in range(1, n_rows - 1)]
    for r, c in border:
        filled[r, c] = z[r, c]
        closed[r, c] = True
        heap.append((float(z[r, c]), r, c))
    heapq.heapify(heap)

    while heap:
        elevation, r, c = heapq.heappop(heap)
        for dr, dc in NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n_rows and 0 <= nc < n_cols and not closed[nr, nc]:
                closed[nr, nc] = True
                raised = max(float(z[nr, nc]), elevation + EPS)
                filled[nr, nc] = raised
                heapq.heappush(heap, (raised, nr, nc))
    return filled


def _surface(seed: int, n: int, hurst: float, gradient: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (terrain.fractional_brownian_surface(n, n, hurst, rng) * 40.0
            + terrain.longitudinal_trend(n, n, gradient, 30.0))


@pytest.mark.parametrize("seed,n,hurst", [(0, 48, 0.5), (1, 96, 0.7), (2, 61, 0.9)])
def test_the_fast_fill_matches_the_reference_bit_for_bit(seed, n, hurst):
    z = _surface(seed, n, hurst)
    assert np.array_equal(fill_depressions_reference(z), terrain.fill_depressions(z))


def test_it_matches_on_a_non_square_window():
    """Real basin windows are almost never square."""
    rng = np.random.default_rng(5)
    z = rng.normal(size=(53, 89)) * 10.0
    assert np.array_equal(fill_depressions_reference(z), terrain.fill_depressions(z))


def test_it_matches_across_a_flat_plateau():
    """Flats are where the epsilon gradient does its work, so tie-breaking
    order is observable in the output rather than hidden."""
    z = np.zeros((40, 70))
    z[10:30, 20:50] = -5.0
    assert np.array_equal(fill_depressions_reference(z), terrain.fill_depressions(z))


def test_it_matches_when_every_cell_is_identical():
    z = np.full((30, 30), 7.5)
    assert np.array_equal(fill_depressions_reference(z), terrain.fill_depressions(z))


def test_it_matches_with_a_deep_isolated_pit():
    z = np.ones((40, 40)) * 100.0
    z[20, 20] = -900.0
    assert np.array_equal(fill_depressions_reference(z), terrain.fill_depressions(z))


def test_filling_never_lowers_the_surface():
    z = _surface(3, 64, 0.6)
    assert (terrain.fill_depressions(z) >= z - 1e-12).all()


def test_the_border_is_left_at_its_own_elevation():
    """Border cells are the outlets. Raising one would dam the whole window."""
    z = _surface(4, 40, 0.7)
    filled = terrain.fill_depressions(z)
    for edge in (filled[0], filled[-1], filled[:, 0], filled[:, -1]):
        pass
    assert np.array_equal(filled[0], z[0])
    assert np.array_equal(filled[-1], z[-1])
    assert np.array_equal(filled[:, 0], z[:, 0])
    assert np.array_equal(filled[:, -1], z[:, -1])
