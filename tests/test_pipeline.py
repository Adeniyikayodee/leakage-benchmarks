"""The real-data pipeline: tile addressing, projection, and routing.

Everything here runs offline except the tests marked ``network``, which are
skipped unless RUN_NETWORK_TESTS=1. The tile-naming conventions were verified
against the live endpoints once, in both hemispheres and both longitude signs,
and the strings that verification produced are frozen here as expectations. A
convention that changes upstream should fail loudly rather than return an
unhelpful window of nothing.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from pipeline.hydrology import (OCEAN_ELEVATION, drainage_density,
                                initiation_cells_for_density, route)
from pipeline.projection import (max_linear_distortion, utm_epsg, utm_zone,
                                 window_for, zones_spanned)
from pipeline.sources import copernicus_dem_url, gsw_url, tiles_for_bounds, worldcover_url

def network(fn):
    """Tag as a network test AND skip it unless explicitly enabled.

    Both, not either. The skipif alone leaves `-m network` selecting nothing,
    which quietly reports success for a suite that never ran.
    """
    fn = pytest.mark.network(fn)
    return pytest.mark.skipif(
        os.environ.get("RUN_NETWORK_TESTS") != "1",
        reason="set RUN_NETWORK_TESTS=1 to hit the public endpoints")(fn)


# -- tile addressing ------------------------------------------------------

def test_dem_tiles_key_on_the_south_west_corner():
    assert copernicus_dem_url(9.3, 6.2).endswith(
        "Copernicus_DSM_COG_10_N09_00_E006_00_DEM.tif")
    assert copernicus_dem_url(-3.5, -60.2).endswith(
        "Copernicus_DSM_COG_10_S04_00_W061_00_DEM.tif")


def test_landcover_tiles_snap_to_three_degrees():
    assert worldcover_url(9.3, 6.2).endswith("N09E006_Map.tif")
    assert worldcover_url(23.8, 90.4).endswith("N21E090_Map.tif")
    assert worldcover_url(-3.5, -60.2).endswith("S06W063_Map.tif")


def test_water_tiles_key_on_the_north_edge_not_the_south():
    """The one convention here that is the opposite of the other two."""
    assert gsw_url(9.3, 6.2).endswith("occurrence_0E_10Nv1_4_2021.tif")
    assert gsw_url(23.8, 90.4).endswith("occurrence_90E_30Nv1_4_2021.tif")
    assert gsw_url(-3.5, -60.2).endswith("occurrence_70W_0Nv1_4_2021.tif")


def test_an_unknown_water_layer_raises():
    with pytest.raises(ValueError, match="unknown GSW layer"):
        gsw_url(9.3, 6.2, "transience")


def test_a_bbox_spanning_a_tile_edge_returns_every_tile():
    # 5.5-6.5E by 8.5-9.5N straddles a 1 degree edge in both axes, and also a
    # 3 degree edge in both: 5.5E is in the E003 tile and 6.5E in E006, 8.5N is
    # in N06 and 9.5N in N09.
    bounds = (5.5, 8.5, 6.5, 9.5)
    assert len(tiles_for_bounds(bounds, "dem")) == 4
    assert len(tiles_for_bounds(bounds, "landcover")) == 4
    assert len(tiles_for_bounds(bounds, "water")) == 1
    # And a box inside a single tile of each product asks for one of each.
    inside = (6.1, 9.1, 6.4, 9.4)
    assert all(len(tiles_for_bounds(inside, k)) == 1
               for k in ("dem", "landcover", "water"))


# -- projection -----------------------------------------------------------

def test_utm_zone_and_hemisphere():
    assert utm_epsg(6.2, 9.3) == 32632
    assert utm_epsg(-60.2, -3.5) == 32720  # Manaus, zone 20 south
    assert utm_epsg(90.4, 23.8) == 32646
    assert utm_zone(-180.0) == 1 and utm_zone(180.0) == 60


def test_out_of_range_coordinates_raise():
    with pytest.raises(ValueError):
        utm_epsg(200.0, 0.0)
    with pytest.raises(ValueError):
        utm_epsg(0.0, 100.0)


def test_zones_spanned_counts_the_edges():
    assert zones_spanned(5.9, 6.1) == 2
    assert zones_spanned(6.1, 11.9) == 1


def test_distortion_grows_away_from_the_central_meridian():
    near = max_linear_distortion(6.0, 5.5, 6.5, 9.0)
    far = max_linear_distortion(6.0, 3.0, 9.0, 9.0)
    assert far > near
    assert far < 0.01  # three degrees off centre stays under one percent


def test_the_window_is_the_basin_dilated_by_the_buffer():
    shapely = pytest.importorskip("shapely.geometry")
    geom = shapely.box(6.0, 9.0, 6.2, 9.2)
    spec = window_for(geom, 42, buffer_km=6.0, resolution_m=30.0)
    minx, miny, maxx, maxy = spec.bounds_utm
    assert spec.hybas_id == 42 and spec.epsg == 32632
    assert (maxx - minx) % 30.0 == 0 and (maxy - miny) % 30.0 == 0
    # roughly 22 km of basin plus 6 km of buffer on each side
    assert 33_000 < (maxx - minx) < 37_000
    assert spec.shape[0] > 1000 and spec.area_km2 > 1000


# -- hydrology ------------------------------------------------------------

def test_drainage_density_counts_channel_length_per_area():
    drainage = np.zeros((100, 100), dtype=bool)
    drainage[50, :] = True  # one row of channel across a 3 km by 3 km window
    # 100 cells * 30 m = 3 km of channel in 9 km2
    assert drainage_density(drainage, 30.0) == pytest.approx(3.0 / 9.0, rel=1e-6)


def test_an_empty_mask_raises_rather_than_dividing_by_zero():
    with pytest.raises(ValueError, match="empty area mask"):
        drainage_density(np.ones((4, 4), bool), 30.0, np.zeros((4, 4), bool))


def test_the_initiation_solve_hits_the_declared_density():
    rng = np.random.default_rng(0)
    flowacc = np.exp(rng.normal(4.0, 2.0, size=(300, 300)))
    threshold, density = initiation_cells_for_density(flowacc, 30.0, 1.0)
    assert threshold >= 1
    assert density == pytest.approx(1.0, rel=0.05)


def test_raising_the_threshold_lowers_the_density():
    rng = np.random.default_rng(1)
    flowacc = np.exp(rng.normal(4.0, 2.0, size=(200, 200)))
    dense = drainage_density(flowacc >= 10, 30.0)
    sparse = drainage_density(flowacc >= 1000, 30.0)
    assert dense > sparse


def test_a_negative_target_density_raises():
    with pytest.raises(ValueError):
        initiation_cells_for_density(np.ones((5, 5)), 30.0, -1.0)


def _tilted_surface(n=120, nodata_cols=0):
    rows, cols = np.indices((n, n))
    rng = np.random.default_rng(3)
    dem = 200.0 - rows * 0.4 + rng.normal(0.0, 1.5, size=(n, n))
    if nodata_cols:
        dem[:, -nodata_cols:] = np.nan
    return dem


def test_routing_a_real_style_window():
    r = route(_tilted_surface(), cell_size_m=30.0, target_density=1.0)
    assert r.valid.all()
    assert np.nanmin(r.hand) >= 0.0
    assert r.realised_density_km_per_km2 == pytest.approx(1.0, rel=0.1)
    assert 0.0 <= r.depression_fraction < 0.5


def test_nodata_is_routed_as_sea_and_masked_out_of_results():
    """Ocean must be an outlet, not a wall, and must not count as dry land."""
    r = route(_tilted_surface(nodata_cols=20), cell_size_m=30.0, target_density=1.0)
    assert not r.valid[:, -1].any()
    assert np.isnan(r.hand[:, -1]).all()
    assert r.drainage[:, -1].all()
    assert np.isfinite(r.hand[r.valid]).all()


def test_a_window_with_no_elevation_raises():
    with pytest.raises(ValueError, match="no valid elevation"):
        route(np.full((10, 10), np.nan), cell_size_m=30.0, target_density=1.0)


def test_the_ocean_sentinel_sits_below_any_real_terrain():
    assert OCEAN_ELEVATION < -1000.0


# -- against the live endpoints -------------------------------------------

@network
def test_a_known_confluence_has_permanent_water():
    """Guards the water read, which is where every real label comes from.

    The Niger and Benue meet at Lokoja. If this window comes back dry, the
    tile addressing or the resampling is wrong, and every label downstream of
    it would be wrong quietly.
    """
    shapely = pytest.importorskip("shapely.geometry")
    from pipeline.basin import load_basin

    bw = load_basin(shapely.box(6.68, 7.75, 6.82, 7.87), 0,
                    buffer_km=0.0, resolution_m=30.0)
    pool = bw.label_pool()
    assert pool.mean() > 0.99
    assert np.mean(bw.occurrence[pool] >= 75) > 0.01
    assert np.nanmax(bw.occurrence) > 90


@network
def test_a_real_window_routes_and_drains():
    shapely = pytest.importorskip("shapely.geometry")
    from pipeline.basin import load_basin

    bw = load_basin(shapely.box(6.05, 9.15, 6.35, 9.45), 0,
                    buffer_km=6.0, resolution_m=30.0)
    assert bw.coverage("dem") > 0.99
    r = route(bw.dem, cell_size_m=30.0, target_density=1.0,
              basin_mask=bw.basin_mask)
    assert r.depression_fraction < 0.20
    assert r.realised_density_km_per_km2 == pytest.approx(1.0, rel=0.1)


# -- stratification helpers -----------------------------------------------

def test_wet_season_concentration_spans_uniform_to_fully_seasonal():
    """The declared threshold of 0.6 only means something on this scale."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "scripts"))
    from stratify_candidates import wet_season_concentration

    uniform = np.full(12, 100.0)
    assert wet_season_concentration(uniform) == pytest.approx(0.5)

    seasonal = np.array([0.0] * 6 + [100.0] * 6)
    assert wet_season_concentration(seasonal) == pytest.approx(1.0)

    # The window is CONSECUTIVE and wraps the year end, so a December-to-May
    # wet season must score the same as a June-to-November one.
    wraps = np.array([100.0] * 3 + [0.0] * 6 + [100.0] * 3)
    assert wet_season_concentration(wraps) == pytest.approx(1.0)

    assert np.isnan(wet_season_concentration(np.zeros(12)))


def test_koppen_codes_map_to_the_five_groups():
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "scripts"))
    from stratify_candidates import KOPPEN_GROUP

    assert len(KOPPEN_GROUP) == 30
    assert set(KOPPEN_GROUP.values()) == {"A", "B", "C", "D", "E"}
    assert KOPPEN_GROUP[3] == "A"    # Aw, tropical savanna
    assert KOPPEN_GROUP[4] == "B"    # BWh, hot desert
    assert KOPPEN_GROUP[14] == "C"   # Cfa
    assert KOPPEN_GROUP[27] == "D"   # Dfc
    assert KOPPEN_GROUP[30] == "E"   # EF
