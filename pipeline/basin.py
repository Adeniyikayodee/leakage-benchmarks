"""Assemble one basin window from the public sources.

Elevation, land cover and surface-water occurrence, all read windowed over
HTTPS, all reprojected onto the same grid, in the UTM zone of the basin
centroid at the declared resolution.

Nothing here is copied from earlier work. The algorithms are published and the
inputs are public; see PLAN.md Phase 4 and DECISIONS.md C1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .projection import WindowSpec, window_for
from .sources import read_window, tiles_for_bounds

__all__ = ["BasinWindow", "load_basin"]

# ESA WorldCover classes whose definition is derived from observed surface
# water. They are the land-cover analogue of a label-derived predictor, and any
# model whose labels come from surface-water observation must declare them as
# such in its provenance graph rather than treat them as terrain.
WATER_DERIVED_LANDCOVER = (80, 90)


@dataclass(frozen=True)
class BasinWindow:
    """One basin, on one grid, with the provenance of each layer recorded."""

    spec: WindowSpec
    dem: np.ndarray
    landcover: np.ndarray
    occurrence: np.ndarray
    basin_mask: np.ndarray
    sources: dict[str, list[str]]

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.dem)

    def coverage(self, layer: str) -> float:
        """Fraction of the window where the layer was actually observed.

        Meaningful only because no layer is filled. A filled layer reports
        full coverage by construction and tells you nothing.
        """
        array = getattr(self, layer)
        return float(np.isfinite(array).mean())

    def label_pool(self) -> np.ndarray:
        """Cells eligible to carry a label: elevation and water both observed."""
        return np.isfinite(self.dem) & np.isfinite(self.occurrence)

    def summary(self) -> dict:
        return {
            "hybas_id": self.spec.hybas_id,
            "epsg": self.spec.epsg,
            "rows": self.spec.shape[0],
            "cols": self.spec.shape[1],
            "window_area_km2": round(self.spec.area_km2, 1),
            "basin_cells": int(np.count_nonzero(self.basin_mask)),
            "zones_spanned": self.spec.zones_spanned,
            "max_linear_distortion": round(self.spec.max_linear_distortion, 6),
            "dem_coverage": round(self.coverage("dem"), 5),
            "occurrence_coverage": round(self.coverage("occurrence"), 5),
            "n_dem_tiles": len(self.sources["dem"]),
            "n_landcover_tiles": len(self.sources["landcover"]),
            "n_water_tiles": len(self.sources["water"]),
        }


def load_basin(geometry, hybas_id: int, *, buffer_km: float,
               resolution_m: float) -> BasinWindow:
    """Fetch and align every layer for one basin geometry in EPSG:4326."""
    import geopandas as gpd
    from rasterio.features import rasterize

    spec = window_for(geometry, hybas_id, buffer_km=buffer_km,
                      resolution_m=resolution_m)
    bounds = spec.bounds_geographic

    urls = {kind: tiles_for_bounds(bounds, kind)
            for kind in ("dem", "landcover", "water")}

    # Elevation is continuous, so bilinear. Land cover is categorical, so
    # nearest: averaging class codes would invent classes that do not exist.
    #
    # Surface-water occurrence is also read nearest, and is NOT filled. Two
    # reasons, both found by checking a window against the Niger-Benue
    # confluence, where the answer is known.
    #
    # Bilinear smears the percentage across the channel edge, and the label
    # thresholds are applied to these values directly, so an interpolated cell
    # would be assigned a class it was never observed to have.
    #
    # Filling unmapped cells with zero was worse. It silently recodes "not
    # observed" as "never water", which manufactures negatives out of missing
    # data, in exactly the layer the labels come from. Unmapped stays NaN and
    # is excluded from the label pool.
    dem = read_window(urls["dem"], spec, resampling="bilinear")
    landcover = read_window(urls["landcover"], spec, resampling="nearest")
    occurrence = read_window(urls["water"], spec, resampling="nearest")

    projected = gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs(epsg=spec.epsg)
    basin_mask = rasterize(
        [(projected.iloc[0], 1)], out_shape=spec.shape,
        transform=dem.transform, fill=0, dtype="uint8").astype(bool)

    return BasinWindow(
        spec=spec, dem=dem.data, landcover=landcover.data,
        occurrence=occurrence.data, basin_mask=basin_mask, sources=urls,
    )
