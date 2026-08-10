"""Projection and windowing for a basin.

PLAN.md Phase 4 requires the UTM zone to come from the basin centroid rather
than being hardcoded, and config/basins.yaml requires that a basin spanning
more than its centroid's zone is never silently reprojected: the distortion is
computed and recorded instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["utm_epsg", "utm_zone", "zones_spanned", "max_linear_distortion",
           "WindowSpec", "window_for"]


def utm_zone(longitude: float) -> int:
    """UTM zone number for a longitude in degrees."""
    if not -180.0 <= longitude <= 180.0:
        raise ValueError(f"longitude out of range: {longitude}")
    return min(60, int((longitude + 180.0) / 6.0) + 1)


def utm_epsg(longitude: float, latitude: float) -> int:
    """EPSG code of the UTM zone containing a point.

    Northern zones are 326xx and southern 327xx. The hemisphere comes from the
    centroid latitude, so a basin straddling the equator is projected in the
    hemisphere its centre of mass sits in, and the choice is recorded.
    """
    if not -90.0 <= latitude <= 90.0:
        raise ValueError(f"latitude out of range: {latitude}")
    zone = utm_zone(longitude)
    return (32600 if latitude >= 0 else 32700) + zone


def zones_spanned(west: float, east: float) -> int:
    """How many UTM zones a longitude range crosses."""
    if east < west:
        raise ValueError("east is west of west; antimeridian windows are excluded")
    return utm_zone(east) - utm_zone(west) + 1


def max_linear_distortion(centre_lon: float, west: float, east: float,
                          latitude: float) -> float:
    """Worst-case linear scale error across the window, as a fraction.

    The transverse Mercator point scale factor is approximately
    ``k = k0 (1 + t^2 / 2)`` with ``t = cos(lat) * dlon`` in radians, and
    ``k0 = 0.9996`` for UTM. Reporting this is what makes projecting a wide
    basin in one zone an explicit, measured decision rather than an accident.
    """
    k0 = 0.9996
    worst = 0.0
    for edge in (west, east):
        t = math.cos(math.radians(latitude)) * math.radians(edge - centre_lon)
        worst = max(worst, abs(k0 * (1.0 + t * t / 2.0) - 1.0))
    return worst


@dataclass(frozen=True)
class WindowSpec:
    """The projected analysis window for one basin."""

    hybas_id: int
    epsg: int
    resolution_m: float
    buffer_km: float
    bounds_utm: tuple[float, float, float, float]  # minx, miny, maxx, maxy
    bounds_geographic: tuple[float, float, float, float]
    centroid_geographic: tuple[float, float]
    zones_spanned: int
    max_linear_distortion: float

    @property
    def shape(self) -> tuple[int, int]:
        minx, miny, maxx, maxy = self.bounds_utm
        return (int(round((maxy - miny) / self.resolution_m)),
                int(round((maxx - minx) / self.resolution_m)))

    @property
    def area_km2(self) -> float:
        rows, cols = self.shape
        return rows * cols * self.resolution_m ** 2 / 1e6


def window_for(geometry, hybas_id: int, *, buffer_km: float,
               resolution_m: float) -> WindowSpec:
    """Build the projected window for a basin geometry in EPSG:4326.

    The window is the basin dilated by the declared buffer. Routing runs on the
    dilated window because a drainage network does not stop at a polygon
    boundary, and truncating it there puts edge artefacts into every downstream
    quantity. Statistics are masked back to the basin afterwards.
    """
    import geopandas as gpd
    from shapely.geometry import box

    west, south, east, north = geometry.bounds
    if east < west:
        raise ValueError("window crosses the antimeridian; excluded by the rule")

    centroid = geometry.centroid
    epsg = utm_epsg(centroid.x, centroid.y)

    projected = gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs(epsg=epsg)
    buffered = projected.buffer(buffer_km * 1000.0).iloc[0]

    minx, miny, maxx, maxy = buffered.bounds
    minx = math.floor(minx / resolution_m) * resolution_m
    miny = math.floor(miny / resolution_m) * resolution_m
    maxx = math.ceil(maxx / resolution_m) * resolution_m
    maxy = math.ceil(maxy / resolution_m) * resolution_m

    geographic = gpd.GeoSeries([box(minx, miny, maxx, maxy)],
                               crs=f"EPSG:{epsg}").to_crs(epsg=4326).iloc[0].bounds

    return WindowSpec(
        hybas_id=int(hybas_id),
        epsg=epsg,
        resolution_m=float(resolution_m),
        buffer_km=float(buffer_km),
        bounds_utm=(minx, miny, maxx, maxy),
        bounds_geographic=tuple(float(v) for v in geographic),
        centroid_geographic=(float(centroid.x), float(centroid.y)),
        zones_spanned=zones_spanned(geographic[0], geographic[2]),
        max_linear_distortion=max_linear_distortion(
            centroid.x, geographic[0], geographic[2], centroid.y),
    )
