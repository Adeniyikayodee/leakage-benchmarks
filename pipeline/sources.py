"""Public, unauthenticated raster sources, read as cloud-optimised GeoTIFFs.

Three global products, all served as COGs or tiled GeoTIFFs over plain HTTPS
with no key and no account:

    Copernicus DEM GLO-30   one-degree tiles
    ESA WorldCover v200     three-degree tiles
    JRC Global Surface Water ten-degree tiles

Nothing is downloaded whole. Each read is a windowed, reprojected extract
through GDAL's virtual filesystem, so a basin costs the bytes its own window
covers rather than the bytes its tiles happen to contain.

Tile naming is verified against the live endpoints by
tests/test_sources.py rather than trusted from documentation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["copernicus_dem_url", "worldcover_url", "gsw_url", "tiles_for_bounds",
           "read_window", "SourceUnavailable", "GSW_LAYERS"]

COPERNICUS_ROOT = "https://copernicus-dem-30m.s3.amazonaws.com"
WORLDCOVER_ROOT = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
GSW_ROOT = "https://storage.googleapis.com/global-surface-water/downloads2021"
GSW_LAYERS = ("occurrence", "seasonality", "recurrence")


class SourceUnavailable(RuntimeError):
    """Raised when a tile that should exist cannot be read."""


def _floor_to(value: float, step: int) -> int:
    return int(math.floor(value / step) * step)


def copernicus_dem_url(lat: float, lon: float) -> str:
    """One-degree DEM tile containing a point. Tiles key on the SW corner."""
    la, lo = _floor_to(lat, 1), _floor_to(lon, 1)
    name = (f"Copernicus_DSM_COG_10_"
            f"{'N' if la >= 0 else 'S'}{abs(la):02d}_00_"
            f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM")
    return f"{COPERNICUS_ROOT}/{name}/{name}.tif"


def worldcover_url(lat: float, lon: float) -> str:
    """Three-degree land-cover tile containing a point, keyed on the SW corner."""
    la, lo = _floor_to(lat, 3), _floor_to(lon, 3)
    return (f"{WORLDCOVER_ROOT}/ESA_WorldCover_10m_2021_v200_"
            f"{'N' if la >= 0 else 'S'}{abs(la):02d}"
            f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_Map.tif")


def gsw_url(lat: float, lon: float, layer: str = "occurrence") -> str:
    """Ten-degree surface-water tile. Keyed on the west edge and the NORTH edge.

    The latitude in the name is the top of the tile, not the bottom, which is
    the opposite convention to the other two products and the easiest thing
    here to get quietly wrong.
    """
    if layer not in GSW_LAYERS:
        raise ValueError(f"unknown GSW layer {layer!r}; expected one of {GSW_LAYERS}")
    lo = _floor_to(lon, 10)
    la = _floor_to(lat, 10) + 10  # north edge
    return (f"{GSW_ROOT}/{layer}/{layer}_"
            f"{abs(lo)}{'E' if lo >= 0 else 'W'}_"
            f"{abs(la)}{'N' if la >= 0 else 'S'}v1_4_2021.tif")


def tiles_for_bounds(bounds: tuple[float, float, float, float], kind: str,
                     layer: str = "occurrence") -> list[str]:
    """Every tile URL covering a geographic bounding box, deduplicated and sorted."""
    west, south, east, north = bounds
    step = {"dem": 1, "landcover": 3, "water": 10}[kind]
    builder = {"dem": copernicus_dem_url,
               "landcover": worldcover_url,
               "water": lambda la, lo: gsw_url(la, lo, layer)}[kind]

    urls = set()
    lat = _floor_to(south, step)
    while lat <= north:
        lon = _floor_to(west, step)
        while lon <= east:
            urls.add(builder(lat + step / 2.0, lon + step / 2.0))
            lon += step
        lat += step
    return sorted(urls)


@dataclass(frozen=True)
class Raster:
    data: np.ndarray
    transform: object
    crs: str
    nodata: float | None


def read_window(urls: list[str], window, *, resampling: str = "bilinear",
                fill: float | None = None) -> Raster:
    """Mosaic the given tiles and reproject into the basin window.

    Reads happen through GDAL's ``/vsicurl`` handler, so only the blocks
    overlapping the window travel over the network.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    from rasterio.transform import from_origin

    if not urls:
        raise SourceUnavailable("no tiles cover this window")

    minx, miny, maxx, maxy = window.bounds_utm
    rows, cols = window.shape
    dst_crs = f"EPSG:{window.epsg}"
    dst_transform = from_origin(minx, maxy, window.resolution_m, window.resolution_m)
    out = np.full((rows, cols), np.nan, dtype="float32")

    method = getattr(Resampling, resampling)
    read_any = False
    missing: list[str] = []
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2"):
        for url in urls:
            try:
                src = rasterio.open(f"/vsicurl/{url}")
            except Exception:
                # Tiles are not published where there is no land, so a window
                # over a coast legitimately asks for tiles that do not exist.
                # That is a gap in coverage, which the caller measures and the
                # selection rule excludes on, not a failure. Only a window with
                # no readable tile at all is an error.
                missing.append(url)
                continue
            with src:
                patch = np.full((rows, cols), np.nan, dtype="float32")
                reproject(
                    source=rasterio.band(src, 1),
                    destination=patch,
                    src_transform=src.transform, src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=dst_transform, dst_crs=dst_crs,
                    dst_nodata=np.nan,
                    resampling=method,
                )
                read_any = True
                np.copyto(out, patch, where=np.isfinite(patch))

    if not read_any:
        raise SourceUnavailable(
            f"none of {len(urls)} tile(s) could be read; missing {len(missing)}")
    if fill is not None:
        out = np.where(np.isfinite(out), out, fill)
    return Raster(data=out, transform=dst_transform, crs=dst_crs, nodata=np.nan)
