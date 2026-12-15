"""Ceremonial counties of the UK, as a geography the maps can use.

Great Britain: the ceremonial counties file that comes with OS Boundary-Line (England's ceremonial counties such as
Cumbria and Greater Manchester, Wales's preserved counties, Scotland's lieutenancy areas); the City of London is
merged into Greater London. Northern Ireland: the six counties (OSNI 50K boundaries). Both OGL, saved by hand into
data/1_raw/ons_boundaries/ (see config/sources.yaml). They are combined into
data/1_extract/ons_boundaries/ceremonial_counties.parquet (cty_code, cty_name, geometry), and postcodes get their
county (cty_code) from their coordinates when a map asks for it.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

FILE = "ons_boundaries/ceremonial_counties.parquet"
GB = "os_ceremonial_counties/Boundary-line-ceremonial-counties_region.shp"
NI = "osni_counties/ni_counties.geojson"
CODE, NAME = "cty_code", "cty_name"


def ceremonial_counties(data_dir: Path):
    """GeoDataFrame (British National Grid) of the counties, rebuilt when the saved files change; None if missing."""
    import geopandas as gpd
    import pandas as pd
    raw = data_dir / "1_raw" / "ons_boundaries"
    out = data_dir / "1_extract" / FILE
    srcs = [p for p in (raw / GB, raw / NI) if p.exists()]
    if not (raw / GB).exists():
        log.warning("counties: %s missing - see config/sources.yaml (ceremonial_counties)", GB)
        return None
    if out.exists() and out.stat().st_mtime >= max(p.stat().st_mtime for p in srcs):
        return gpd.read_parquet(out)
    c = gpd.read_file(raw / GB).to_crs(27700).rename(columns={"NAME": NAME})
    c[NAME] = c[NAME].replace({"City and County of the City of London": "Greater London", "Tyne & Wear": "Tyne and Wear"})
    c = c.dissolve(by=NAME, as_index=False)
    parts = [c.assign(**{CODE: "C-" + c[NAME]})]
    if (raw / NI).exists():
        n = gpd.read_file(raw / NI).to_crs(27700)
        n[NAME] = n["CountyName"].str.title()
        parts.append(n.assign(**{CODE: "N-" + n[NAME]}))
    g = gpd.GeoDataFrame(pd.concat([p[[CODE, NAME, "geometry"]] for p in parts], ignore_index=True), crs=27700)
    out.parent.mkdir(parents=True, exist_ok=True)
    g.to_parquet(out)
    log.info("counties: %d ceremonial counties written to %s", len(g), FILE)
    return g


def county_of(data_dir: Path, easting, northing) -> np.ndarray | None:
    """County code of each point (object array, None where there is none); points just off the coast take the
    nearest county within 2 km."""
    import geopandas as gpd
    g = ceremonial_counties(data_dir)
    if g is None:
        return None
    e, n = np.asarray(easting, "f8"), np.asarray(northing, "f8")
    ok = np.isfinite(e) & np.isfinite(n)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(e[ok], n[ok]), crs=27700)
    hit = gpd.sjoin(pts, g[[CODE, "geometry"]], how="left", predicate="within")
    hit = hit[~hit.index.duplicated()]
    codes = hit[CODE].reindex(pts.index).to_numpy(object)
    miss = np.array([c is None or c != c for c in codes])
    if miss.any():
        near = gpd.sjoin_nearest(pts[miss], g[[CODE, "geometry"]], how="left", max_distance=2000)
        near = near[~near.index.duplicated()]
        codes[miss] = near[CODE].reindex(pts.index[miss]).to_numpy(object)
    out = np.full(len(e), None, dtype=object)
    out[ok] = [None if c != c else c for c in codes]
    log.info("counties: %s of %s postcodes placed in a county", f"{sum(c is not None for c in out):,}", f"{len(e):,}")
    return out
