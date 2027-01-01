"""Area data for the county games: ceremonial counties (default) or councils.

Re-aggregates the game's r6 hexagon values to areas of England and Wales, so both
games share one set of numbers. Each hexagon is split between the areas it overlaps. Per-resident stats are weighted by residents (hexagon density
x area x overlap share); land stats (geology, crops, livestock) by land area.

Writes into <out>:
  areas.json   simplified boundaries (GeoJSON, WGS84) with names
  values.json  {"stats": [...meta...], "values": {stat_id: [one value per area]}}

Areas: "counties" = ceremonial counties of England and Wales's preserved counties (Cumbria, Greater Manchester,
Dyfed...), from the ceremonial counties file that comes with OS Boundary-Line (OGL v3), saved to
data/1_raw/ons_boundaries/os_ceremonial_counties/; the City of London is merged into Greater London and Scotland is
left out (the hexagons cover England and Wales). "councils" = local authorities (lad.parquet from step 1).

Usage: python hexgame/build_la.py <r6 data folder> <GeoData data folder> <out folder> [counties|councils]
"""
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

r6, data_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
cells = json.loads((r6 / "cells.json").read_text())["cells"]
meta = json.loads((r6 / "stats.json").read_text(encoding="utf-8"))["stats"]

LAND = {"limestone", "slate", "clay", "coal", "wheat", "sugar_beet", "cereals", "cattle", "sheep"}

KIND = sys.argv[4] if len(sys.argv) > 4 else "counties"
if KIND == "counties":
    lad = gpd.read_file(data_dir / "1_raw/ons_boundaries/os_ceremonial_counties/Boundary-line-ceremonial-counties_region.shp")
    lad = lad.to_crs(27700).rename(columns={"NAME": "lad26nm"})
    lad["lad26nm"] = lad["lad26nm"].replace({"City and County of the City of London": "Greater London", "Tyne & Wear": "Tyne and Wear"})
    lad = lad.dissolve(by="lad26nm", as_index=False)
    ew = gpd.read_parquet(data_dir / "1_extract/ons_boundaries/lad.parquet")
    ew = ew[ew["lad26cd"].str[0].isin(["E", "W"])].union_all()
    lad = lad[lad.geometry.intersection(ew).area / lad.area > 0.2]             # England and Wales only (Bristol is mostly estuary)
    lad["lad26cd"] = "C-" + lad["lad26nm"]
else:
    lad = gpd.read_parquet(data_dir / "1_extract/ons_boundaries/lad.parquet")
    lad = lad[lad["lad26cd"].str[0].isin(["E", "W"])]
lad = lad[["lad26cd", "lad26nm", "geometry"]].sort_values("lad26nm").reset_index(drop=True)

hexes = gpd.GeoDataFrame(
    {"k": range(len(cells)), "area": [h3.cell_area(c, unit="km^2") for c in cells]},
    geometry=[Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells],
    crs=4326,
).to_crs(27700)
parts = gpd.overlay(hexes, lad.reset_index(names="la"), how="intersection", keep_geom_type=True)
parts["share"] = parts.area / 1e6 / parts["area"]          # share of the hexagon inside this council
dens = np.array([v if v is not None else 0 for v in json.loads((r6 / "density.json").read_text())["values"]], float)
parts["land"] = parts.area / 1e6                            # km² of the hexagon inside this council
parts["pop"] = dens[parts["k"].values] * parts["land"]      # residents of the hexagon inside this council

def agg(vals, weight):
    v = np.array([np.nan if x is None else x for x in vals], float)[parts["k"].values]
    w = parts[weight].values
    ok = ~np.isnan(v) & (w > 0)
    num = pd.Series(v[ok] * w[ok]).groupby(parts["la"].values[ok]).sum()
    den = pd.Series(w[ok]).groupby(parts["la"].values[ok]).sum()
    tot = parts.groupby("la")[weight].sum()
    r = (num / den).reindex(lad.index)
    r[(den.reindex(lad.index) / tot.reindex(lad.index)) < 0.5] = np.nan   # data for at least half the council
    return r

values, stats_out = {}, []
for m in meta:
    if m["role"] != "answer" or m.get("category"):   # a category has no county average
        continue
    sid = m["id"]
    vals = json.loads((r6 / f"{sid}.json").read_text(encoding="utf-8"))["values"]
    if sid == "density":
        s = parts.groupby("la")["pop"].sum() / parts.groupby("la")["land"].sum()
        s = s.reindex(lad.index)
    else:
        s = agg(vals, "land" if sid in LAND else "pop")
    dec = 0 if (np.nanmax(s) >= 1000) else 1 if np.nanmax(s) >= 10 else 2
    lst = [None if not math.isfinite(x) else round(float(x), dec) for x in s.values]
    have = [x for x in lst if x is not None]
    values[sid] = lst
    stats_out.append({"id": sid, "areas": len(have), "min": min(have), "max": max(have), "median": float(np.median(have))})
    print(f"{sid:18s} areas {len(have):4d}  min {min(have):>10}  median {np.median(have):>10.2f}  max {max(have):>10}")

# boundaries: land only (clip to the hexagon footprint keeps the sea out), simplified for the web
geo = lad.copy()
geo["geometry"] = geo.geometry.simplify(700, preserve_topology=True)
geo = geo.to_crs(4326)
feats = []
for i, row in geo.iterrows():
    gj = json.loads(gpd.GeoSeries([row.geometry], crs=4326).to_json())["features"][0]["geometry"]
    def rnd(c):
        return [rnd(x) for x in c] if isinstance(c[0], list) else [round(c[0], 3), round(c[1], 3)]
    gj["coordinates"] = rnd(gj["coordinates"])
    p = row.geometry.representative_point()
    feats.append({"type": "Feature", "properties": {"code": row["lad26cd"], "name": row["lad26nm"],
                  "lng": round(p.x, 4), "lat": round(p.y, 4)}, "geometry": gj})
(out / "areas.json").write_text(json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
(out / "values.json").write_text(json.dumps({"stats": stats_out, "values": values}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(len(feats), "areas;", (out / "areas.json").stat().st_size // 1024, "KB boundaries;", (out / "values.json").stat().st_size // 1024, "KB values")
