"""Name each game hexagon after its biggest built-up area (OS Open Built Up Areas).

Writes names.json next to cells.json, in the same order:
{"names": ["Leeds", "near Hawes", ...]}. A hexagon with no built-up area
takes the nearest one, as "near X".

Usage: python hexgame/add_names.py <r6 data folder> <GeoData data folder>
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import h3
from shapely.geometry import Polygon

out_dir, data_dir = Path(sys.argv[1]), Path(sys.argv[2])
cells = json.loads((out_dir / "cells.json").read_text())["cells"]

bua = gpd.read_parquet(data_dir / "1_extract/os_open/builtupareas__os_open_built_up_areas.parquet")
bua = bua[["name1_text", "geometry"]].rename(columns={"name1_text": "name"}).dropna(subset=["name"])

hexes = gpd.GeoDataFrame(
    {"k": range(len(cells))},
    geometry=[Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells],
    crs=4326,
).to_crs(bua.crs)

# biggest built-up area inside each hexagon
parts = gpd.overlay(hexes, bua, how="intersection", keep_geom_type=True)
parts["a"] = parts.area
best = parts.sort_values("a").groupby("k").last()["name"]

names = []
cent = bua.copy()
cent["geometry"] = bua.centroid
for k, geom in enumerate(hexes.geometry):
    if k in best.index:
        names.append(best[k])
    else:
        names.append("near " + cent["name"].iloc[cent.distance(geom.centroid).values.argmin()])

(out_dir / "names.json").write_text(json.dumps({"names": names}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(len(names), "names;", sum(not n.startswith("near ") for n in names), "with a built-up area")
print(names[:10])
