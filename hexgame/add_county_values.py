"""Add county values for answer stats that the county games (Higher or lower, Warped map) don't have yet.

Same weighting as build_la.py (residents = hexagon density x km² inside the county; land stats by km²), using the
boundaries already in <counties>/areas.json, so the existing county values stay as they are.

Usage: python hexgame/add_county_values.py <data/r6 folder> <data/counties folder> [stat ids...]
With no ids, adds every answer stat in stats.json that values.json is missing.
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

r6, cty = Path(sys.argv[1]), Path(sys.argv[2])
LAND = {"limestone", "slate", "clay", "coal", "wheat", "sugar_beet", "cereals", "cattle", "sheep"}   # as build_la.py
meta = json.loads((r6 / "stats.json").read_text(encoding="utf-8"))["stats"]
vj = json.loads((cty / "values.json").read_text(encoding="utf-8"))
ids = sys.argv[3:] or [m["id"] for m in meta if m["role"] == "answer" and not m.get("category")
                       and m["id"] not in vj["values"]]
if not ids:
    sys.exit("nothing to add")

cells = json.loads((r6 / "cells.json").read_text())["cells"]
areas = json.loads((cty / "areas.json").read_text(encoding="utf-8"))["features"]
poly = gpd.GeoDataFrame({"la": range(len(areas))}, geometry=gpd.GeoDataFrame.from_features(areas).geometry.values,
                        crs=4326).to_crs(27700)
hexes = gpd.GeoDataFrame({"k": range(len(cells)), "area": [h3.cell_area(c, unit="km^2") for c in cells]},
                         geometry=[Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells],
                         crs=4326).to_crs(27700)
parts = gpd.overlay(hexes, poly, how="intersection", keep_geom_type=True)
dens = np.array([v if v is not None else 0 for v in json.loads((r6 / "density.json").read_text())["values"]], float)
parts["land"] = parts.area / 1e6
parts["pop"] = dens[parts["k"].values] * parts["land"]
idx = pd.RangeIndex(len(areas))


def agg(vals, weight):
    v = np.array([np.nan if x is None else x for x in vals], float)[parts["k"].values]
    w = parts[weight].values
    ok = ~np.isnan(v) & (w > 0)
    num = pd.Series(v[ok] * w[ok]).groupby(parts["la"].values[ok]).sum()
    den = pd.Series(w[ok]).groupby(parts["la"].values[ok]).sum()
    tot = parts.groupby("la")[weight].sum()
    r = (num / den).reindex(idx)
    r[(den.reindex(idx) / tot.reindex(idx)) < 0.5] = np.nan   # data for at least half the county
    return r


for sid in ids:
    vals = json.loads((r6 / f"{sid}.json").read_text(encoding="utf-8"))["values"]
    s = agg(vals, "land" if sid in LAND else "pop")
    dec = 0 if np.nanmax(s) >= 1000 else 1 if np.nanmax(s) >= 10 else 2
    lst = [None if not math.isfinite(x) else round(float(x), dec) for x in s.values]
    have = [x for x in lst if x is not None]
    vj["values"][sid] = lst
    vj["stats"] = [t for t in vj["stats"] if t["id"] != sid] + [
        {"id": sid, "areas": len(have), "min": min(have), "max": max(have), "median": float(np.median(have))}]
    print(f"{sid:18s} areas {len(have):4d}  min {min(have):>10}  median {np.median(have):>10.2f}  max {max(have):>10}  "
          f"distinct {len(set(have))}")

(cty / "values.json").write_text(json.dumps(vj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
