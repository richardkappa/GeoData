"""Add "Booths or Waitrose?" to the hex game: how many km nearer the nearest Booths is than the nearest Waitrose
(straight line, GEOLYTIX Retail Points; negative = Waitrose nearer), capped at +/-30 km per postcode like the
featured map (booths_vs_waitrose_km), then resident-weighted per hexagon the way build_h3.py does it.

    python add_booths.py <data/r6 folder> <GeoData data dir> [<counties folder>]

New stats go at the end of stats.json (made-set codes index its list); rerunning replaces it in place.
With a counties folder, also adds it to counties/values.json (resident-weighted, as build_la.py does).
Run score_stats.py afterwards.
"""
import json, math, os, sys
import h3, numpy as np, pandas as pd

d, data_dir = sys.argv[1], sys.argv[2]
cty = sys.argv[3] if len(sys.argv) > 3 else None
SID, NAME, UNIT = "booths_waitrose", "Booths or Waitrose: how much nearer the nearest Booths is", "km"
SOURCE = ("GEOLYTIX Retail Points: km nearer the nearest Booths is than the nearest Waitrose, straight line "
          "(negative = Waitrose nearer), capped at 30 km either way")
DICT = "booths_vs_waitrose_km"

lk = pd.read_parquet(os.path.join(data_dir, "2_collate", "postcode_lookup.parquet"),
                     columns=["postcode_ns", "lat", "long", "live", "usrtypind", "ctry26cd", "oa21cd", "ts001_total"])
lk = lk[(lk["live"] == True) & lk["usrtypind"].astype(str).str.strip().isin(["0", "0.0"])]
lk = lk[lk["ctry26cd"].astype(str).str[0].isin(["E", "W"])]
ft = pd.read_parquet(os.path.join(data_dir, "3_features", "postcode_features.parquet"),
                     columns=["postcode_ns", "dist_waitrose_m", "dist_booths_m"])
df = lk.merge(ft, on="postcode_ns", how="left")
df["w"] = (df["ts001_total"].astype("float64") / df.groupby("oa21cd")["oa21cd"].transform("size")).fillna(0)
df["cell"] = [h3.latlng_to_cell(a, b, 6) for a, b in zip(df["lat"].values, df["long"].values)]
df["v"] = ((df["dist_waitrose_m"].astype("float64") - df["dist_booths_m"].astype("float64")) / 1000).clip(-30, 30)

cells = json.load(open(os.path.join(d, "cells.json")))["cells"]
ok = df["v"].notna() & (df["w"] > 0)
num = (df.loc[ok, "v"] * df.loc[ok, "w"]).groupby(df.loc[ok, "cell"]).sum()
den = df.loc[ok, "w"].groupby(df.loc[ok, "cell"]).sum()
pop = df.groupby("cell")["w"].sum().reindex(cells)
s = (num / den).reindex(cells)
s[(den.reindex(cells) / pop) < 0.5] = np.nan
vals = [None if not math.isfinite(v) else round(float(v), 1) for v in s.values]
have = [v for v in vals if v is not None]
m = {"id": SID, "name": NAME, "unit": UNIT, "source": SOURCE, "role": "answer", "dict": DICT, "cells": len(have),
     "filled": 0, "min": min(have), "max": max(have), "median": float(np.median(have))}
json.dump({**m, "values": vals}, open(os.path.join(d, f"{SID}.json"), "w", encoding="utf-8"), separators=(",", ":"))
meta = json.load(open(os.path.join(d, "stats.json"), encoding="utf-8"))
ids = [t["id"] for t in meta["stats"]]
if SID in ids: meta["stats"][ids.index(SID)].update(m)
else: meta["stats"].append(m)
json.dump(meta, open(os.path.join(d, "stats.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"{SID}: cells {len(have)} of {len(cells)}  min {m['min']}  median {m['median']}  max {m['max']}  "
      f"Booths nearer in {sum(v > 0 for v in have)} cells; stat #{[t['id'] for t in meta['stats']].index(SID)}")

if cty:   # counties: same weights as build_la.py (residents = hexagon density x km² inside the county)
    import geopandas as gpd
    from shapely.geometry import Polygon
    vj = json.load(open(os.path.join(cty, "values.json"), encoding="utf-8"))
    areas = json.load(open(os.path.join(cty, "areas.json"), encoding="utf-8"))["features"]
    poly = gpd.GeoDataFrame({"la": range(len(areas))}, geometry=gpd.GeoDataFrame.from_features(areas).geometry.values, crs=4326).to_crs(27700)
    hexes = gpd.GeoDataFrame({"k": range(len(cells))}, geometry=[Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)])
                             for c in cells], crs=4326).to_crs(27700)
    parts = gpd.overlay(hexes, poly, how="intersection", keep_geom_type=True)
    dens = np.array([v if v is not None else 0 for v in json.load(open(os.path.join(d, "density.json")))["values"]], float)
    parts["pop"] = dens[parts["k"].values] * parts.area / 1e6
    v = np.array([np.nan if x is None else x for x in vals], float)[parts["k"].values]
    okp = ~np.isnan(v) & (parts["pop"].values > 0)
    r = (pd.Series(v[okp] * parts["pop"].values[okp]).groupby(parts["la"].values[okp]).sum()
         / pd.Series(parts["pop"].values[okp]).groupby(parts["la"].values[okp]).sum()).reindex(range(len(areas)))
    lst = [None if not math.isfinite(x) else round(float(x), 1) for x in r.values]
    h = [x for x in lst if x is not None]
    vj["values"][SID] = lst
    vj["stats"] = [t for t in vj["stats"] if t["id"] != SID] + [{"id": SID, "areas": len(h), "min": min(h), "max": max(h), "median": float(np.median(h))}]
    json.dump(vj, open(os.path.join(cty, "values.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    top = sorted(zip(lst, [f["properties"]["name"] for f in areas]), key=lambda t: -(t[0] if t[0] is not None else -99))[:5]
    print("counties:", len(h), "of", len(areas), "with values; Booths-nearest:", top)
