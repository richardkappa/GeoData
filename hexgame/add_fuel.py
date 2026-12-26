"""Add petrol prices to the hex game (the newest Fuel Finder CSV): the average E10 price of the petrol stations
within a 15-minute drive, and their spread (standard deviation), resident-weighted per hexagon the way build_h3.py
does it (columns fuel_e10_mean_price_15min_drive and fuel_e10_price_sd_15min_drive from 03_features.py).

    python add_fuel.py <data/r6 folder> <GeoData data dir> [<counties folder>]

New stats go at the end of stats.json (made-set codes index its list); rerunning replaces them in place.
With a counties folder, also adds them to counties/values.json (resident-weighted, as build_la.py does).
Run score_stats.py afterwards.
"""
import datetime as dt, glob, json, math, os, sys
import h3, numpy as np, pandas as pd

d, data_dir = sys.argv[1], sys.argv[2]
cty = sys.argv[3] if len(sys.argv) > 3 else None
raw = max(glob.glob(os.path.join(data_dir, "1_raw", "fuel_finder", "fuel_finder_*.csv")))   # named by date and time
when = dt.datetime.strptime(os.path.basename(raw)[12:-4], "%Y-%m-%d_%H%M")
DAY = f"{when.day} {when:%B %Y}"   # "asof" in the JSON: the game shows it with the name and every value
ASOF = f"as at {DAY}"
STATS = [
    {"id": "e10_price", "col": "fuel_e10_mean_price_15min_drive", "name": "Average price of E10 petrol", "unit": "p a litre",
     "source": f"Fuel Finder (DESNZ): average E10 price at the petrol stations within a 15-minute drive, {ASOF}"},
    {"id": "e10_spread", "col": "fuel_e10_price_sd_15min_drive", "name": "Spread of E10 petrol prices nearby", "unit": "p a litre",
     "source": f"Fuel Finder (DESNZ): standard deviation of E10 prices at the petrol stations within a 15-minute drive "
               f"(3 or more), {ASOF}"},
]

lk = pd.read_parquet(os.path.join(data_dir, "2_collate", "postcode_lookup.parquet"),
                     columns=["postcode_ns", "lat", "long", "live", "usrtypind", "ctry26cd", "oa21cd", "ts001_total"])
lk = lk[(lk["live"] == True) & lk["usrtypind"].astype(str).str.strip().isin(["0", "0.0"])]
lk = lk[lk["ctry26cd"].astype(str).str[0].isin(["E", "W"])]
ft = pd.read_parquet(os.path.join(data_dir, "3_features", "postcode_features.parquet"),
                     columns=["postcode_ns"] + [s["col"] for s in STATS])
df = lk.merge(ft, on="postcode_ns", how="left")
df["w"] = (df["ts001_total"].astype("float64") / df.groupby("oa21cd")["oa21cd"].transform("size")).fillna(0)
df["cell"] = [h3.latlng_to_cell(a, b, 6) for a, b in zip(df["lat"].values, df["long"].values)]
cells = json.load(open(os.path.join(d, "cells.json")))["cells"]
pop = df.groupby("cell")["w"].sum().reindex(cells)
meta = json.load(open(os.path.join(d, "stats.json"), encoding="utf-8"))
out_vals = {}
for st in STATS:
    v = df[st["col"]].astype("float64")
    ok = v.notna() & (df["w"] > 0)
    num = (v[ok] * df.loc[ok, "w"]).groupby(df.loc[ok, "cell"]).sum()
    den = df.loc[ok, "w"].groupby(df.loc[ok, "cell"]).sum()
    s = (num / den).reindex(cells)
    s[(den.reindex(cells) / pop) < 0.5] = np.nan
    vals = [None if not math.isfinite(x) else round(float(x), 1) for x in s.values]
    have = [x for x in vals if x is not None]
    m = {"id": st["id"], "name": st["name"], "unit": st["unit"], "source": st["source"], "asof": DAY, "role": "answer",
         "dict": st["col"], "cells": len(have), "filled": 0, "min": min(have), "max": max(have),
         "median": float(np.median(have))}
    json.dump({**m, "values": vals}, open(os.path.join(d, f"{st['id']}.json"), "w", encoding="utf-8"), separators=(",", ":"))
    ids = [t["id"] for t in meta["stats"]]
    if st["id"] in ids: meta["stats"][ids.index(st["id"])].update(m)
    else: meta["stats"].append(m)
    out_vals[st["id"]] = vals
    print(f"{st['id']}: cells {len(have)} of {len(cells)}  min {m['min']}  median {m['median']}  max {m['max']}")
json.dump(meta, open(os.path.join(d, "stats.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("stats now", len(meta["stats"]), "; ids", [t["id"] for t in meta["stats"]][-3:])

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
    for sid, vals in out_vals.items():
        v = np.array([np.nan if x is None else x for x in vals], float)[parts["k"].values]
        okp = ~np.isnan(v) & (parts["pop"].values > 0)
        r = (pd.Series(v[okp] * parts["pop"].values[okp]).groupby(parts["la"].values[okp]).sum()
             / pd.Series(parts["pop"].values[okp]).groupby(parts["la"].values[okp]).sum()).reindex(range(len(areas)))
        lst = [None if not math.isfinite(x) else round(float(x), 1) for x in r.values]
        h = [x for x in lst if x is not None]
        vj["values"][sid] = lst
        m = {"id": sid, "areas": len(h), "min": min(h), "max": max(h), "median": float(np.median(h))}
        ids = [t["id"] for t in vj["stats"]]
        if sid in ids: vj["stats"][ids.index(sid)] = m
        else: vj["stats"].append(m)
        print("counties", sid, len(h), "of", len(areas), "min", min(h), "max", max(h))
    json.dump(vj, open(os.path.join(cty, "values.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
