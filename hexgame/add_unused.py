"""Add stats from data already downloaded but unused until December 2026 (England and Wales):
EPC heating and solar, green spaces, heritage, road collisions in the dark and house sale shares.
Per-postcode values from step 2 (postcode_lookup.parquet) and step 3 (postcode_features.parquet),
resident-weighted per hexagon like build_h3.py.

    python add_unused.py <data/r6 folder> <GeoData data dir>

Try it on a copy first (e.g. data/game_h3/preview_unused/r6). New stats go at the end of stats.json
(made-set codes index its list); rerunning replaces them in place. Run score_stats.py afterwards.
"""
import json, math, os, sys
import h3, numpy as np, pandas as pd

d, data_dir = sys.argv[1], sys.argv[2]
EPC = "Energy performance certificates, latest per home, the postcode's LSOA (MHCLG): {}"
STATS = [  # id, name, unit, decimals, source, column, value from column
    ("heat_pumps", "Homes with a heat pump", "%", 1, EPC.format("main heating is a heat pump"),
     "epc_lsoa_heat_pump_pct", lambda v: v),
    ("solar_panels", "Homes with solar panels", "%", 1, EPC.format("solar photovoltaic panels"),
     "epc_lsoa_solar_pv_pct", lambda v: v),
    ("open_fires", "Homes with an open fireplace", "%", 1, EPC.format("at least one open fireplace"),
     "epc_lsoa_open_fireplace_pct", lambda v: v),
    ("play_dist", "Distance to a play area", "km", 2,
     "OS Open Greenspace: straight line to the nearest play space", "dist_play_space_m", lambda v: v / 1000),
    # (oil heating is already stat oil_heating, from the Census)
    ("allotment_dist", "Distance to allotments", "km", 1,
     "OS Open Greenspace: straight line to the nearest allotments or community garden", "dist_allotments_m",
     lambda v: v / 1000),
    ("golf_dist", "Distance to a golf course", "km", 1,
     "OS Open Greenspace: straight line to the nearest golf course", "dist_golf_course_m", lambda v: v / 1000),
    ("monuments", "Scheduled monuments nearby", "monuments", 0,
     "Historic England: scheduled monuments within 5 km (England only)", "scheduled_monuments_within_5km",
     lambda v: v),
    ("leasehold", "House sales that were leasehold", "%", 1,
     "HM Land Registry Price Paid: leasehold share of sales within 5 km, latest 5 years", "sales_leasehold_pct_5km",
     lambda v: v),
    ("new_builds", "House sales that were new builds", "%", 1,
     "HM Land Registry Price Paid: new-build share of sales within 5 km, latest 5 years", "sales_new_build_pct_5km",
     lambda v: v),
    ("dark_crashes", "Road collisions in the dark", "%", 1,
     "DfT STATS19 2021-25: share of collisions in the MSOA in darkness", "msoa_collisions_dark_pct", lambda v: v),
]

base = ["postcode_ns", "lat", "long", "live", "usrtypind", "ctry26cd", "oa21cd", "ts001_total"]
lkp = os.path.join(data_dir, "2_collate", "postcode_lookup.parquet")
fts = os.path.join(data_dir, "3_features", "postcode_features.parquet")
import pyarrow.parquet as pq
in_lk = set(pq.read_schema(lkp).names)
lk = pd.read_parquet(lkp, columns=base + [s[5] for s in STATS if s[5] in in_lk])
lk = lk[(lk["live"] == True) & lk["usrtypind"].astype(str).str.strip().isin(["0", "0.0"])]
lk = lk[lk["ctry26cd"].astype(str).str[0].isin(["E", "W"])]
q = pd.read_parquet(fts, columns=["postcode_ns"] + [s[5] for s in STATS if s[5] not in in_lk])
df = lk.merge(q, on="postcode_ns", how="left")
df["w"] = (df["ts001_total"].astype("float64") / df.groupby("oa21cd")["oa21cd"].transform("size")).fillna(0)
df["cell"] = [h3.latlng_to_cell(a, b, 6) for a, b in zip(df["lat"].values, df["long"].values)]

cells = json.load(open(os.path.join(d, "cells.json")))["cells"]
pop = df.groupby("cell")["w"].sum().reindex(cells)
meta = json.load(open(os.path.join(d, "stats.json"), encoding="utf-8"))
for sid, name, unit, dp, src, col, f in STATS:
    v = f(df[col].astype("float64"))
    ok = v.notna() & (df["w"] > 0)
    num = (v[ok] * df.loc[ok, "w"]).groupby(df.loc[ok, "cell"]).sum()
    den = df.loc[ok, "w"].groupby(df.loc[ok, "cell"]).sum()
    s = (num / den).reindex(cells)
    s[(den.reindex(cells) / pop) < 0.5] = np.nan     # need data for half the hexagon's residents
    vals = [None if not math.isfinite(x) else (int(round(x)) if dp == 0 else round(float(x), dp)) for x in s.values]
    have = [x for x in vals if x is not None]
    m = {"id": sid, "name": name, "unit": unit, "source": src, "role": "answer", "dict": col,
         "cells": len(have), "filled": 0, "min": min(have), "max": max(have), "median": float(np.median(have))}
    json.dump({**m, "values": vals}, open(os.path.join(d, f"{sid}.json"), "w", encoding="utf-8"), separators=(",", ":"))
    ids = [t["id"] for t in meta["stats"]]
    if sid in ids and meta["stats"][ids.index(sid)].get("dict") != col:
        sys.exit(f"{sid}: id already used by another stat")
    if sid in ids: meta["stats"][ids.index(sid)].update(m)
    else: meta["stats"].append(m)
    print(f"{sid:14s} cells {len(have)} of {len(cells)}  min {m['min']}  median {m['median']}  max {m['max']}  "
          f"stat #{[t['id'] for t in meta['stats']].index(sid)}")
json.dump(meta, open(os.path.join(d, "stats.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
