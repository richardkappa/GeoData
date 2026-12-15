"""Add earthquake stats to the hex game (BGS UK earthquake catalogue, England and Wales):
  quakes         earthquakes of magnitude 2+ within 50 km since 1980
  quake_max      biggest earthquake on record within 50 km (ML, since 1382)
  quake_m4_dist  distance to the nearest magnitude 4+ earthquake (km)
Per-postcode values from step 3 (postcode_features.parquet), resident-weighted per hexagon like build_h3.py.
Every postcode has some earthquake within 50 km since 1382, so quake_max has no blanks.

    python add_earthquakes.py <data/r6 folder> <GeoData data dir> [<postcode quake parquet>]

The optional parquet (postcode_ns plus the three columns) replaces postcode_features.parquet, e.g. for a preview.
New stats go at the end of stats.json (made-set codes index its list); rerunning replaces them in place.
Run score_stats.py afterwards.
"""
import json, math, os, sys
import h3, numpy as np, pandas as pd

d, data_dir = sys.argv[1], sys.argv[2]
qsrc = sys.argv[3] if len(sys.argv) > 3 else os.path.join(data_dir, "3_features", "postcode_features.parquet")
SRC = "BGS UK earthquake catalogue: {}. Contains British Geological Survey materials © UKRI 2026"
STATS = [  # id, name, unit, decimals, source note, column, value from column
    ("quakes", "Earthquakes nearby", "earthquakes", 0, "magnitude 2 and over within 50 km, 1980 to date",
     "quakes_m2_within_50km", lambda v: v),
    ("quake_max", "Biggest earthquake on record nearby", "ML", 1,
     "largest within 50 km, 1382 to date (local magnitude; before 1970 estimated from felt reports)",
     "quake_max_ml_within_50km", lambda v: v),
    ("quake_m4_dist", "Distance to a magnitude 4+ earthquake", "km", 1,
     "straight line to the nearest of magnitude 4 and over, 1382 to date", "dist_quake_m4_m", lambda v: v / 1000),
]

lk = pd.read_parquet(os.path.join(data_dir, "2_collate", "postcode_lookup.parquet"),
                     columns=["postcode_ns", "lat", "long", "live", "usrtypind", "ctry26cd", "oa21cd", "ts001_total"])
lk = lk[(lk["live"] == True) & lk["usrtypind"].astype(str).str.strip().isin(["0", "0.0"])]
lk = lk[lk["ctry26cd"].astype(str).str[0].isin(["E", "W"])]
q = pd.read_parquet(qsrc, columns=["postcode_ns"] + [s[5] for s in STATS])
df = lk.merge(q, on="postcode_ns", how="left")
df["w"] = (df["ts001_total"].astype("float64") / df.groupby("oa21cd")["oa21cd"].transform("size")).fillna(0)
df["cell"] = [h3.latlng_to_cell(a, b, 6) for a, b in zip(df["lat"].values, df["long"].values)]

cells = json.load(open(os.path.join(d, "cells.json")))["cells"]
pop = df.groupby("cell")["w"].sum().reindex(cells)
meta = json.load(open(os.path.join(d, "stats.json"), encoding="utf-8"))
for sid, name, unit, dp, note, col, f in STATS:
    v = f(df[col].astype("float64"))
    ok = v.notna() & (df["w"] > 0)
    num = (v[ok] * df.loc[ok, "w"]).groupby(df.loc[ok, "cell"]).sum()
    den = df.loc[ok, "w"].groupby(df.loc[ok, "cell"]).sum()
    s = (num / den).reindex(cells)
    s[(den.reindex(cells) / pop) < 0.5] = np.nan     # need data for half the hexagon's residents
    vals = [None if not math.isfinite(x) else (int(round(x)) if dp == 0 else round(float(x), dp)) for x in s.values]
    have = [x for x in vals if x is not None]
    m = {"id": sid, "name": name, "unit": unit, "source": SRC.format(note), "role": "answer", "dict": col,
         "cells": len(have), "filled": 0, "min": min(have), "max": max(have), "median": float(np.median(have))}
    json.dump({**m, "values": vals}, open(os.path.join(d, f"{sid}.json"), "w", encoding="utf-8"), separators=(",", ":"))
    ids = [t["id"] for t in meta["stats"]]
    if sid in ids: meta["stats"][ids.index(sid)].update(m)
    else: meta["stats"].append(m)
    print(f"{sid:14s} cells {len(have)} of {len(cells)}  min {m['min']}  median {m['median']}  max {m['max']}  "
          f"stat #{[t['id'] for t in meta['stats']].index(sid)}")
json.dump(meta, open(os.path.join(d, "stats.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
