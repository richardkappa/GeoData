"""Add the road numbering zone stat: the zone (1 to 9) most of a hexagon's live postcodes are in (England and Wales).

A category, so the most common zone is taken, never a mean; the lower number wins a tie. "category" in its
stats.json entry keeps it out of the county games and gives each zone an evenly spaced colour and height.

    python add_zones.py <data/r6 folder> <GeoData data dir>

Needs road_numbering_zone in step 2's postcode_lookup.parquet. Run score_stats.py afterwards.
"""
import json, os, sys
import h3, pandas as pd

d, data_dir = sys.argv[1], sys.argv[2]
SID = COL = "road_numbering_zone"
p = pd.read_parquet(os.path.join(data_dir, "2_collate", "postcode_lookup.parquet"),
                    columns=["lat", "long", "live", "usrtypind", "ctry26cd", COL])
p = p[(p["live"] == True) & p["usrtypind"].astype(str).str.strip().isin(["0", "0.0"])
      & p["ctry26cd"].astype(str).str[0].isin(["E", "W"]) & p[COL].notna()]
p["cell"] = [h3.latlng_to_cell(a, b, 6) for a, b in zip(p["lat"].values, p["long"].values)]
n = p.groupby(["cell", COL]).size().unstack(fill_value=0).sort_index(axis=1)
zone = n.idxmax(axis=1)          # first column with the largest count

cells = json.load(open(os.path.join(d, "cells.json")))["cells"]
vals = [None if pd.isna(v) else int(v) for v in zone.reindex(cells)]
have = pd.Series([v for v in vals if v is not None])
m = {"id": SID, "name": "Road numbering zone", "unit": "zone", "category": True,
     "source": "OS Open Roads: the numbering zone most of the hexagon's postcodes are in. An A road usually takes its "
               "first digit from the zone it starts in",
     "role": "answer", "dict": COL, "cells": len(have), "filled": 0, "min": int(have.min()), "max": int(have.max()),
     "mode": int(have.mode()[0])}
json.dump({**m, "values": vals}, open(os.path.join(d, f"{SID}.json"), "w", encoding="utf-8"), separators=(",", ":"))
f = os.path.join(d, "stats.json")
meta = json.load(open(f, encoding="utf-8"))
old = next((s for s in meta["stats"] if s["id"] == SID), None)
if old: old.update(m)
else: meta["stats"].append(m)
json.dump(meta, open(f, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("hexagons by zone:", have.value_counts().sort_index().to_dict(), "no data:", vals.count(None))
