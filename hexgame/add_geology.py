"""Add geology stats to the hex game: % of each hexagon's land on limestone, slate and clay (BGS Geology 625k).

Area shares, not resident-weighted like most stats: rock is a property of the land. Run after build_h3.py and
before score_stats.py (which works out 'regional' and 'similar' for every stat, these included):

    python add_geology.py <data/r6 folder> <GeoData data dir>

New stats go at the end of stats.json (made-set codes index its list); rerunning replaces them in place.
"""
import json, os, sys
import geopandas as gpd, h3, numpy as np, pandas as pd, shapely

d, data_dir = sys.argv[1], sys.argv[2]
STATS = [  # id, name, rock types (geol_class in bgs_geology/bedrock.parquet)
    ("limestone", "Land on limestone", ["Limestone"]),
    ("slate", "Land on slate and slaty mudstone", ["Slate and slaty mudstone"]),
    ("clay", "Land on clay", ["Clay"]),
    ("coal", "Land on the Coal Measures", ["Coal Measures"]),   # added 11 Dec (Richard)
]
SOURCE = "BGS Geology 625k bedrock, share of the hexagon's land ({})"
NOTE = {"limestone": "limestone, dolomite and oolite, not chalk",
        "slate": "Cambrian to Devonian mudstone and pelite: the slate belts of Wales, the Lake District and Cornwall",
        "clay": "London, Oxford, Kimmeridge, Gault and other clay formations",
        "coal": "mudstone, sandstone and coal seams: the old coalfields"}
DICT = {"coal": "share_geol_coal_measures_2km"}   # data dictionary search term (default: the BGS geology rows)

cells = json.load(open(os.path.join(d, "cells.json")))["cells"]
hexes = gpd.GeoDataFrame({"cell": cells}, geometry=[shapely.Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)])
                                                    for c in cells], crs=4326).to_crs(27700)
b = gpd.read_parquet(os.path.join(data_dir, "1_extract", "bgs_geology", "bedrock.parquet"), columns=["geol_class", "geometry"])
x = gpd.overlay(hexes, b, how="intersection", keep_geom_type=True)
x["a"] = x.area
land = x.groupby("cell")["a"].sum().reindex(cells)
meta = json.load(open(os.path.join(d, "stats.json"), encoding="utf-8"))
for sid, name, classes in STATS:
    a = x[x["geol_class"].isin(classes)].groupby("cell")["a"].sum().reindex(cells).fillna(0)
    s = (100 * a / land).where(land > 0)
    vals = [None if not np.isfinite(v) else round(float(v), 1) for v in s.values]
    have = [v for v in vals if v is not None]
    m = {"id": sid, "name": name, "unit": "%", "source": SOURCE.format(NOTE[sid]), "role": "answer", "dict": DICT.get(sid, "bgs_geology"), "cells": len(have),
         "filled": 0, "min": min(have), "max": max(have), "median": float(np.median(have))}
    json.dump({**m, "values": vals}, open(os.path.join(d, f"{sid}.json"), "w", encoding="utf-8"), separators=(",", ":"))
    ids = [t["id"] for t in meta["stats"]]
    if sid in ids:
        meta["stats"][ids.index(sid)].update(m)
    else:
        meta["stats"].append(m)
    print(f"{sid:10s} cells {len(have)}  hexes with any {sum(v > 0 for v in have)}  median {m['median']}  max {m['max']}")
json.dump(meta, open(os.path.join(d, "stats.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
