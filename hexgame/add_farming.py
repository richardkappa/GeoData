"""Add farming stats to the hex game: the two most regional crop stats (Crop Map of England) and the two most
regional farm survey stats (June surveys by council).

Area based, like the geology stats: crops are the share of the hexagon's mapped land (1 km squares of the crop map,
England only, so Welsh hexagons have no value); survey stats are the council values averaged over the hexagon's
land. 'Regional' is the same score as score_stats.py (share of rank variance between H3 res-3 parents). Run after
build_h3.py (and add_geology.py), before score_stats.py:

    python add_farming.py <data/r6 folder> <GeoData data dir> [--dry-run]

New stats go at the end of stats.json; rerunning replaces them in place. --dry-run only prints the scores.
"""
import json, os, sys
import geopandas as gpd, h3, numpy as np, pandas as pd, pyproj, shapely

d, data_dir = sys.argv[1], sys.argv[2]
DRY = "--dry-run" in sys.argv
PICK = 2                     # stats per family
ALWAYS = ["sheep"]           # added on request (Richard, 11 Dec) whatever the regional score
CROPS = {   # id: (name, crome_1km column)
    "wheat": ("Land growing wheat", "pct_wheat"), "barley": ("Land growing barley", "pct_barley"),
    "oilseed_rape": ("Land growing oilseed rape", "pct_oilseed_rape"), "oats": ("Land growing oats", "pct_oats"),
    "maize": ("Land growing maize", "pct_maize"), "field_beans": ("Land growing field beans", "pct_field_beans"),
    "sugar_beet": ("Land growing sugar beet", "pct_sugar_beet"), "potatoes": ("Land growing potatoes", "pct_potatoes"),
    "peas": ("Land growing peas", "pct_peas"), "vegetables": ("Land growing vegetables", "pct_vegetables"),
}
SURVEY = {   # id: (name, unit, column of farm_la.parquet)
    "cattle": ("Cattle per km²", "per km²", "farm_cattle_per_km2"),
    "sheep": ("Sheep per km²", "per km²", "farm_sheep_per_km2"),
    "pigs": ("Pigs per km²", "per km²", "farm_pigs_per_km2"),
    "poultry": ("Poultry per km²", "per km²", "farm_poultry_per_km2"),
    "sheep_per_cow": ("Sheep per head of cattle", "sheep", "farm_sheep_per_cow"),
    "farmed_land": ("Land that is farmed", "%", "farm_farmed_land_pct"),
    "grassland": ("Farmland that is grass", "%", "farm_grassland_pct"),
    "crops": ("Farmland under crops", "%", "farm_crops_pct"),
    "cereals": ("Farmland under cereals", "%", "farm_cereals_pct"),
    "farm_holdings": ("Farms per 100 km²", "per 100 km²", "farm_holdings_per_100km2"),
}
CROP_SOURCE = "RPA Crop Map of England 2025, share of the hexagon's land (England only)"
SURVEY_SOURCE = "June farm surveys by council (England 2025, Wales 2019), averaged over the hexagon's land"

cells = json.load(open(os.path.join(d, "cells.json")))["cells"]
idx = {c: i for i, c in enumerate(cells)}
res = h3.get_resolution(cells[0])
par = pd.Series([h3.cell_to_parent(c, 3) for c in cells])


def regional(vals):
    x = pd.Series(vals, dtype="float64").rank(pct=True)
    ok = x.notna(); x, p = x[ok], par[ok]
    g = x.groupby(p)
    return round(float((g.size() * (g.mean() - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum()), 2)


cand = {}
# crops: 1 km squares -> hexagon by the square's centre, weighted by its mapped land
km = pd.read_parquet(os.path.join(data_dir, "1_extract", "crome", "crome_1km.parquet"))
lon, lat = pyproj.Transformer.from_crs(27700, 4326, always_xy=True).transform(km["easting"].values, km["northing"].values)
km["cell"] = [h3.latlng_to_cell(a, b, res) for a, b in zip(lat, lon)]
km = km[km["cell"].isin(idx)]
w = km["hexes"].astype("float64")
tot = w.groupby(km["cell"]).sum()
for sid, (name, col) in CROPS.items():
    s = ((km[col] * w).groupby(km["cell"]).sum() / tot).where(tot >= 200)   # at least ~0.8 km² mapped
    cand[sid] = ("crop", name, "%", CROP_SOURCE, s.reindex(cells).values)

# survey: council values averaged over each hexagon's land
hexes = gpd.GeoDataFrame({"cell": cells}, geometry=[shapely.Polygon([(b, a) for a, b in h3.cell_to_boundary(c)])
                                                    for c in cells], crs=4326).to_crs(27700)
lad = gpd.read_parquet(os.path.join(data_dir, "1_extract", "ons_boundaries", "lad.parquet"), columns=["lad26cd", "geometry"])
farm = pd.read_parquet(os.path.join(data_dir, "1_extract", "june_survey", "farm_la.parquet"))
lad = lad.merge(farm, on="lad26cd", how="left")
x = gpd.overlay(hexes, lad, how="intersection", keep_geom_type=True)
x["a"] = x.area
for sid, (name, unit, col) in SURVEY.items():
    ok = x[col].notna()
    num = (x.loc[ok, col] * x.loc[ok, "a"]).groupby(x.loc[ok, "cell"]).sum()
    den = x.loc[ok, "a"].groupby(x.loc[ok, "cell"]).sum()
    land = x["a"].groupby(x["cell"]).sum()
    s = (num / den).where(den >= 0.5 * land.reindex(den.index))           # values for at least half the land
    cand[sid] = ("survey", name, unit, SURVEY_SOURCE, s.reindex(cells).values)

scores = {sid: regional(v) for sid, (_, _, _, _, v) in cand.items()}
for fam in ("crop", "survey"):
    print(fam, sorted(((scores[s], s) for s, c in cand.items() if c[0] == fam), reverse=True))
MAX_R = 0.8   # skip a stat whose ranks track an already-picked one this closely (no near-duplicates)
picked = []
for fam in ("crop", "survey"):
    n = 0
    for _, s in sorted(((scores[s], s) for s, c in cand.items() if c[0] == fam), reverse=True):
        r = {p: pd.Series(cand[s][4]).corr(pd.Series(cand[p][4]), method="spearman") for p in picked}
        close = {p: round(v, 2) for p, v in r.items() if abs(v) > MAX_R}
        if close:
            print(f"  skip {s}: too close to {close}")
            continue
        picked.append(s)
        n += 1
        if n == PICK:
            break
for s in ALWAYS:
    if s not in picked: picked.append(s)
print("picked:", picked)
if DRY:
    sys.exit(0)

meta = json.load(open(os.path.join(d, "stats.json"), encoding="utf-8"))
for sid in picked:
    fam, name, unit, source, v = cand[sid]
    dec = 1 if np.nanmax(v) < 1000 else 0
    vals = [None if not np.isfinite(t) else round(float(t), dec) for t in v]
    have = [t for t in vals if t is not None]
    m = {"id": sid, "name": name, "unit": unit, "source": source, "role": "answer", "dict": (SURVEY[sid][2] if sid in SURVEY else CROPS[sid][1]), "cells": len(have), "filled": 0,
         "min": min(have), "max": max(have), "median": float(np.median(have))}
    json.dump({**m, "values": vals}, open(os.path.join(d, f"{sid}.json"), "w", encoding="utf-8"), separators=(",", ":"))
    ids = [t["id"] for t in meta["stats"]]
    if sid in ids:
        meta["stats"][ids.index(sid)].update(m)
    else:
        meta["stats"].append(m)
    print(f"{sid:14s} cells {len(have)}  median {m['median']}  max {m['max']}  regional {scores[sid]}")
json.dump(meta, open(os.path.join(d, "stats.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
