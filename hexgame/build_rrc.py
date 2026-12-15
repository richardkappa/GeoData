"""Build line segments for the "River, road or canal?" game.

Usage: python build_rrc.py <OS Open Rivers gpkg> <OS Open Roads gpkg> <E&W boundary file> <out dir> [per_type=300] [seg_m=5000]

Writes <out>/segments.json and <out>/outline.json (both British National Grid).
segments.json items: t=type (river/road/canal), n=name, c=road class, s=sinuosity,
o=[easting,northing] start in metres, d=flat list of deltas in 10 m units, ll=[lon,lat] of midpoint.
Data: OS Open Rivers and OS Open Roads, Contains OS data (c) Crown copyright, OGL.
"""
import json, random, sys
from collections import defaultdict
import geopandas as gpd
from shapely.ops import linemerge, substring, unary_union
from shapely.geometry import MultiLineString, LineString
from pyproj import Transformer

rivers_p, roads_p, bound_p, out = sys.argv[1:5]
PER = int(sys.argv[5]) if len(sys.argv) > 5 else 300
L = float(sys.argv[6]) if len(sys.argv) > 6 else 5000.0
random.seed(42)
to_ll = Transformer.from_crs(27700, 4326, always_xy=True)

ew = gpd.read_file(bound_p).to_crs(27700)
ew = unary_union(ew.geometry)  # England + Wales only
ew_in = ew.buffer(-500)

def lines(g):
    return list(g.geoms) if g.geom_type.startswith("Multi") else [g]

def groups_from(df, key):
    g = defaultdict(list)
    for k, geom in zip(key, df.geometry):
        if k and geom is not None:
            g[k].extend(lines(geom))
    return g

# Open Rivers names its column watercourse_name (not name1)
wl = gpd.read_file(rivers_p, layer="watercourse_link",
                   columns=["form", "watercourse_name"]).to_crs(27700)
form = wl["form"].astype(str).str.lower()
name = wl["watercourse_name"].where(wl["watercourse_name"].notna(), None)
riv = wl[form.str.contains("inland")]
can = wl[form.str.contains("canal")]
river_groups = groups_from(riv, name[riv.index])
canal_groups = groups_from(can, name[can.index])

# Roads: filter on read (the layer has ~4M links; we only need M, A and B)
rl = gpd.read_file(roads_p, layer="road_link",
                   columns=["road_classification", "road_classification_number"],
                   where="road_classification IN ('Motorway','A Road','B Road')").to_crs(27700)
cls = rl["road_classification"].astype(str)
num = rl["road_classification_number"]
keep = cls.isin(["Motorway", "A Road", "B Road"]) & num.notna()
rd = rl[keep]
road_groups = groups_from(rd, [f"{n}|{c}" for n, c in zip(num[keep], cls[keep])])

def sample(groups, kind, n_target, cap):
    merged = []
    for k, ls in groups.items():
        m = linemerge(MultiLineString(ls))
        for part in lines(m):
            if part.length >= L * 1.05:
                merged.append((k, part))
    random.shuffle(merged)
    out_items, used = [], defaultdict(int)
    weights = [p.length for _, p in merged]
    tries = 0
    while len(out_items) < n_target and tries < n_target * 60 and merged:
        tries += 1
        k, part = random.choices(merged, weights=weights)[0]
        if used[k] >= cap:
            continue
        s0 = random.uniform(0, part.length - L)
        seg = substring(part, s0, s0 + L)
        if seg.length < L * 0.98 or not ew_in.contains(seg):
            continue
        seg = seg.simplify(12)
        pts = [(round(x / 10), round(y / 10)) for x, y in seg.coords]
        ends = LineString([seg.coords[0], seg.coords[-1]]).length or 1
        d = []
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            d += [x1 - x0, y1 - y0]
        mid = seg.interpolate(0.5, normalized=True)
        lon, lat = to_ll.transform(mid.x, mid.y)
        nm, c = (k.split("|") + [""])[:2] if kind == "road" else (k, "")
        out_items.append({"t": kind, "n": nm, "c": c, "s": round(L / ends, 2),
                          "o": [pts[0][0] * 10, pts[0][1] * 10], "d": d,
                          "ll": [round(lon, 4), round(lat, 4)]})
        used[k] += 1
    print(kind, len(out_items), "segments from", len(used), "names")
    return out_items

items = (sample(river_groups, "river", PER, 6) + sample(road_groups, "road", PER, 4)
         + sample(canal_groups, "canal", PER, 10))
random.shuffle(items)
with open(f"{out}/segments.json", "w") as f:
    json.dump({"v": 1, "L": L, "items": items}, f, separators=(",", ":"))

polys = []
for p in lines(ew.simplify(800)):
    if p.area > 2e7:
        polys.append([[round(x / 1000, 1), round(y / 1000, 1)] for x, y in p.exterior.coords])
with open(f"{out}/outline.json", "w") as f:
    json.dump(polys, f, separators=(",", ":"))
print("done")
