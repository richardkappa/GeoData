"""Nearby lines for each "River, road or canal?" segment.

Usage: python build_rrc_context.py <segments.json> <OS Open Rivers gpkg> <OS Open Roads gpkg> <out dir> [chunk=30]

For segment i writes its context into <out>/ctx/c{i//chunk:02d}.json, a list (one entry per
segment in the chunk) of lines; each line = [type, x0, y0, dx1, dy1, ...] in 10 m units (BNG),
type 0 river/stream, 1 road, 2 canal. Window: square of half-size HALF around the segment's
bounding-box centre. Contains OS data (c) Crown copyright, OGL.
"""
import json, os, sys
import geopandas as gpd
from shapely.geometry import box
from shapely.ops import linemerge

seg_p, rivers_p, roads_p, out = sys.argv[1:5]
CH = int(sys.argv[5]) if len(sys.argv) > 5 else 30
HALF = 4500.0          # m: covers the frame on screens up to about 1.5:1
SIMP = 15.0            # m
CAP = 7000             # max numbers per segment; minor roads dropped first
MAJOR = {"Motorway", "A Road", "B Road"}
MINOR = {"Classified Unnumbered", "Unclassified"}
items = json.load(open(seg_p))["items"]
os.makedirs(f"{out}/ctx", exist_ok=True)

def parts(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "LineString": return [g]
    if hasattr(g, "geoms"): return [p for x in g.geoms for p in parts(x)]
    return []

def enc(t, line):
    pts = [(round(x / 10), round(y / 10)) for x, y in line.coords]
    if len(pts) < 2: return None
    r = [t, pts[0][0], pts[0][1]]
    for (a, b), (c, d) in zip(pts, pts[1:]):
        r += [c - a, d - b]
    return r

def collect(df, t, win):
    if df is None or len(df) == 0: return []
    g = linemerge([p for geom in df.geometry for p in parts(geom.intersection(win))])
    out_ = []
    for p in parts(g):
        p = p.simplify(SIMP)
        if p.length < 60: continue
        e = enc(t, p)
        if e: out_.append(e)
    return out_

chunk, ci, n_total, dropped = [], 0, 0, 0
for i, it in enumerate(items):
    x, y = it["o"]; xs, ys = [x], [y]
    for k in range(0, len(it["d"]), 2):
        x += it["d"][k] * 10; y += it["d"][k + 1] * 10; xs.append(x); ys.append(y)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    bb = (cx - HALF, cy - HALF, cx + HALF, cy + HALF); win = box(*bb)
    wl = gpd.read_file(rivers_p, layer="watercourse_link", bbox=bb, columns=["form"])
    form = wl["form"].astype(str)
    rd = gpd.read_file(roads_p, layer="road_link", bbox=bb, columns=["road_classification"])
    cls = rd["road_classification"].astype(str)
    lines = (collect(wl[form.isin(["inlandRiver", "tidalRiver"])], 0, win)
             + collect(wl[form == "canal"], 2, win)
             + collect(rd[cls.isin(MAJOR)], 1, win))
    minor = collect(rd[cls.isin(MINOR)], 1, win)
    size = sum(len(l) for l in lines)
    minor.sort(key=len, reverse=True)   # keep the longest minor roads first
    for l in minor:
        if size + len(l) > CAP: dropped += 1; continue
        lines.append(l); size += len(l)
    n_total += size
    chunk.append(lines)
    if len(chunk) == CH or i == len(items) - 1:
        with open(f"{out}/ctx/c{ci:02d}.json", "w") as f:
            json.dump(chunk, f, separators=(",", ":"))
        print(f"chunk {ci}: {len(chunk)} segments, {os.path.getsize(f'{out}/ctx/c{ci:02d}.json')//1024} KB", flush=True)
        chunk, ci = [], ci + 1
print("done; mean numbers per segment", n_total // len(items), "; minor roads dropped", dropped)
