"""Area context (woodland, lakes, built-up areas) for each "River, road or canal?" segment.

Usage: python build_rrc_areas.py <segments.json> <OS_Open_Zoomstack.gpkg> <out dir> [chunk=30]

Writes <out>/area/a{i//chunk:02d}.json: per segment, a list of polygons, each
[type, nrings, n1, x0, y0, dx, dy, ..., n2, ...] in 10 m units (BNG), n = points in ring.
type 0 woodland, 1 lake/still water, 2 built-up area. Long thin water (river and canal
channels) and water touching the segment are left out so they don't give the answer away.
Contains OS data (c) Crown copyright, OGL (OS Open Zoomstack).
"""
import json, math, os, sys
import geopandas as gpd
from shapely.geometry import box, LineString

seg_p, zs_p, out = sys.argv[1:4]
CH = int(sys.argv[4]) if len(sys.argv) > 4 else 30
HALF, SIMP, CAP, MIN_A = 4500.0, 15.0, 9000, 4000.0
LAYERS = [("woodland", 0, "type = 'Local'"), ("surfacewater", 1, "type = 'Local'"),
          ("urban_areas", 2, None)]
items = json.load(open(seg_p))["items"]
os.makedirs(f"{out}/area", exist_ok=True)

def polys(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    if hasattr(g, "geoms"): return [p for x in g.geoms for p in polys(x)]
    return []

def ring(coords):
    pts = [(round(x / 10), round(y / 10)) for x, y in coords]
    r = [len(pts), pts[0][0], pts[0][1]]
    for (a, b), (c, d) in zip(pts, pts[1:]):
        r += [c - a, d - b]
    return r

chunk, ci, tot, dropped = [], 0, 0, 0
for i, it in enumerate(items):
    x, y = it["o"]; pts = [(x, y)]
    for k in range(0, len(it["d"]), 2):
        x += it["d"][k] * 10; y += it["d"][k + 1] * 10; pts.append((x, y))
    xs, ys = zip(*pts)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    bb = (cx - HALF, cy - HALF, cx + HALF, cy + HALF); win = box(*bb)
    near = LineString(pts).buffer(30)
    cand = []
    for layer, t, where in LAYERS:
        df = gpd.read_file(zs_p, layer=layer, bbox=bb, where=where, columns=[])
        for g in df.geometry:
            for p in polys(g):
                if t == 1:
                    pp = 4 * math.pi * p.area / (p.length ** 2) if p.length else 0
                    if pp < 0.08 or p.intersects(near):
                        continue
                for q in polys(p.intersection(win).simplify(SIMP)):
                    if q.area < MIN_A: continue
                    rings = [ring(q.exterior.coords)] + [ring(h.coords) for h in q.interiors if h.area > MIN_A]
                    cand.append((q.area, [t, len(rings)] + [v for r in rings for v in r]))
    cand.sort(key=lambda c: -c[0])   # keep the biggest areas when over the cap
    lst, size = [], 0
    for a, e in cand:
        if size + len(e) > CAP: dropped += 1; continue
        lst.append(e); size += len(e)
    tot += size; chunk.append(lst)
    if len(chunk) == CH or i == len(items) - 1:
        fn = f"{out}/area/a{ci:02d}.json"
        with open(fn, "w") as f: json.dump(chunk, f, separators=(",", ":"))
        print(f"chunk {ci}: {os.path.getsize(fn)//1024} KB", flush=True)
        chunk, ci = [], ci + 1
print("done; mean numbers per segment", tot // len(items), "; polygons dropped by cap", dropped)
