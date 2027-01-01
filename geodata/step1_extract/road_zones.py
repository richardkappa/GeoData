"""Road numbering zones: the nine zones that give Great Britain's A roads their first digit.

Worked out from the OS Open Roads, OS Open Rivers and ONS country boundaries already extracted, so run it after
``os_open`` and ``ons_boundaries``. Each zone takes its number from the A road on its anticlockwise edge; zones 1-6
meet in London and 7-9 in Edinburgh. The edges are the A1, A3-A9 and the Thames (between 1 and 2), traced along the
road network. Where a road was renumbered or became a motorway, the trace follows its old line (``bridge`` below);
sea crossings are drawn by hand (``sea``).

Output ``road_numbering_zones/zones.parquet``: ``zone`` (1-9), ``km2`` and the land polygon.
Great Britain only: Northern Ireland, the Isle of Man and the Channel Islands have their own schemes.
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np

from .. import io
from . import source

log = logging.getLogger(__name__)

HUB, BANK, LEITH = (532000, 181500), (532710, 181110), (326960, 675900)   # St Martin's le Grand, Bank, Leith
EDIN, A8_EAST = (325850, 673990), (324679, 673673)                        # Princes Street, and where the A8 starts
NEWBRIDGE = (312000, 672500)
B_ROADS = ["B9080", "B800", "B5061"]                                      # old lines of the A9 and A5
# edge: (points to pass through, its own numbers, bridging roads on its old line)
EDGES = {
    "A1": ([HUB, (526900, 189200), (524600, 196300), (522900, 208500), EDIN], ["A1", "A1(M)"], ["A1000"]),   # via Barnet
    "A3": ([BANK, (465600, 104700)], ["A3"], []),
    "A4": ([HUB, (351619, 178543)], ["A4"], []),
    "A5": ([HUB, (528000, 181150), (224870, 382056)], ["A5"], ["A40", "A5183", "B5061"]),
    "A6": ([(524600, 196300), (508700, 221000), (340270, 555600)], ["A6"], ["A1081"]),
    "A7": ([(340270, 555600), EDIN], ["A7"], []),
    "A8": ([A8_EAST, NEWBRIDGE, (259000, 665000), (227900, 676300), (224300, 677800)], ["A8"], ["M8", "A770"]),
    "A9": ([NEWBRIDGE, (312500, 674650), (300600, 677100), (289000, 680000), (319936, 933473), (338000, 973377)],
           ["A9"], ["B9080", "B800", "A803", "A99"]),                     # the old A9 ends at John o' Groats
    "Leith": ([EDIN, LEITH], ["A900"], []),                               # zones 1 and 9, Edinburgh to the Forth
}
# a point inside each zone; zone 5 is pinched in two where the old A5 and A6 meet at St Albans
SEEDS = {1: [(560000, 230000)], 2: [(560000, 130000)], 3: [(400000, 110000)], 4: [(400000, 220000)],
         5: [(420000, 350000), (523000, 192000)], 6: [(420000, 450000)], 7: [(260000, 600000)],
         8: [(220000, 800000)], 9: [(350000, 800000)]}
# islands inside these boxes: Wight; Portsea and Hayling; Arran, Bute and the Cumbraes
ISLANDS = [(3, (440000, 74000, 467000, 97500)), (2, (462800, 97500, 476000, 105200)), (8, (186000, 615000, 219000, 676000))]
FRAME = (-100000, -100000, 900000, 1400000)


def _tracer(net):
    """trace(points, main, bridge) -> (line, start, end): the cheapest path over the road links."""
    import pandas as pd
    import shapely
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree

    geoms, lens = net.geometry.values, net.geometry.length.values
    code, ids = pd.factorize(np.r_[net["start_node"], net["end_node"]])
    a, b = np.split(code, 2)
    ca = shapely.get_coordinates(shapely.get_point(geoms, 0))
    cb = shapely.get_coordinates(shapely.get_point(geoms, -1))
    pos = np.zeros((len(ids), 2))
    pos[a], pos[b] = ca, cb
    near = cKDTree(pos).query_pairs(1.0, output_type="ndarray")           # some joined links end up to 1 m apart
    lab = connected_components(csr_matrix((np.ones(len(near)), (near[:, 0], near[:, 1])), shape=(len(ids),) * 2),
                               directed=False)[1]
    a, b = lab[a], lab[b]
    n = lab.max() + 1
    pos = np.zeros((n, 2))
    pos[a], pos[b] = ca, cb
    tree = cKDTree(pos)

    def trace(points, main, bridge):
        cost = {**dict.fromkeys(bridge, 1.3), **dict.fromkeys(main, 1)}
        w = np.maximum(lens, .1) * net["num"].map(cost).fillna(6).values
        e = pd.DataFrame({"a": np.r_[a, b], "b": np.r_[b, a], "w": np.r_[w, w], "i": np.tile(np.arange(len(a)), 2)})
        e = e.sort_values("w").drop_duplicates(["a", "b"])
        m = csr_matrix((e["w"], (e["a"], e["b"])), shape=(n, n))
        link = e.set_index(["a", "b"])["i"].to_dict()
        nodes = [tree.query(p)[1] for p in points]
        parts = []
        for s, t in zip(nodes, nodes[1:]):
            prev = dijkstra(m, indices=s, return_predecessors=True)[1]
            while t != s:
                if prev[t] < 0:
                    raise ValueError(f"no road link between {pos[s]} and {pos[t]}")
                parts.append(link[(prev[t], t)])
                t = prev[t]
        joins = [shapely.LineString([c[k], pos[v[k]]]) for k in parts for c, v in ((ca, a), (cb, b))
                 if np.hypot(*(c[k] - pos[v[k]])) > 0]
        return shapely.union_all([shapely.force_2d(geoms[k]) for k in parts] + joins), pos[nodes[0]], pos[nodes[-1]]
    return trace


def _river(riv, name, start, end):
    """Shortest path along the river links: some tidal reaches have no name."""
    import networkx as nx
    import shapely
    area = shapely.box(min(start[0], end[0]) - 3000, min(start[1], end[1]) - 8000,
                       max(start[0], end[0]) + 3000, max(start[1], end[1]) + 8000)
    g = nx.Graph()
    for line, label in zip(riv.geometry, riv["watercourse_name"]):
        if line.intersects(area):
            g.add_edge(*[tuple(np.round(line.coords[j][:2])) for j in (0, -1)],
                       w=line.length * (1 if label == name else 1.5), g=line)
    dist = lambda p: lambda v: np.hypot(v[0] - p[0], v[1] - p[1])
    first = min(g, key=dist(start))
    path = nx.shortest_path(g, first, min(nx.node_connected_component(g, first), key=dist(end)), "w")
    return shapely.force_2d(shapely.union_all([g[u][v]["g"] for u, v in zip(path, path[1:])]))


def _ends(line):
    """Westernmost and easternmost points."""
    import shapely
    c = shapely.get_coordinates(line)
    return c[c[:, 0].argmin()], c[c[:, 0].argmax()]


def zone_polygons(roads, rivers, land):
    """The nine zones as land polygons (a GeoDataFrame with ``zone``)."""
    import geopandas as gpd
    import shapely
    from shapely.ops import polygonize

    trace = _tracer(roads)
    t = {k: trace(*v) for k, v in EDGES.items()}
    thames = _river(rivers, "River Thames", (530477, 179905), (585995, 181592))
    eden = _river(rivers, "River Eden", (341551, 556738), (317637, 564027))
    sea = [
        [t["A1"][1], (532000, 181400), t["A3"][1]],                       # Cheapside
        [t["A1"][2], t["A8"][1]],                                         # Princes Street
        [_ends(thames)[1], (600000, 181500), (640000, 182000), (900000, 182000)],                    # Thames estuary
        [t["Leith"][2], (326700, 677500), (335000, 684000), (350000, 690000), (900000, 690000)],     # Firth of Forth
        [t["A3"][2], (464300, 104300), (462800, 103200), (462000, 101500), (462700, 99700), (462900, 98800),
         (468000, 94000), (471000, 80000), (471000, -100000)],            # Portsmouth Harbour: the city is in zone 2
        [t["A4"][2], (350000, 178900), (330000, 172500), (310000, 160500), (290000, 156000), (250000, 158000),
         (-100000, 158000)],                                              # Bristol Channel
        [t["A5"][2], (224500, 384000), (200000, 400000), (-100000, 400000)],                         # Irish Sea
        [_ends(eden)[0], (312000, 560500), (300000, 550000), (285000, 543000), (240000, 515000),
         (-100000, 500000)],                                              # Solway Firth
        [t["A8"][2], (224000, 678300), (221000, 678000), (217300, 672000), (216700, 667000), (219300, 661500),
         (219400, 657000), (217000, 654500), (215500, 645000), (205000, 620000), (190000, 590000),
         (-100000, 590000)],                                              # Firth of Clyde
        [t["A9"][2], (338050, 974000), (330000, 981000), (312000, 984000), (300000, 1000000), (300000, 1400000)],
        [_ends(eden)[1], t["A7"][1]],                                     # the Eden to the A7 in Carlisle
    ]
    lines = [v[0] for v in t.values()] + [thames, eden] + [shapely.LineString(s) for s in sea]
    faces = list(polygonize(shapely.union_all(lines + [shapely.box(*FRAME).boundary])))

    parts, spare = defaultdict(list), []
    for f in faces:
        z = {k for k, pts in SEEDS.items() if any(f.contains(shapely.Point(p)) for p in pts)}
        if len(z) > 1:
            raise ValueError(f"zones {sorted(z)} run together: an edge has a gap")
        (parts[z.pop()] if z else spare).append(f)
    if set(parts) != set(SEEDS):
        raise ValueError(f"zones missing: {sorted(set(SEEDS) - set(parts))}")
    zones = {k: shapely.union_all(v) for k, v in parts.items()}
    for f in spare:                                                       # small loops at junctions
        if f.area > 2e6:
            raise ValueError(f"unexpected gap of {f.area / 1e6:.0f} km² at {f.centroid}")
        k = max(zones, key=lambda z: zones[z].boundary.intersection(f.boundary).length)
        zones[k] = zones[k].union(f)

    out = defaultdict(list)
    for p in land.geoms:                                                  # islands go whole into one zone
        if p.area < 1e10 and not (p.area > 1e7 and t["A5"][0].crosses(p)):      # the A5 splits Anglesey
            bounds = shapely.box(*p.bounds)
            z = next((z for z, bb in ISLANDS if shapely.box(*bb).contains(bounds)), None)
            if z is None and p.area > 1e7:
                z = max(zones, key=lambda k: zones[k].intersection(p).area)
            elif z is None:
                z = min(zones, key=lambda k: zones[k].distance(p.representative_point()))
            out[z].append(p)
            continue
        for z, f in zones.items():
            part = p.intersection(f)
            if not part.is_empty:
                out[z].append(part)
    return gpd.GeoDataFrame({"zone": np.arange(1, 10, dtype="int8")},
                            geometry=[shapely.union_all(out[z]) for z in range(1, 10)], crs=27700)


@source("road_numbering_zones", order=90, keys=["geometry"],
        description="Road numbering zones 1-9 (Great Britain), worked out from OS Open Roads")
def road_numbering_zones(settings, params):
    import geopandas as gpd
    import shapely
    out = settings.out("road_numbering_zones") / "zones.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    base = settings.out_dir
    roads = gpd.read_parquet(base / "os_open" / "openroads__road_link.parquet",
                             columns=["road_classification_number", "start_node", "end_node", "geometry"],
                             filters=[[("road_classification", "in", ["A Road", "Motorway"])],
                                      [("road_classification_number", "in", B_ROADS)]])
    roads = roads.rename(columns={"road_classification_number": "num"}).reset_index(drop=True)
    rivers = gpd.read_parquet(base / "os_open" / "openrivers__watercourse_link.parquet",
                              columns=["watercourse_name", "form", "geometry"])
    rivers = rivers[rivers["watercourse_name"].isin(["River Thames", "River Eden"]) | rivers["form"].eq("tidalRiver")]
    c = gpd.read_parquet(base / "ons_boundaries" / "countries.parquet").to_crs(27700)
    land = shapely.union_all(c[c["ctry25nm"] != "Northern Ireland"].geometry.values)

    g = zone_polygons(roads, rivers, land)
    g["km2"] = (g.area / 1e6).round(1)
    log.info("road_numbering_zones: km² by zone: %s", ", ".join(f"{z} {a:,.0f}" for z, a in zip(g["zone"], g["km2"])))
    io.write_gdf(g[["zone", "km2", "geometry"]], out)
    return [out]
