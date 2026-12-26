"""Section 3 driver: compute the configured feature groups for every postcode."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .. import io
from ..postcode import POSTCODE_KEY
from . import adjacency, nearest, network, police_cover, terrain, trends
from .data import Points, Spine, load_geoms, load_points, load_spine
from .grid import Grid, disc_cells, disc_sums

log = logging.getLogger(__name__)


class Features:
    def __init__(self, spine: Spine):
        self.spine = spine
        self.cols: dict[str, np.ndarray | pa.Array] = {}
        self.dict_rows: list[tuple[str, str, str]] = []

    def add(self, name: str, values, group: str, note: str = ""):
        v = values
        if isinstance(v, np.ndarray) and v.dtype.kind == "f":
            v = pa.array(v, mask=~np.isfinite(v))
        self.cols[name] = v
        self.dict_rows.append((name, group, note))

    def table(self) -> pa.Table:
        t = pa.table({POSTCODE_KEY: self.spine.postcode, **self.cols})
        from ..step2_collate import enforce_primary_key
        return enforce_primary_key(t)

    def dictionary(self) -> pa.Table:
        from ..descriptions import fill
        cols = list(zip(*self.dict_rows)) if self.dict_rows else [[]] * 3
        if self.dict_rows:   # blank notes filled from config/column_descriptions.yaml
            cols[2] = fill(list(cols[0]), list(cols[2]))
        return pa.table(cols, names=["column", "group", "note"])


def _r(r) -> str:
    r = int(r)
    return f"{r // 1000}km" if r % 1000 == 0 else f"{r}m"


# ------------------------------------------------------------- denominators
def postcode_population(full: Spine) -> dict[str, np.ndarray]:
    """Residents / households per postcode: each output area's census total
    shared across its live postcodes in proportion to their addresses (UPRNs);
    equally when the OA has no address counts. Addresses = UPRN count."""
    t = full.table
    n = t.num_rows
    live = t["live"].to_numpy(zero_copy_only=False) if "live" in t.column_names else np.ones(n, bool)
    uprn = pc.fill_null(t["uprn_count"], 0).to_numpy().astype("f8") if "uprn_count" in t.column_names \
        else np.ones(n)
    uprn = np.where(live, uprn, 0)
    out = {"addresses": uprn}
    if "oa21cd" not in t.column_names:
        return out
    enc = pc.dictionary_encode(pc.fill_null(t["oa21cd"], "")).combine_chunks()
    g = enc.indices.to_numpy()
    sum_u = np.bincount(g, weights=uprn)
    n_live = np.bincount(g, weights=live.astype("f8"))
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(sum_u[g] > 0, uprn / sum_u[g], np.where(live, 1.0 / n_live[g], 0.0))
    for name, col in (("residents", "ts001_total"), ("households", "ts017_total_all_household_spaces")):
        if col in t.column_names:
            tot = pc.cast(t[col], pa.float64()).to_numpy(zero_copy_only=False)
            out[name] = np.nan_to_num(tot * share)
    return out


def area_population(full: Spine, area_col: str, value: np.ndarray) -> pa.Table:
    t = full.table
    enc = pc.dictionary_encode(t[area_col]).combine_chunks()
    g = enc.indices.to_numpy(zero_copy_only=False)
    valid = pc.is_valid(t[area_col]).to_numpy(zero_copy_only=False)
    tot = np.bincount(g[valid], weights=value[valid], minlength=len(enc.dictionary))
    return pa.table({area_col: enc.dictionary, "pop": tot})


def _outside(sp, countries) -> np.ndarray | None:
    """True for postcodes outside `countries` (first letter of ctry26cd: E, W, S, N), or None if not set."""
    if not countries or "ctry26cd" not in sp.table.column_names:
        return None
    first = pc.utf8_slice_codeunits(pc.cast(sp.table["ctry26cd"], pa.string()), 0, 1)
    return ~pc.fill_null(pc.is_in(first, pa.array(countries)), False).to_numpy(zero_copy_only=False)


# ------------------------------------------------------------------ groups
def _load_counted(data_dir, spec, full, cover, columns=(), bbox=None):
    """load_points, less the crimes that police.uk gaps make incomparable (police_cover.py)."""
    crimes = cover is not None and police_cover.is_police(spec)
    P = load_points(data_dir, spec, full, columns=[*columns, *(["falls_within"] if crimes else [])], bbox=bbox)
    if crimes:
        k = police_cover.covered_points(cover, P, full, police_cover.crime_type(spec))
        P = Points(P.x[k], P.y[k], P.table.filter(pa.array(k)))
    return P


def _blank(sp, spec, cover) -> np.ndarray | None:
    """True for postcodes the points say nothing about: outside their source's countries, or no police data."""
    blank = _outside(sp, spec.get("countries"))
    if cover is not None and police_cover.is_police(spec):
        none = ~cover.mask(sp.table["lad26cd"], kind=police_cover.crime_type(spec))
        blank = none if blank is None else blank | none
    return blank


def run_densities(F: Features, cfg, data_dir, full, grid, bbox_pad, pop, cover=None):
    """Counts of each point dataset (and denominators) within each radius."""
    d = cfg.get("densities") or {}
    radii = d.get("radii", [1000, 5000])
    sp = F.spine
    counts = {}
    for name in d.get("points", []):
        spec = cfg["points"][name]
        try:
            P = _load_counted(data_dir, spec, full, cover, bbox=bbox_pad)
        except FileNotFoundError as e:
            log.warning("density %s skipped: %s", name, e)
            continue
        # weight: sum a column instead of counting points (e.g. spill hours of storm overflows)
        w = pc.cast(P.table[spec["weight"]], pa.float64()).to_numpy(zero_copy_only=False) if spec.get("weight") else None
        res = disc_sums(grid.bin_points(P.x, P.y, w), grid, sp.x, sp.y, radii)
        blank = _blank(sp, spec, cover)   # points' source does not cover these postcodes
        for r, v in res.items():
            if w is not None:
                v = np.round(v, 1)
            if blank is not None:
                v = np.where(blank, np.nan, v.astype("f8"))
            what = f"sum of {spec['weight']} of {spec['file'].split('/')[0]}" if w is not None else name
            F.add(f"{name}_within_{_r(r)}", v, "density", spec.get("what", what) + f" within {r} m")
            counts[(name, r)] = v
    for name in d.get("denominators", ["residents", "households", "addresses"]):
        if name not in pop:
            continue
        ok = np.isfinite(full.x)
        res = disc_sums(grid.bin_points(full.x[ok], full.y[ok], pop[name][ok]), grid, sp.x, sp.y, radii)
        for r, v in res.items():
            F.add(f"{name}_within_{_r(r)}", np.round(v, 1), "density", f"estimated {name} within {r} m")
            counts[(name, r)] = v
        if cover is not None:       # the people crimes can be counted for, to divide crimes by
            crimes = [cfg["points"].get(s["numerator"], {}) for s in cfg.get("rates") or [] if s["denominator"] == name]
            kinds = {police_cover.crime_type(s) for s in crimes if police_cover.is_police(s)}
            for kind in kinds:
                k = ok & cover.mask(full.table["lad26cd"], kind=kind)
                there = disc_sums(grid.bin_points(full.x[k], full.y[k], pop[name][k]), grid, sp.x, sp.y, radii)
                for r, v in there.items():
                    counts[(f"{name}, police {kind}", r)] = v
    # distinct: how many of a list of point sets have at least one point within the radius (e.g. brands)
    for name, spec in (d.get("distinct") or {}).items():
        r = spec.get("radius", radii[-1])
        have = [counts[(p, r)] for p in spec["points"] if (p, r) in counts]
        if len(have) < len(spec["points"]):
            log.warning("distinct %s skipped: needs every point set in densities.points at radius %s", name, r)
            continue
        v = np.sum([c > 0 for c in have], axis=0).astype("f8")
        blank = np.any([~np.isfinite(c) for c in have], axis=0)   # blank where any set is blank
        v[blank] = np.nan
        F.add(f"{name}_within_{_r(r)}", v, "density",
              f"number of {spec.get('what', name)} with a store within {r} m")
    return counts, radii


def run_rates(F: Features, cfg, counts, radii):
    for spec in cfg.get("rates", []) or []:
        num, den, per = spec["numerator"], spec["denominator"], spec.get("per", 1000)
        for r in radii:
            a, b = counts.get((num, r)), counts.get((den, r))
            crimes = (cfg.get("points") or {}).get(num, {})
            if police_cover.is_police(crimes):
                b = counts.get((f"{den}, police {police_cover.crime_type(crimes)}", r), b)
            if a is None or b is None:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                v = np.where(b >= spec.get("min_denominator", 50), per * a / b, np.nan)
            F.add(f"{spec['name']}_{_r(r)}", np.round(v, 3), "rate",
                  f"{num} per {per} {den} within {r} m (null if fewer than {spec.get('min_denominator', 50)} {den})")


def run_nearest(F: Features, cfg, data_dir, full, bbox_pad):
    nc = cfg.get("nearest") or {}
    sp = F.spine
    step = nc.get("line_step_m", 25)
    for name in nc.get("points", []):
        try:  # not clipped: the nearest target may be far away (airports, ferries)
            P = load_points(data_dir, cfg["points"][name], full)
        except FileNotFoundError as e:
            log.warning("nearest %s skipped: %s", name, e)
            continue
        d, _ = nearest.nearest_points(sp.x, sp.y, P.x, P.y)
        blank = _outside(sp, cfg["points"][name].get("countries"))
        if blank is not None:
            d = np.where(blank, np.nan, d)
        F.add(f"dist_{name}_m", np.round(d, 1), "nearest", f"straight-line metres to nearest {name}")
        if nc.get("second_nearest") and name in nc["second_nearest"] and len(P.x) > 1:
            d2, _ = nearest.nearest_points(sp.x, sp.y, P.x, P.y, k=2)
            if blank is not None:
                d2[blank] = np.nan
            F.add(f"dist_{name}_2nd_m", np.round(d2[:, 1], 1), "nearest",
                  f"metres to the second-nearest {name} (choice / resilience)")
    for name, spec in (nc.get("lines") or {}).items():
        try:
            geoms = _coast(data_dir, spec, bbox_pad) if spec.get("coast") else load_geoms(data_dir, spec, bbox_pad)
        except FileNotFoundError as e:
            log.warning("nearest %s skipped: %s", name, e)
            continue
        d, _, _ = nearest.nearest_lines(sp.x, sp.y, geoms, step)
        blank = _outside(sp, spec.get("countries"))
        if blank is not None:
            d = np.where(blank, np.nan, d)
        F.add(f"dist_{name}_m", np.round(d, 0), "nearest", f"metres to nearest {name} (lines sampled every {step} m)")
    for name, spec in (nc.get("polygons") or {}).items():
        try:
            geoms = load_geoms(data_dir, spec, bbox_pad)
        except FileNotFoundError as e:
            log.warning("nearest %s skipped: %s", name, e)
            continue
        d = nearest.nearest_polygons(sp.x, sp.y, geoms, step)
        blank = _outside(sp, spec.get("countries"))   # e.g. Natural England layers: England only
        if blank is not None:
            d = np.where(blank, np.nan, d)
        F.add(f"dist_{name}_m", np.round(d, 0), "nearest", f"metres to nearest {name} (0 = inside)")


def _coast(data_dir, spec, bbox):
    """Coastline = boundary of the dissolved UK country polygons.
    Caveat: the Northern Ireland / Ireland land border is included."""
    import shapely
    geoms = load_geoms(data_dir, {"file": spec.get("file", "ons_boundaries/countries.parquet")})
    line = shapely.boundary(shapely.union_all(geoms))
    parts = shapely.get_parts(line)
    if bbox is not None:
        box = shapely.box(*bbox)
        parts = parts[shapely.intersects(parts, box)]
    return parts


def run_landcover(F: Features, cfg, data_dir, grid, bbox_pad):
    lc = cfg.get("landcover") or {}
    sp = F.spine
    radii = lc.get("radii", [500, 2000])
    for name, spec in (lc.get("layers") or {}).items():
        if spec.get("cells"):   # a table of squares with an area column: area / cell area = cover fraction
            f = data_dir / "1_extract" / spec["file"]
            if not f.exists():
                log.warning("landcover %s skipped: %s missing", name, spec["file"])
                continue
            flt = None   # optional filter, e.g. {crop: wheat}: only those squares / hexagons count
            for k, v in (spec.get("filter") or {}).items():
                e = pc.field(k).isin(v if isinstance(v, list) else [v])
                flt = e if flt is None else flt & e
            c = pq.read_table(f, columns=["easting", "northing", spec.get("value", "area_m2")], filters=flt)
            frac = c[spec.get("value", "area_m2")].to_numpy(zero_copy_only=False).astype("f8") / grid.res ** 2
            cov = np.minimum(grid.bin_points(c["easting"].to_numpy(), c["northing"].to_numpy(), frac), 1.0)
        else:
            try:
                geoms = load_geoms(data_dir, spec, bbox_pad)
            except FileNotFoundError as e:
                log.warning("landcover %s skipped: %s", name, e)
                continue
            cov = grid.coverage(geoms)
        res = disc_sums(cov, grid, sp.x, sp.y, spec.get("radii", radii))   # a layer may set its own radii
        blank = _outside(sp, spec.get("countries"))   # countries: [E] blanks postcodes elsewhere
        for r, v in res.items():
            v = np.round(v / disc_cells(r, grid.res), 3)
            if blank is not None:
                v[blank] = np.nan
            F.add(f"share_{name}_{_r(r)}", v, "landcover",
                  f"share of land within {r} m that is {spec.get('what', name)} ({grid.res:g} m grid)")
    for name, spec in (lc.get("road_density") or {}).items():
        try:
            geoms = load_geoms(data_dir, spec, bbox_pad)
        except FileNotFoundError as e:
            log.warning("road density %s skipped: %s", name, e)
            continue
        lengths = grid.line_length(geoms)
        res = disc_sums(lengths, grid, sp.x, sp.y, radii)
        blank = _outside(sp, spec.get("countries"))
        for r, v in res.items():
            if blank is not None:
                v = np.where(blank, np.nan, v)
            area_km2 = disc_cells(r, grid.res) * grid.res ** 2 / 1e6
            F.add(f"{name}_km_per_km2_{_r(r)}", np.round(v / 1000 / area_km2, 3), "landcover",
                  f"km of {name} per km² within {r} m")


def run_network(F: Features, cfg, data_dir, full, bbox_pad):
    nw = cfg.get("network") or {}
    if not nw:
        return
    path = data_dir / "1_extract" / nw.get("roads", "os_open/openroads__road_link.parquet")
    if not path.exists():
        log.warning("network skipped: %s missing (enable OpenRoads in 1_extract.yaml)", path.name)
        return
    sp = F.spine
    g = network.load_roads(path, bbox_pad)
    walk = nw.get("walk") or {}
    max_hop = float(nw.get("max_hop_m", 10000))     # postcodes further than this from any road junction: blank
    if walk:
        speed = walk.get("speed_kmh", 4.8) / 3.6
        mask = ~np.isin(g.cls, walk.get("exclude_classes", ["Motorway"]))
        for name in walk.get("targets", []):
            try:
                P = load_points(data_dir, cfg["points"][name], full, bbox=bbox_pad)
            except FileNotFoundError as e:
                log.warning("walk %s skipped: %s", name, e)
                continue
            with io.Timer(f"walk to {name}"):
                d = network.nearest_via_network(g, g.length, mask, P.x, P.y, sp.x, sp.y,
                                                limit=walk.get("max_m", 20000), max_hop_m=max_hop)
            F.add(f"walk_{name}_m", np.round(d, 0), "network", f"walking distance (m) to nearest {name}")
            F.add(f"walk_{name}_min", np.round(d / speed / 60, 1), "network",
                  f"walking time (min at {walk.get('speed_kmh', 4.8)} km/h) to nearest {name}")
        for name, minutes in (walk.get("count_within_min") or {}).items():
            try:
                P = load_points(data_dir, cfg["points"][name], full, bbox=bbox_pad)
            except FileNotFoundError:
                continue
            if len(P.x) > walk.get("max_count_targets", 20000):
                log.warning("walk count %s skipped: %d targets is too many for per-target searches",
                            name, len(P.x))
                continue
            with io.Timer(f"count {name} within {minutes} min walk"):
                c = network.count_within_network(g, g.length, mask, P.x, P.y, sp.x, sp.y,
                                                 limit=minutes * 60 * speed)
            blank = _outside(sp, cfg["points"][name].get("countries"))
            if blank is not None:
                c = np.where(blank, np.nan, c)
            F.add(f"{name}_within_{minutes}min_walk", c, "network", f"{name} reachable within {minutes} min walk")
    drive = nw.get("drive") or {}
    if drive:
        speeds = {**network.DEFAULT_SPEEDS, **(drive.get("speeds_kmh") or {})}
        v = np.array([speeds.get(c, 25) for c in g.cls], dtype="f8") / 3.6
        secs = g.length / v
        hop = drive.get("hop_speed_kmh", 20) / 3.6
        for name in drive.get("targets", []):
            try:
                P = load_points(data_dir, cfg["points"][name], full, bbox=bbox_pad)
            except FileNotFoundError as e:
                log.warning("drive %s skipped: %s", name, e)
                continue
            with io.Timer(f"drive to {name}"):
                s = network.nearest_via_network(g, secs, None, P.x, P.y, sp.x, sp.y, hop_speed=hop,
                                                limit=drive.get("max_min", 180) * 60, max_hop_m=max_hop)
            F.add(f"drive_{name}_min", np.round(s / 60, 1), "network",
                  f"free-flow drive time (min) to nearest {name}")
    return g


def people_estimate(full: Spine, kind: str = "residents") -> np.ndarray:
    """Residents (or households) per postcode on the full spine: the census output-area total shared by
    addresses (postcode_population); where there is no census (Scotland, Northern Ireland) addresses times
    the England and Wales people-per-address ratio, or a typical postcode where there is no address count."""
    pop = postcode_population(full)
    col = {"residents": "ts001_total", "households": "ts017_total_all_household_spaces"}[kind]
    t = full.table
    n = t.num_rows
    live = t["live"].to_numpy(zero_copy_only=False) if "live" in t.column_names else np.ones(n, bool)
    v = pop.get(kind, np.zeros(n)).astype("f8")
    addr = pop["addresses"]
    known = (np.isfinite(pc.cast(t[col], pa.float64()).to_numpy(zero_copy_only=False)) if col in t.column_names
             else np.zeros(n, bool)) & live
    ratio = v[known].sum() / max(addr[known].sum(), 1)
    per_pc = v[known].mean() if known.any() else 0.0
    est = np.where(addr > 0, addr * ratio, per_pc)
    return np.where(known, v, np.where(live, est, 0.0))


def run_reach(F: Features, cfg, data_dir, full, g, bbox, cover=None):
    """Points reachable over the road network within N minutes' drive or walk of every postcode - a count,
    or the sum of a weight column - for each measure under `network.reach.measures` (see
    3_features/reach.py). Measures with the same mode and time limit share one set of searches. The
    per-500 m-square values go to 3_features/reach_cells_<mode>_<N>min.parquet (used for the maps)."""
    nw = cfg.get("network") or {}
    rc = nw.get("reach") or {}
    measures = rc.get("measures") or {}
    if not measures or g is None:
        return
    from collections import defaultdict
    from scipy.spatial import cKDTree
    from . import reach
    walk = nw.get("walk") or {}
    walk_kmh = float(walk.get("speed_kmh", 4.8))
    speeds = {**network.DEFAULT_SPEEDS, **((nw.get("drive") or {}).get("speeds_kmh") or {})}
    sp = F.spine
    x, y = np.asarray(sp.x, dtype="f8"), np.asarray(sp.y, dtype="f8")
    ok = np.isfinite(x) & np.isfinite(y)
    groups = defaultdict(list)
    for name, m in measures.items():
        if m.get("mode") not in ("drive", "walk"):
            log.warning("reach %s skipped: mode must be drive or walk", name)
            continue
        groups[(m["mode"], int(m.get("minutes", 30)))].append((name, m))
    out_dir = data_dir / "3_features"
    out_dir.mkdir(parents=True, exist_ok=True)
    for (mode, minutes), ms in groups.items():
        if mode == "drive":
            secs = g.length / (np.array([speeds.get(k, 25) for k in g.cls], dtype="f8") / 3.6)
            mask, top = None, max(speeds.values())
            how = "drive at typical free-flow speeds by road class"
        else:
            secs = g.length / (walk_kmh / 3.6)
            mask = ~np.isin(g.cls, walk.get("exclude_classes", ["Motorway"]))
            top = walk_kmh
            how = f"walk at {walk_kmh:g} km/h (motorways excluded)"
        u, v, s = reach.simple_edges(g.u, g.v, secs, mask)
        nodes = np.unique(np.r_[u, v])
        tree = cKDTree(g.node_xy[nodes])
        cols, names, notes = [], [], []
        for name, m in ms:
            if m.get("population"):      # people: every postcode, weighted by its residents / households
                px, py = np.asarray(full.x, dtype="f8"), np.asarray(full.y, dtype="f8")
                w = people_estimate(full, m["population"])
                if m.get("covered_by") and cover is not None:    # only where these crimes are counted
                    kind = police_cover.crime_type(cfg["points"][m["covered_by"]])
                    w = np.where(cover.mask(full.table["lad26cd"], kind=kind), w, 0.0)
                good = np.isfinite(px) & np.isfinite(py) & (w > 0)
                P = type("P", (), {"x": px[good], "y": py[good]})
                w = w[good]
                wcol = None
                snap = float(m.get("snap_m", 2000))   # rural postcodes can be well away from a junction
            else:
                try:
                    wcol = m.get("weight")
                    P = _load_counted(data_dir, cfg["points"][m["points"]], full, cover,
                                      columns=[wcol] if wcol else (), bbox=bbox)
                except (FileNotFoundError, KeyError) as e:
                    log.warning("reach %s skipped: %s", name, e)
                    continue
                w = (pc.cast(P.table[wcol], pa.float64()).fill_null(0).to_numpy() if wcol else np.ones(len(P.x)))
                snap = float(m.get("snap_m", rc.get("snap_m", 200)))
            nw_, placed = reach.node_weights(tree, nodes, P.x, P.y, w, g.n, snap)
            log.info("reach %s: %s of %s points placed on the road network", name, f"{placed:,}", f"{len(P.x):,}")
            cols.append(nw_); names.append(name)
            what = m.get("what") or (m.get("population") if m.get("population") else
                                     f"total {wcol} of {m['points']}" if wcol else m["points"].replace("_", " "))
            notes.append(m.get("note") or f"{what} on roads reachable within {minutes} minutes' {how}; worked out "
                                          f"from the {float(rc.get('cell_m', 500)):g} m grid square containing the postcode")
        if not cols:
            continue
        with io.Timer(f"reach: {mode} {minutes} min ({', '.join(names)})"):
            vals, cell_vals, cells = reach.reach_sums(
                g.node_xy, u, v, s, np.column_stack(cols), x[ok], y[ok], minutes=minutes, top_kmh=top, nodes=nodes,
                cell_m=float(rc.get("cell_m", 500)), tile_m=float(rc.get("tile_m", 20000)),
                workers=rc.get("workers"), label=f"reach {mode} {minutes} min")
        for k, (name, note) in enumerate(zip(names, notes)):
            col = np.full(len(x), np.nan)
            col[ok] = vals[:, k]
            # blank where the points' source has no coverage
            spec = (cfg.get("points") or {}).get(measures[name].get("points"), {})
            blank = _blank(sp, {**spec, "countries": measures[name].get("countries")}, cover)
            if blank is not None:
                col[blank] = np.nan
            F.add(name, col, "network", note)
            cells[name] = cell_vals[:, k]
        pq.write_table(pa.table(cells), out_dir / f"reach_cells_{mode}_{minutes}min.parquet")
    # per head: a reach measure divided by the people within the same reach (`per_head:` in the config)
    for name, ph in (rc.get("per_head") or {}).items():
        of, per = ph.get("of"), ph.get("per")
        if of not in F.cols or per not in F.cols:
            log.warning("reach per head %s skipped: needs %s and %s", name, of, per)
            continue
        num = np.asarray(pa.array(F.cols[of]).to_numpy(zero_copy_only=False), dtype="f8")
        den = np.asarray(pa.array(F.cols[per]).to_numpy(zero_copy_only=False), dtype="f8")
        scale = float(ph.get("scale", 1000))
        with np.errstate(invalid="ignore", divide="ignore"):
            val = np.where(den >= float(ph.get("min_population", 1000)), num / den * scale, np.nan)
        F.add(name, np.round(val, 3), "network",
              ph.get("note") or f"{of} per {scale:,.0f} people within the same reach ({per})")
    # spread: standard deviation of a value over the points within the same reach, from reach measures of the
    # value's sum, the sum of its square and the point count (`spread:` in the config; blank below min_n points)
    for name, sd in (rc.get("spread") or {}).items():
        need = [sd.get("sum"), sd.get("sum_sq"), sd.get("count")]
        if any(c not in F.cols for c in need):
            log.warning("reach spread %s skipped: needs %s", name, ", ".join(map(str, need)))
            continue
        s1, s2, n = (np.asarray(pa.array(F.cols[c]).to_numpy(zero_copy_only=False), dtype="f8") for c in need)
        with np.errstate(invalid="ignore", divide="ignore"):
            var = np.where(n >= float(sd.get("min_n", 3)), s2 / n - (s1 / n) ** 2, np.nan)
        F.add(name, np.round(np.sqrt(np.clip(var, 0, None)), 2), "network",
              sd.get("note") or f"standard deviation of {sd.get('what', 'the value')} over the points within the same reach")
    for name, m in measures.items():        # only needed for a per head rate: not a feature of its own
        if m.get("hidden") and F.cols.pop(name, None) is not None:
            F.dict_rows = [r for r in F.dict_rows if r[0] != name]


def run_water(F: Features, cfg, data_dir, full, bbox_pad, tif):
    w = cfg.get("water") or {}
    rivers = w.get("height_above")
    if not rivers or tif is None:
        return
    sp = F.spine
    try:
        geoms = load_geoms(data_dir, rivers, bbox_pad)
    except FileNotFoundError as e:
        log.warning("height above river skipped: %s", e)
        return
    d, pts, i = nearest.nearest_lines(sp.x, sp.y, geoms, w.get("step_m", 25))
    ok = i >= 0
    river_h = np.full(sp.n, np.nan)
    river_h[ok] = terrain.heights_at(tif, pts[i[ok], 0], pts[i[ok], 1])
    elev = F.cols.get("elevation_m")
    elev = elev.to_numpy(zero_copy_only=False) if isinstance(elev, pa.Array) else elev
    if elev is None:
        elev = terrain.heights_at(tif, sp.x, sp.y)
    above = np.asarray(elev, dtype="f8") - river_h
    low = w.get("low_lying", {"height_m": 3, "within_m": 500})
    is_low = (above < low["height_m"]) & (d < low["within_m"])
    blank = _outside(sp, rivers.get("countries"))
    if blank is None:
        blank = np.zeros(sp.n, bool)
    F.add("height_above_nearest_river_m", np.round(np.where(blank, np.nan, above), 1), "water",
          "elevation minus elevation of the nearest watercourse point (low values near rivers = flood-prone)")
    F.add("low_lying_near_river", pa.array(is_low, mask=blank),
          "water", f"within {low['within_m']} m of a watercourse and under {low['height_m']} m above it")


def run_terrain(F: Features, cfg, data_dir):
    tc = cfg.get("terrain") or {}
    if not tc:
        return None
    tif = data_dir / "1_extract" / "os_open" / "terrain50.tif"
    if not tif.exists():
        zs = sorted((data_dir / "1_raw" / "os_open").glob("terr50*.zip"))
        z = zs[0] if zs else None
        if z is None:
            log.warning("terrain skipped: download Terrain50 (os_open products) first")
            return None
        with io.Timer("terrain mosaic"):
            terrain.build_mosaic(z, tif)
    sp = F.spine
    with io.Timer("terrain sample"), np.errstate(all="ignore"):
        res = terrain.sample(tif, sp.x, sp.y, radii=tc.get("relative_height_radii", [500, 2000]))
    notes = {"elevation_m": "metres above sea level (OS Terrain 50)", "slope_deg": "ground slope (degrees)",
             "aspect_deg": "direction the slope faces (0 = north, 90 = east)"}
    for k, v in res.items():
        F.add(k, np.round(v, 2), "terrain", notes.get(k, "height minus mean height on a ring at that radius"))
    return tif


def run_assign(F: Features, cfg, data_dir, full):
    """Give each postcode an attribute of its nearest point, e.g. the Primary Care Network of the nearest
    GP practice. Points without the attribute (e.g. practices outside any PCN) are ignored."""
    for name, spec in (cfg.get("assign") or {}).items():
        try:
            P = load_points(data_dir, cfg["points"][spec["points"]], full, columns=[spec["point_key"]])
        except FileNotFoundError as e:
            log.warning("assign %s skipped: %s", name, e)
            continue
        lk = spec["lookup"]
        f = data_dir / "1_extract" / lk["file"]
        if not f.exists():
            log.warning("assign %s skipped: %s missing - run 01_extract.py", name, lk["file"])
            continue
        lt = pq.read_table(f, columns=[lk["key"], lk["value"]])
        idx = pc.index_in(P.table[spec["point_key"]], value_set=lt[lk["key"]])
        vals = lt[lk["value"]].take(pc.fill_null(idx, 0))
        ok = pc.and_(pc.is_valid(idx), pc.is_valid(vals)).to_numpy(zero_copy_only=False) & np.isfinite(P.x)
        if not ok.any():
            log.warning("assign %s skipped: no %s matched %s", name, spec["points"], lk["file"])
            continue
        d, i = nearest.nearest_points(F.spine.x, F.spine.y, P.x[ok], P.y[ok])
        values = vals.filter(pa.array(ok)).take(pa.array(i))
        blank = _outside(F.spine, cfg["points"][spec["points"]].get("countries"))   # e.g. England-only sources
        if blank is not None:
            values = pc.if_else(pa.array(blank), pa.nulls(len(values), values.type), values)
        F.add(name, values, "assign", spec.get("note", f"{lk['value']} of the nearest {spec['points']}"))
        log.info("assign %s: %d of %d %s have a value", name, int(ok.sum()), len(ok), spec["points"])


CLIMATE_VARS = {   # HadUK-Grid annual variable -> (column stem, description)
    "rainfall": ("rainfall_mm", "annual rainfall (mm)"),
    "tas": ("temp_mean_c", "mean air temperature (°C)"),
    "tasmax": ("temp_max_c", "mean daily maximum temperature (°C)"),
    "tasmin": ("temp_min_c", "mean daily minimum temperature (°C)"),
    "sun": ("sunshine_hours", "annual sunshine (hours)"),
    "groundfrost": ("ground_frost_days", "days with ground frost"),
    "airfrost": ("air_frost_days", "days with air frost"),
    "snowLying": ("snow_lying_days", "days with snow lying"),
    "sfcWind": ("wind_ms", "mean 10 m wind speed (m/s)"),
    "hurs": ("humidity_pct", "mean relative humidity (%)"),
}


def run_grid_values(F: Features, cfg, data_dir):
    """Gridded datasets (a table of square centres with value columns) sampled at each postcode: the value
    of the nearest square centre within `max_distance_m` (`grid_values:` in the config)."""
    for name, gv in (cfg.get("grid_values") or {}).items():
        f = data_dir / "1_extract" / gv["file"]
        if not f.exists():
            log.warning("grid values %s skipped: %s missing", name, gv["file"])
            continue
        cols = gv.get("columns") or {}
        t = pq.read_table(f, columns=["easting", "northing", *cols])
        ok = pc.and_(pc.is_valid(t["easting"]), pc.is_valid(t["northing"]))
        t = t.filter(ok)
        sp = F.spine
        d, i = nearest.nearest_points(sp.x, sp.y, t["easting"].to_numpy(zero_copy_only=False).astype("f8"),
                                      t["northing"].to_numpy(zero_copy_only=False).astype("f8"))
        far = d > float(gv.get("max_distance_m", 1000))
        for c, (out, note) in cols.items():
            v = t[c].to_numpy(zero_copy_only=False).astype("f8")[i]
            v[far] = np.nan
            F.add(out, np.round(v, int(gv.get("decimals", 2))), name, note)


def run_events(F: Features, cfg, data_dir, full):
    """Events with a size (earthquakes: `events:` in the config). Per point set: counts of events at or over a
    size (and from a year) within `radius`, the largest size on record within `radius`, and straight-line
    distances to the nearest event at or over a size. Events outside the postcode area count too (offshore)."""
    from scipy.spatial import cKDTree
    sp = F.spine
    xy = np.column_stack([sp.x, sp.y])
    for name, spec in (cfg.get("events") or {}).items():
        vcol, ycol = spec.get("value", "ml"), spec.get("year", "year")
        try:
            P = load_points(data_dir, spec, full, columns=[vcol, ycol])
        except FileNotFoundError as e:
            log.warning("events %s skipped: %s", name, e)
            continue
        v = pc.cast(P.table[vcol], pa.float64()).to_numpy(zero_copy_only=False)
        yr = pc.cast(P.table[ycol], pa.float64()).to_numpy(zero_copy_only=False)
        exy = np.column_stack([P.x, P.y])
        r = float(spec.get("radius", 50000))
        for m in spec.get("counts", []) or []:
            sel = np.isfinite(v) & (v >= float(m.get("min", -99))) & (yr >= float(m.get("from_year", -9999)))
            n = cKDTree(exy[sel]).query_ball_point(xy, r, return_length=True, workers=-1) if sel.any() \
                else np.zeros(len(xy))
            F.add(m["name"], np.asarray(n, dtype="f8"), "events", m.get("note", f"{name} within {r:.0f} m"))
        if spec.get("max"):
            m = spec["max"]
            out = np.full(len(xy), np.nan)
            todo = np.arange(len(xy))
            for val in np.unique(v[np.isfinite(v)])[::-1]:   # largest first: a postcode takes the first it reaches
                if not len(todo):
                    break
                d, _ = cKDTree(exy[v >= val]).query(xy[todo], distance_upper_bound=r, workers=-1)
                hit = np.isfinite(d)
                out[todo[hit]] = val
                todo = todo[~hit]
            F.add(m["name"], out, "events", m.get("note", f"largest {vcol} of {name} within {r:.0f} m"))
        for m in spec.get("nearest", []) or []:
            sel = np.isfinite(v) & (v >= float(m.get("min", -99))) & (yr >= float(m.get("from_year", -9999)))
            d, _ = cKDTree(exy[sel]).query(xy, workers=-1)
            F.add(m["name"], np.round(d, 0), "events", m.get("note", f"metres to nearest {name}"))


def run_climate(F: Features, cfg, data_dir):
    """Met Office HadUK-Grid 1 km annual grids sampled at each postcode (nearest land cell)."""
    cc = cfg.get("climate") or {}
    if not cc:
        return
    f = data_dir / "1_extract" / cc.get("file", "metoffice_haduk/haduk_1km_ann.parquet")
    if not f.exists():
        log.warning("climate skipped: %s missing - run 01_extract.py --only metoffice_haduk (needs CEDA login)",
                    f.relative_to(data_dir))
        return
    t = pq.read_table(f)
    cols = t.column_names
    years = sorted({int(m.group(1)) for c in cols if (m := re.search(r"_(\d{4})$", c))})
    if not years:
        log.warning("climate skipped: no <variable>_<year> columns in %s", f.name)
        return
    sp = F.spine
    d, i = nearest.nearest_points(sp.x, sp.y, t["easting"].to_numpy(), t["northing"].to_numpy())
    far = d > float(cc.get("max_distance_m", 2000))
    span = f"{years[0]}-{years[-1]}" if len(years) > 1 else str(years[0])

    def at_postcodes(c):
        v = t[c].to_numpy(zero_copy_only=False).astype("f8")[i]
        v[far] = np.nan
        return v

    import warnings

    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)

    warnings.filterwarnings("ignore", "Degrees of freedom", RuntimeWarning)

    per_var = {}
    for var in cc.get("variables", list(CLIMATE_VARS)):
        stem, desc = CLIMATE_VARS.get(var, (io.snake(var), var))
        ycols = [f"{var}_{y}" for y in years if f"{var}_{y}" in cols]
        if not ycols:
            continue
        stack = np.column_stack([at_postcodes(c) for c in ycols])
        per_var[var] = stack
        with np.errstate(all="ignore"):
            F.add(f"climate_{stem}_avg", np.round(np.nanmean(stack, axis=1), 2), "climate",
                  f"{desc}, average of {span} (HadUK-Grid 1 km)")
        if var in cc.get("latest", []):
            F.add(f"climate_{stem}_{years[-1]}", np.round(stack[:, -1], 2), "climate",
                  f"{desc} in {years[-1]} (HadUK-Grid 1 km)")
    with np.errstate(all="ignore"):
        if "tasmax" in per_var and "tasmin" in per_var:
            F.add("climate_temp_range_c", np.round(np.nanmean(per_var["tasmax"] - per_var["tasmin"], axis=1), 2),
                  "climate", f"mean daily max minus min temperature, {span} (°C): high inland, low on coasts")
        if "rainfall" in per_var and per_var["rainfall"].shape[1] > 1:
            r = per_var["rainfall"]
            F.add("climate_rainfall_cv", np.round(np.nanstd(r, axis=1) / np.nanmean(r, axis=1), 3), "climate",
                  f"year-to-year variability of annual rainfall, {span} (std / mean)")
        if "tas" in per_var and per_var["tas"].shape[1] > 1:
            tas = per_var["tas"]
            F.add(f"climate_temp_change_{years[-1]}_c", np.round(tas[:, -1] - np.nanmean(tas[:, :-1], axis=1), 2),
                  "climate", f"mean temperature in {years[-1]} minus the average of {years[0]}-{years[-2]} (°C)")
    log.info("climate: %s postcodes had no land cell within %s m", f"{int(far.sum()):,}",
             cc.get("max_distance_m", 2000))


def run_house_prices(F: Features, cfg, data_dir, full, grid, bbox_pad, counts):
    hp = cfg.get("house_prices") or {}
    if not hp:
        return
    spec = {"file": hp.get("file", "land_registry/price_paid.parquet"),
            "filter": hp.get("filter", {"ppd_category_type": "A"})}
    try:
        P = load_points(data_dir, spec, full, columns=["price", "date_of_transfer", "old_new"], bbox=bbox_pad)
    except FileNotFoundError as e:
        log.warning("house prices skipped: %s", e)
        return
    sp = F.spine
    r = hp.get("radius", 1000)
    addr = counts.get(("addresses", r))
    if addr is None:
        ok = np.isfinite(full.x)
        pop = postcode_population(full)
        addr = disc_sums(grid.bin_points(full.x[ok], full.y[ok], pop["addresses"][ok]), grid, sp.x, sp.y, [r])[r]
    res = trends.house_prices(P.x, P.y, pc.cast(P.table["price"], pa.float64()).to_numpy(zero_copy_only=False),
                              trends.days(P.table["date_of_transfer"]),
                              pc.equal(P.table["old_new"], "Y").to_numpy(zero_copy_only=False),
                              grid, sp.x, sp.y, radius=r, windows=tuple(hp.get("windows", [0, 1, 3, 5])),
                              addresses_in_radius=addr, min_sales=hp.get("min_sales", 5))
    last = int(np.nanmax(trends.days(P.table["date_of_transfer"])))
    for k, v in res.items():
        F.add(k, v, "house_prices", _house_price_note(k, r, last, hp.get("min_sales", 5)))


def _house_price_note(col: str, radius, last_day: int, min_sales: int) -> str:
    """Plain-English description of a house price column, with the dates each window covers."""
    import datetime as dt

    def dates(w: int) -> str:
        end = dt.date(1970, 1, 1) + dt.timedelta(days=last_day - round(w * 365.25))
        start = dt.date(1970, 1, 1) + dt.timedelta(days=last_day - round((w + 1) * 365.25) + 1)
        return f"{start:%b %Y} to {end:%b %Y}"

    def period(w: int) -> str:
        if w == 0:
            return f"the latest 12 months of sales ({dates(0)})"
        return f"a 12-month period {w} year{'s' if w > 1 else ''} before the latest sales ({dates(w)})"

    km = f"{int(radius) / 1000:g} km"
    where = f"within {km} of the postcode"
    std = "standard residential sales only (excludes repossessions, buy-to-let portfolios and other non-market sales)"
    if m := re.fullmatch(r"hp_change_\d+m_w0_vs_w(\d+)", col):
        w = int(m.group(1))
        return (f"How much the typical sale price {where} has changed over {w} year{'s' if w > 1 else ''}: "
                f"sales in {dates(0)} compared with sales in {dates(w)}, as a fraction "
                f"(0.10 = prices 10% higher now, -0.05 = 5% lower). "
                f"Blank where either period has fewer than {min_sales} sales")
    w = int(re.search(r"_w(\d+)$", col).group(1))
    if col.startswith("hp_price_"):
        return (f"Typical sale price (£, geometric mean, rounded to £100) of homes sold {where} in {period(w)}; "
                f"{std}. The geometric mean is less pulled up by a few very expensive sales than a simple average. "
                f"Blank where there were fewer than {min_sales} sales")
    if col.startswith("hp_sales_per_100_addresses_"):
        return (f"Homes sold {where} in {period(w)} per 100 addresses in the same area: "
                f"how often property changes hands (turnover). Standard sales only")
    if col.startswith("hp_sales_"):
        return f"Number of homes sold {where} in {period(w)}; {std}"
    if col.startswith("hp_newbuild_share_"):
        return (f"Share of homes sold {where} in {period(w)} that were new builds (0 to 1: 0.25 = a quarter). "
                f"Standard sales only")
    return f"house price measure {where}, {period(w)}"


def _lookup_by_area(F: Features, area_tab: pa.Table, key: str, group: str, notes: dict | None = None):
    sp_key = F.spine.table[key]
    idx = pc.index_in(sp_key, value_set=area_tab[key])
    for c in area_tab.column_names:
        if c == key:
            continue
        F.add(c, area_tab[c].take(idx), group, (notes or {}).get(c, ""))


def _covered_lsoa_months(data_dir, full, cover) -> pa.Table:
    """crimes_lsoa_month without the forces left out."""
    if cover is None or not cover.leave_out:
        return pq.read_table(data_dir / "1_extract" / "police" / "crimes_lsoa_month.parquet")
    t = pq.read_table(data_dir / "1_extract" / police_cover.FILE, columns=["lsoa21cd", "month", "crime_type", "falls_within"])
    t = pa.table({c: pc.cast(t[c], pa.string()) for c in t.column_names})
    t = t.filter(pc.and_(pc.is_valid(t["lsoa21cd"]), pc.invert(pc.is_in(t["falls_within"], pa.array(cover.leave_out)))))
    return (t.group_by(["lsoa21cd", "month", "crime_type"]).aggregate([([], "count_all")])
            .rename_columns(["lsoa21cd", "month", "crime_type", "crimes"]))


def _blank_lsoas(tab: pa.Table, full, cover, last: int) -> pa.Table:
    """Blank each column of an LSOA table (all crime, or the crime type its name ends in) where the force's data
    over the last ``last`` months is not complete enough, or there is none."""
    if cover is None:
        return tab
    t = full.table
    kinds = {trends._snake(k): k for f in cover.usual.values() for k in f if k != police_cover.ALL}
    for i, c in enumerate(tab.column_names):
        if c != "lsoa21cd":
            kind = kinds.get(re.sub(r"^crime_(change_12m|rate_lsoa)_", "", c))
            lk = pa.table({"lsoa21cd": t["lsoa21cd"], "ok": pa.array(cover.mask(t["lad26cd"], last, kind))})
            good = lk.filter(pc.and_(lk["ok"], pc.is_valid(lk["lsoa21cd"])))["lsoa21cd"].unique()
            keep = pc.is_in(tab["lsoa21cd"], value_set=good)
            tab = tab.set_column(i, c, pc.if_else(keep, tab[c], pa.nulls(tab.num_rows, tab[c].type)))
    return tab


def run_crime(F: Features, cfg, data_dir, full, pop, cover=None):
    cc = cfg.get("crime") or {}
    if not cc:
        return None
    path = data_dir / "1_extract" / "police" / "crimes_lsoa_month.parquet"
    if not path.exists():
        log.warning("crime features skipped: run the police extract")
        return None
    lm = _covered_lsoa_months(data_dir, full, cover)
    lm = lm.set_column(lm.schema.get_field_index("crime_type"), "crime_type", pc.cast(lm["crime_type"], pa.string()))
    tab = None
    if cc.get("trends", True):
        tab = trends.crime_trends(lm)
        peak = [c for c in tab.column_names if c == "crime_peak_3m_share"]      # latest 12 months only
        rest = _blank_lsoas(tab.drop_columns(peak), full, cover, 24)
        for c in peak:
            rest = rest.append_column(c, _blank_lsoas(tab.select(["lsoa21cd", c]), full, cover, 12)[c])
        tab = rest
    if cc.get("lsoa_rates", True) and "residents" in pop:
        months = sorted(set(lm["month"].to_pylist()))[-12:]
        last = lm.filter(pc.is_in(lm["month"], pa.array(months)))
        lp = area_population(full, "lsoa21cd", pop["residents"])
        import pandas as pd
        df = last.to_pandas()
        wide = df.pivot_table(index="lsoa21cd", columns="crime_type", values="crimes", aggfunc="sum", fill_value=0)
        wide.columns = [f"crime_rate_lsoa_{re.sub(r'[^0-9a-z]+', '_', c.lower()).strip('_')}" for c in wide.columns]
        wide["crime_rate_lsoa_total"] = wide.sum(axis=1)
        popser = pd.Series(lp["pop"].to_numpy(), index=lp["lsoa21cd"].to_pylist())
        p = popser.reindex(wide.index).to_numpy()
        rates = wide.div(np.where(p >= 100, p, np.nan), axis=0) * 1000
        rates = rates.round(2).reset_index()
        rt = _blank_lsoas(pa.Table.from_pandas(rates, preserve_index=False), full, cover, 12)
        tab = rt if tab is None else tab.join(rt, keys="lsoa21cd", join_type="full outer", coalesce_keys=True)
    if tab is not None:
        _lookup_by_area(F, tab, "lsoa21cd", "crime",
                        {c: "per 1,000 LSOA residents, last 12 months" for c in tab.column_names if "rate" in c})
    return tab


def run_neighbours(F: Features, cfg, data_dir, full, pop, crime_tab):
    nb = cfg.get("neighbours") or {}
    if not nb:
        return
    key = nb.get("key", "lsoa21cd")
    try:
        import geopandas as gpd
        gdf = gpd.read_parquet(data_dir / "1_extract" / nb.get("file", "ons_boundaries/lsoa21.parquet"),
                               columns=[key, "geometry"])
    except Exception as e:
        log.warning("neighbours skipped: %s", e)
        return
    gdf = gdf.dropna(subset=[key]).drop_duplicates(key).reset_index(drop=True)
    codes = pa.array(gdf[key].astype(str).to_numpy())
    A = adjacency.contiguity(gdf.geometry.values, nb.get("tolerance_m", 1.0))
    br = nb.get("bridges") or {}
    if br.get("roads"):   # areas across rivers/estuaries joined by a road count as neighbours too
        rp = data_dir / "1_extract" / br["roads"]
        if rp.exists():
            import geopandas as gpd
            roads = gpd.read_parquet(rp, columns=["geometry"]).geometry.values
            B, _ = adjacency.road_bridges(gdf.geometry.values, roads, A)
            A = (A + B).tocsr()
            A.data[:] = 1.0
        else:
            log.warning("neighbours: bridges skipped - %s missing", br["roads"])
    lp = area_population(full, key, pop.get("residents", np.ones(len(full.x))))
    w = pc.fill_null(lp["pop"].take(pc.index_in(codes, value_set=lp[key])), 0).to_numpy()
    # variables at area level
    vars_: dict[str, np.ndarray] = {}
    lookup_path = data_dir / "2_collate" / "postcode_lookup.parquet"
    wanted = nb.get("lookup_columns", [])
    if wanted and lookup_path.exists():
        have = [c for c in wanted if c in pq.read_schema(lookup_path).names]
        lt = pq.read_table(lookup_path, columns=[key, *have]).filter(pc.is_valid(pc.field(key)))
        lt = lt.group_by(key, use_threads=False).aggregate([(c, "first") for c in have])
        for c in have:
            vars_[c] = pc.cast(lt[f"{c}_first"].take(pc.index_in(codes, value_set=lt[key])),
                               pa.float64()).to_numpy(zero_copy_only=False)
    if crime_tab is not None and "crime_rate_lsoa_total" in crime_tab.column_names:
        vars_["crime_rate_lsoa_total"] = pc.cast(
            crime_tab["crime_rate_lsoa_total"].take(pc.index_in(codes, value_set=crime_tab["lsoa21cd"])),
            pa.float64()).to_numpy(zero_copy_only=False)
    out = {key: codes}
    notes = {}
    # collisions per LSOA (STATS19 points located in the LSOA polygons), as annual rates per resident
    coll = _collision_counts(data_dir, nb.get("collisions") or {}, gdf.geometry.values)
    min_pop = float((nb.get("collisions") or {}).get("min_population", 100))
    if coll:
        years = coll.pop("_years")
        for m, cnt in coll.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                own = np.where(w >= min_pop, 1000 * cnt / years / w, np.nan)
            out[f"{m}_per_1000_res_yr_lsoa"] = pa.array(np.round(own, 3))
            notes[f"{m}_per_1000_res_yr_lsoa"] = COLLISION_NOTES[m] + f" per 1,000 residents per year in the LSOA ({years} years of STATS19)"
    for k in nb.get("steps", [1, 2, 5]):
        M = adjacency.k_step(A, int(k))
        out[f"lsoa_neighbours_{k}step_n"] = pa.array(np.diff(M.indptr))
        out[f"lsoa_neighbours_{k}step_population"] = pa.array(np.round(adjacency.neighbourhood_sum(M, w), 0))
        for name, v in vars_.items():
            out[f"{name}_nbhd_{k}step"] = pa.array(np.round(adjacency.neighbourhood_mean(M, v, w), 3))
        if coll:   # pooled: all collisions in the neighbourhood / all its residents
            pw = adjacency.neighbourhood_sum(M, w)
            for m, cnt in coll.items():
                with np.errstate(invalid="ignore", divide="ignore"):
                    r = np.where(pw >= min_pop, 1000 * adjacency.neighbourhood_sum(M, cnt) / years / pw, np.nan)
                c = f"{m}_per_1000_res_yr_nbhd_{k}step"
                out[c] = pa.array(np.round(r, 3))
                notes[c] = (COLLISION_NOTES[m] + f" per 1,000 residents per year across the LSOAs within {k} "
                            f"boundar{'y' if k == 1 else 'ies'} (own included, road bridges count): all of them "
                            f"divided by all their residents")
    _lookup_by_area(F, pa.table(out), key, "neighbours",
                    {c: notes.get(c, "population-weighted mean over LSOAs within k boundaries (incl. own)") for c in out})


COLLISION_NOTES = {"collisions": "Road collisions", "collisions_ksi": "Fatal or serious road collisions",
                   "casualties": "Road casualties"}


def _collision_counts(data_dir, ccfg: dict, polys) -> dict | None:
    """Collisions, fatal/serious collisions and casualties per area (point in polygon)."""
    if not ccfg.get("file"):
        return None
    f = data_dir / "1_extract" / ccfg["file"]
    if not f.exists():
        log.warning("neighbours: collisions skipped - %s missing", ccfg["file"])
        return None
    import shapely
    t = pq.read_table(f, columns=["easting", "northing", "collision_severity", "number_of_casualties", "collision_year"])
    x = pc.cast(t["easting"], pa.float64()).to_numpy(zero_copy_only=False)
    y = pc.cast(t["northing"], pa.float64()).to_numpy(zero_copy_only=False)
    ok = np.isfinite(x) & np.isfinite(y)
    p_idx, a_idx = shapely.STRtree(polys).query(shapely.points(x[ok], y[ok]), predicate="within")
    area = np.full(ok.sum(), -1)
    area[p_idx] = a_idx
    sev = pc.fill_null(t["collision_severity"], 3).to_numpy()[ok]
    cas = pc.fill_null(t["number_of_casualties"], 0).to_numpy().astype("f8")[ok]
    inn = area >= 0
    n = len(polys)
    years = len(set(t["collision_year"].to_pylist()) - {None}) or 1
    log.info("neighbours: %s collisions over %d years located in LSOAs", f"{int(inn.sum()):,}", years)
    return {"collisions": np.bincount(area[inn], minlength=n).astype("f8"),
            "collisions_ksi": np.bincount(area[inn & (sev <= 2)], minlength=n).astype("f8"),
            "casualties": np.bincount(area[inn], weights=cas[inn], minlength=n),
            "_years": years}


# ------------------------------------------------------------------ driver
def build(data_dir: Path, cfg: dict[str, Any]) -> tuple[pa.Table, pa.Table]:
    spine, full = load_spine(data_dir, cfg)
    F = Features(spine)
    res = float((cfg.get("global") or {}).get("grid_res", 100))
    radii_all = [*(cfg.get("densities") or {}).get("radii", [1000, 5000]),
                 *(cfg.get("landcover") or {}).get("radii", [500, 2000]),
                 (cfg.get("house_prices") or {}).get("radius", 1000)]
    pad = max(radii_all) + 2 * res
    netpad = float((cfg.get("network") or {}).get("pad_m", 15000))
    grid = Grid.around(spine.x, spine.y, res, pad)
    bbox = (float(np.min(spine.x)), float(np.min(spine.y)), float(np.max(spine.x)), float(np.max(spine.y)))
    bbox_pad = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
    bbox_net = (bbox[0] - netpad, bbox[1] - netpad, bbox[2] + netpad, bbox[3] + netpad)
    pop = postcode_population(full)
    with io.Timer("police cover"):
        cover = police_cover.build(data_dir, full, people_estimate(full), cfg.get("crime"))
        if cover is not None:
            cover.save(data_dir / "3_features" / police_cover.TABLE)

    with io.Timer("densities"):
        counts, radii = run_densities(F, cfg, data_dir, full, grid, bbox_pad, pop, cover)
    with io.Timer("rates"):
        run_rates(F, cfg, counts, radii)
    npad = float((cfg.get("nearest") or {}).get("pad_m", 50000))
    with io.Timer("nearest"):
        run_nearest(F, cfg, data_dir, full, (bbox[0] - npad, bbox[1] - npad, bbox[2] + npad, bbox[3] + npad))
    with io.Timer("landcover"):
        run_landcover(F, cfg, data_dir, grid, bbox_pad)
    with io.Timer("terrain"):
        tif = run_terrain(F, cfg, data_dir)
    with io.Timer("water"):
        run_water(F, cfg, data_dir, full, bbox_pad, tif)
    with io.Timer("climate"):
        run_climate(F, cfg, data_dir)
    with io.Timer("grid values"):
        run_grid_values(F, cfg, data_dir)
    with io.Timer("events"):
        run_events(F, cfg, data_dir, full)
    with io.Timer("assign"):
        run_assign(F, cfg, data_dir, full)
    with io.Timer("network"):
        g_net = run_network(F, cfg, data_dir, full, bbox_net)
    with io.Timer("reach"):
        run_reach(F, cfg, data_dir, full, g_net, bbox_net, cover)
    del g_net
    with io.Timer("house prices"):
        run_house_prices(F, cfg, data_dir, full, grid, bbox_pad, counts)
    with io.Timer("crime"):
        crime_tab = run_crime(F, cfg, data_dir, full, pop, cover)
    with io.Timer("neighbours"):
        run_neighbours(F, cfg, data_dir, full, pop, crime_tab)
    return F.table(), F.dictionary()
