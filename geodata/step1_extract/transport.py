"""Department for Transport: road collisions (STATS19) and NaPTAN stops."""
from __future__ import annotations

import logging

import pyarrow as pa
import pyarrow.compute as pc

from .. import download as dl
from .. import io
from . import source

log = logging.getLogger(__name__)

STATS19 = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-{table}-{period}.csv"
NAPTAN = "https://naptan.api.dft.gov.uk/v1/access-nodes?dataFormat=csv"


@source("road_safety", order=21, keys=["easting/northing", "lsoa_of_collision"],
        description="DfT STATS19 road collisions (+ optional vehicles/casualties) by year")
def road_safety(settings, params):
    """``years`` may be a list of years, ``"last-5-years"`` or ``"1979-latest-published-year"``."""
    years = params.get("years", "last-5-years")
    periods = [years] if isinstance(years, str) else [str(y) for y in years]
    tables = params.get("tables", ["collision"])
    outs = []
    for table in tables:
        out = settings.out("road_safety") / f"{table}.parquet"
        if io.is_fresh(out, settings.reprocess or settings.force):
            outs.append(out)
            continue
        parts = []
        for p in periods:
            url = STATS19.format(table=table, period=p)
            # a failed period fails the source: the last good output stays, and is never replaced by a part of it
            f = dl.download(url, settings.raw("road_safety") / url.rsplit("/", 1)[-1],
                            force=settings.force, timeout=max(settings.timeout, 600))
            parts.append(io.read_csv(f, strings=True))
        if not parts:
            continue
        t = pa.concat_tables(parts, promote_options="permissive")
        t = io.snake_columns(t)
        # everything is coded as integers apart from ids, dates, times and LSOA codes
        text = {"collision_index", "collision_ref_no", "date", "time", "lsoa_of_collision",
                "local_authority_ons_district", "local_authority_highway", "local_authority_highway_current",
                "lsoa_of_casualty", "lsoa_of_driver", "generic_make_model", "accident_index",
                "accident_reference", "collision_reference"}
        num_f = ["location_easting_osgr", "location_northing_osgr", "longitude", "latitude"]
        t = io.to_numeric(t, num_f, pa.float64())
        t = io.auto_numeric(t, [c for c in t.column_names if c not in text and c not in num_f])
        if "date" in t.column_names:  # dd/mm/yyyy -> date
            t = t.set_column(t.schema.get_field_index("date"), "date",
                             pc.cast(pc.strptime(t["date"], "%d/%m/%Y", "s", error_is_null=True), pa.date32()))
        if "location_easting_osgr" in t.column_names:
            t = t.rename_columns([{"location_easting_osgr": "easting", "location_northing_osgr": "northing"}.get(c, c)
                                  for c in t.column_names])
        io.write_table(t, out, meta={"periods": periods})
        outs.append(out)
    return outs + _collision_areas(settings, params)


# collisions per LSOA and the share (%) in each condition (codes from the STATS19 guide)
CONDITIONS = {"dark": ("light_conditions", [4, 5, 6, 7]),          # darkness, lit or not
              "60mph": ("speed_limit", [60, 70]),
              "weekend": ("day_of_week", [1, 7]),                  # 1 Sunday, 7 Saturday
              "rain_snow": ("weather_conditions", [2, 3, 5, 6])}   # raining or snowing, with or without high winds


def _lsoa21_at(settings, x, y):
    """The 2021 LSOA at each point: inside its boundary, or the nearest postcode's (coast, or no boundary file)."""
    import geopandas as gpd
    import numpy as np
    import pyarrow.parquet as pq
    import shapely
    from scipy.spatial import cKDTree
    xy = np.column_stack([x, y]).astype("f8")
    code = np.full(len(xy), None, dtype=object)
    known = np.isfinite(xy).all(axis=1)
    f = settings.out("ons_boundaries") / "lsoa21_detail.parquet"
    if f.exists():
        g = gpd.read_parquet(f, columns=["lsoa21cd", "geometry"])
        p, a = shapely.STRtree(g.geometry.values).query(shapely.points(xy), predicate="within")
        code[p] = g["lsoa21cd"].to_numpy()[a]
    todo = known & np.array([c is None for c in code])
    if todo.any():
        n = pq.read_table(settings.out("ons_nspl") / "nspl.parquet",
                          columns=["easting", "northing", "lsoa21cd"]).to_pandas().dropna()
        n = n[n["lsoa21cd"].str.match(r"^[EW]0")]
        i = cKDTree(n[["easting", "northing"]].to_numpy("f8")).query(xy[todo])[1]
        code[todo] = n["lsoa21cd"].to_numpy()[i]
    return code


def _collision_areas(settings, params):
    """collision_lsoa / _msoa.parquet: collisions in each LSOA and MSOA (all years extracted) and the % in the dark,
    on 60+ mph roads, at weekends and in rain or snow. Shares are blank below ``min_collisions`` (default 10)."""
    src = settings.out("road_safety") / "collision.parquet"
    out = settings.out("road_safety") / "collision_lsoa.parquet"
    msoa = out.with_name("collision_msoa.parquet")
    if not src.exists():
        return []
    if io.is_fresh(out, settings.reprocess or settings.force) and msoa.exists() and \
            min(out.stat().st_mtime, msoa.stat().st_mtime) >= src.stat().st_mtime:
        return [out, msoa]
    import pyarrow.parquet as pq
    lcol = next(c for c in ("lsoa_of_accident_location", "lsoa_of_collision") if c in pq.read_schema(src).names)
    df = pq.read_table(src, columns=[lcol, "easting", "northing"] + [c for c, _ in CONDITIONS.values()]).to_pandas()
    df = df[df[lcol].astype(str).str.match(r"^[EW]0")].rename(columns={lcol: "lsoa21cd"})
    nspl = settings.out("ons_nspl") / "nspl.parquet"     # LSOA -> MSOA, for the pooled (steadier) MSOA shares
    lk = pq.read_table(nspl, columns=["lsoa21cd", "msoa21cd"]).to_pandas().dropna().drop_duplicates("lsoa21cd")
    old = ~df["lsoa21cd"].isin(lk["lsoa21cd"])            # 2021-23 collisions carry 2011 LSOA codes
    if old.any():
        df.loc[old, "lsoa21cd"] = _lsoa21_at(settings, df.loc[old, "easting"], df.loc[old, "northing"])
        log.info("road_safety: %s collisions with 2011 LSOA codes placed in 2021 LSOAs", f"{int(old.sum()):,}")
    df = df.merge(lk, on="lsoa21cd", how="left")
    paths = []
    for key, path in (("lsoa21cd", out), ("msoa21cd", out.with_name("collision_msoa.parquet"))):
        d = df[df[key].notna()]
        res = d.groupby(key).size().rename("collisions").to_frame()
        for name, (col, codes) in CONDITIONS.items():
            res[f"collisions_{name}_pct"] = (100 * d[col].isin(codes).groupby(d[key]).mean()).round(1)
        res.loc[res["collisions"] < params.get("min_collisions", 10), res.columns.drop("collisions")] = None
        io.write_table(pa.Table.from_pandas(res.reset_index(), preserve_index=False), path,
                       meta={"note": f"STATS19 collisions by {key[:4].upper()} of the collision; shares of all there"})
        log.info("road_safety: %s %s areas with collisions", f"{len(res):,}", key)
        paths.append(path)
    return paths


@source("naptan", order=22, keys=["atcocode", "easting/northing"],
        description="DfT NaPTAN public transport access nodes (bus, rail, tram, ferry, air)")
def naptan(settings, params):
    out = settings.out("naptan") / "naptan_stops.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    f = dl.download(NAPTAN, settings.raw("naptan") / "Stops.csv", force=settings.force,
                    timeout=max(settings.timeout, 600))
    t = io.read_csv(f, strings=True, encoding="utf8")
    t = io.snake_columns(t)
    if params.get("active_only", True) and "status" in t.column_names:
        t = t.filter(pc.equal(t["status"], "active"))
    types = params.get("stop_types")  # e.g. ["RLY","BCT","FER","TMU","AIR"]
    if types:
        t = t.filter(pc.is_in(t["stoptype"], pa.array(types)))
    t = io.to_numeric(t, ["easting", "northing", "longitude", "latitude"], pa.float64())
    keep = params.get("columns")
    if keep:
        t = t.select([c for c in keep if c in t.column_names])
    # Friendly grouping of NaPTAN stop types
    groups = {"BCT": "bus", "BCS": "bus", "BCQ": "bus", "BST": "bus", "BCE": "bus_station",
              "RLY": "rail", "RSE": "rail", "RPL": "rail", "MET": "metro_tram", "PLT": "metro_tram",
              "TMU": "metro_tram", "FER": "ferry", "FTD": "ferry", "FBT": "ferry", "AIR": "air",
              "GAT": "air", "TXR": "taxi", "STR": "taxi", "LCE": "lift_cable", "LPL": "lift_cable",
              "LSE": "lift_cable"}
    codes = pa.array(list(groups))
    labels = pa.array(list(groups.values()) + ["other"])
    idx = pc.fill_null(pc.index_in(t["stoptype"], value_set=codes), len(groups))
    t = t.append_column("mode", pc.dictionary_encode(labels.take(idx)))
    io.write_table(t, out)
    return [out]
