"""Planning: energy sites and planning designations.

* ``repd``           DESNZ Renewable Energy Planning Database (UK, quarterly): sites with
  coordinates, technology and planning status (built, consented, refused ...).
* ``planning_data``  planning.data.gov.uk (England): green belt, brownfield land register,
  Article 4 direction areas and tree preservation zones. Only green belt and brownfield land
  cover (nearly) every council; the others cover the councils that have sent data so far.
"""
from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd
import pyarrow as pa

from .. import download as dl
from .. import govuk, io
from . import source

log = logging.getLogger(__name__)

REPD_PAGE = "government/publications/renewable-energy-planning-database-quarterly-extract"
TECH = {"Wind Onshore": "wind_onshore", "Wind Offshore": "wind_offshore", "Solar Photovoltaics": "solar",
        "Battery": "battery", "EfW Incineration": "energy_from_waste", "Anaerobic Digestion": "anaerobic_digestion",
        "Biomass (dedicated)": "biomass", "Landfill Gas": "landfill_gas"}
STATUS = {"Operational": "built", "Under Construction": "consented", "Awaiting Construction": "consented",
          "Application Submitted": "proposed", "Appeal Lodged": "proposed"}


@source("repd", order=59, keys=["easting/northing"],
        description="DESNZ Renewable Energy Planning Database: wind, solar and other energy sites (UK)")
def repd(settings, params):
    out = settings.out("repd") / "repd_sites.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    att = govuk.find_attachment(REPD_PAGE, r"\(CSV\)")
    src = dl.download(att["url"], settings.raw("repd") / att["url"].rsplit("/", 1)[-1],
                      force=settings.force, timeout=settings.timeout)
    t = pd.read_csv(src, encoding="cp1252", dtype=str)
    t.columns = [c.strip() for c in t.columns]
    num = lambda c: pd.to_numeric(t[c].str.replace(",", "").str.strip(), errors="coerce")
    tech = t["Technology Type"].str.strip()
    mount = t["Mounting Type for Solar"].fillna("").str.strip()
    status = t["Development Status (short)"].str.strip()
    df = pd.DataFrame({"ref_id": t["Ref ID"], "site_name": t["Site Name"],
                       "technology": tech, "tech": tech.map(TECH).fillna("other"), "solar_mounting": mount,
                       "status": status, "status_group": status.map(STATUS).fillna("other"),
                       "capacity_mw": num("Installed Capacity (MWelec)"), "turbines": num("No. of Turbines"),
                       "turbine_height_m": num("Height of Turbines (m)"),
                       "country": t["Country"].str.strip(),
                       "easting": num("X-coordinate"), "northing": num("Y-coordinate")})
    # a solar farm is ground-mounted (or floating); rooftop arrays are kept apart
    solar = df["tech"] == "solar"
    df.loc[solar, "tech"] = np.where(mount[solar].str.contains("Ground|Floating"), "solar_farm", "solar_roof")
    ni = df["country"] == "Northern Ireland"            # NI sites use Irish Grid coordinates
    if ni.any():
        e, n = io.bng_from_irish(df.loc[ni, "easting"].to_numpy(), df.loc[ni, "northing"].to_numpy())
        df.loc[ni, "easting"], df.loc[ni, "northing"] = e, n
    df = df[df["easting"].between(0, 700000) & df["northing"].between(0, 1300000)]
    io.write_table(pa.Table.from_pandas(df, preserve_index=False), out, meta={"source": att["url"]})
    return [out]


PD = "https://files.planning.data.gov.uk/dataset/{d}.csv"
PD_DATASETS = {   # dataset -> output name
    "green-belt": "green_belt",
    "brownfield-land": "brownfield_land",
    "article-4-direction-area": "article_4_areas",
    "tree-preservation-zone": "tree_preservation_zones",
}


@source("planning_data", order=65, keys=["geometry", "easting/northing"],
        description="planning.data.gov.uk (England): green belt, brownfield land, Article 4 areas, TPO zones")
def planning_data(settings, params):
    import geopandas as gpd
    from shapely import from_wkt
    outs = []
    month = dt.date.today().strftime("%Y%m")
    for d, name in (params.get("datasets") or PD_DATASETS).items():
        out = settings.out("planning_data") / f"{name}.parquet"
        if io.is_fresh(out, settings.reprocess or settings.force):
            outs.append(out)
            continue
        src = dl.download(PD.format(d=d), settings.raw("planning_data") / f"{d}_{month}.csv",
                          force=settings.force, timeout=settings.timeout)
        t = pd.read_csv(src, dtype=str)
        t = t[t["end-date"].isna()]                       # still in force
        keep = [c for c in ("entity", "reference", "name", "organisation-entity", "start-date",
                            "hectares", "maximum-net-dwellings", "planning-permission-status") if c in t]
        if t["geometry"].notna().any() and d != "brownfield-land":
            t = t[t["geometry"].notna()]
            g = gpd.GeoDataFrame(t[keep], geometry=from_wkt(t["geometry"].to_numpy(), on_invalid="ignore"),
                                 crs="EPSG:4326")
            g = g[g.geometry.notna() & ~g.geometry.is_empty].to_crs("EPSG:27700")
            g["geometry"] = g.geometry.make_valid()
            io.write_gdf(g, out)
        else:                                             # points: easting / northing
            pts = from_wkt(t["point"].fillna("").to_numpy(), on_invalid="ignore")
            lon = np.array([p.x if p is not None and not p.is_empty else np.nan for p in pts])
            lat = np.array([p.y if p is not None and not p.is_empty else np.nan for p in pts])
            df = t[keep].copy()
            df["easting"], df["northing"] = io.bng_from_lonlat(lon, lat)
            df = df[np.isfinite(df["easting"])]
            df.columns = [io.snake(c) for c in df.columns]
            for c in ("hectares", "maximum_net_dwellings"):
                if c in df:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            io.write_table(pa.Table.from_pandas(df, preserve_index=False), out, meta={"source": PD.format(d=d)})
        outs.append(out)
    return outs
