"""Water quality: storm overflows, river ecological status, tap water and bathing waters.

``storm_overflows``  EA Event Duration Monitoring annual returns (England): every storm overflow with its
                     spill count and hours for the latest year (and the year before).
``wfd_status``       EA river water body catchments with their 2025 Water Framework Directive classification
                     (England): ecological status, phosphate and priority substances.
``tap_water``        Stream "Domestic Water Quality" samples, one ArcGIS layer per water company and year
                     (England and Wales): hardness, nitrate, lead and conductivity, averaged per LSOA and MSOA.
``bathing_water``    EA and NRW bathing water classifications (England and Wales): latest class per site.
"""
from __future__ import annotations

import logging
import re
import zipfile
from datetime import timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .. import download as dl
from .. import io
from . import source

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------- grid references
_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"   # no I


def ngr_to_en(ngr: str | None) -> tuple[float, float]:
    """OS grid reference ('SP6419046470') -> easting, northing (metres, south-west corner of the square)."""
    s = re.sub(r"\s+", "", str(ngr or "")).upper()
    m = re.fullmatch(r"([A-HJ-Z])([A-HJ-Z])(\d*)", s)
    if not m or len(m[3]) % 2:
        return np.nan, np.nan
    l1, l2 = _LETTERS.index(m[1]), _LETTERS.index(m[2])
    e100 = ((l1 - 2) % 5) * 5 + l2 % 5
    n100 = 19 - (l1 // 5) * 5 - l2 // 5
    k = len(m[3]) // 2
    if k == 0:
        return e100 * 100000.0, n100 * 100000.0
    scale = 10 ** (5 - k)
    return e100 * 100000.0 + int(m[3][:k]) * scale, n100 * 100000.0 + int(m[3][k:]) * scale


# ---------------------------------------------------------------------------- storm overflows
EDM_URL = ("https://environment.data.gov.uk/api/file/download?fileDataSetId=c55e170e-3c75-49a5-8026-a961ff94c8e0"
           "&fileName=EDM_{year}_Storm_Overflow_Annual_Return.zip")
HIGH_SPILLS = 60   # EA: 60+ spills in a year triggers an operational review of the overflow


def _hours(v) -> float:
    """Spill duration as 'hhh:mm:ss' text, a timedelta, or a fraction of a day -> hours."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, timedelta):
        return v.total_seconds() / 3600
    if isinstance(v, (int, float)):
        return float(v) * 24
    if hasattr(v, "hour"):                     # a time of day (spills under 24 hours read by Excel)
        return v.hour + v.minute / 60 + v.second / 3600
    m = re.fullmatch(r"\s*(\d+):(\d{1,2})(?::(\d{1,2}))?\s*", str(v))
    return int(m[1]) + int(m[2]) / 60 + int(m[3] or 0) / 3600 if m else np.nan


def _edm_year(path, year: int) -> pd.DataFrame:
    """One annual return: every company sheet (the 'All WaSC' sheet is left out to avoid double counting)."""
    import openpyxl
    with zipfile.ZipFile(path) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".xlsx") and "all water" in n.lower())
        wb = openpyxl.load_workbook(z.open(member), read_only=True, data_only=True)
    frames = []
    sheets = [ws for ws in wb.worksheets if not ws.title.lower().startswith("all")]
    for ws in sheets:
        rows = list(ws.iter_rows(values_only=True))
        h = next((i for i, r in enumerate(rows) if r and str(r[0] or "").strip() == "Unique ID"), None)
        if h is None:
            continue
        cols = [re.sub(r"\s+", " ", str(c or "")).strip() for c in rows[h]]
        df = pd.DataFrame(rows[h + 1:], columns=cols)
        frames.append(df[df["Unique ID"].notna()])
    df = pd.concat(frames, ignore_index=True)

    def col(prefix):
        return next(c for c in df.columns if c.lower().startswith(prefix.lower()))
    out = pd.DataFrame({
        "id": df["Unique ID"].astype(str).str.strip(),
        "company": df[col("Water Company")].astype(str).str.strip(),
        "site_name": df[col("Site Name (EA")].astype(str).str.strip(),
        "asset_type": df[col("Storm Discharge Asset Type")],
        "receiving_water": df[col("Receiving Water")],
        "wfd_water_body_id": df[col("WFD Waterbody ID")],
        "ngr": df[col("Outlet Discharge NGR")],
        "spill_count": pd.to_numeric(df[col("Counted spills")], errors="coerce"),
        "spill_hours": [_hours(v) for v in df[col("Total Duration")]],
        "edm_operational_pct": pd.to_numeric(df[col("EDM Operation - % of reporting")], errors="coerce"),
    })
    out["year"] = year
    return out


@source("storm_overflows", order=67, keys=["id", "easting/northing"],
        description="EA Event Duration Monitoring: storm overflows with spill counts and hours (England)")
def storm_overflows(settings, params):
    out = settings.out("storm_overflows") / "overflows.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    years = sorted(params.get("years") or [2025, 2024], reverse=True)
    raw = settings.raw("storm_overflows")
    tabs = {}
    for y in years:
        z = dl.download(EDM_URL.format(year=y), raw / f"edm_{y}.zip", force=settings.force,
                        timeout=max(settings.timeout, 600))
        tabs[y] = _edm_year(z, y)
        log.info("storm_overflows %d: %s overflows, %s spills, %s spill hours", y, f"{len(tabs[y]):,}",
                 f"{tabs[y]['spill_count'].sum():,.0f}", f"{np.nansum(tabs[y]['spill_hours']):,.0f}")
    latest = tabs[years[0]].copy()
    for y in years[1:]:   # earlier years joined on the overflow's ID
        prev = tabs[y].drop_duplicates("id").set_index("id")
        latest[f"spill_count_{y}"] = latest["id"].map(prev["spill_count"])
        latest[f"spill_hours_{y}"] = latest["id"].map(prev["spill_hours"])
    en = np.array([ngr_to_en(g) for g in latest["ngr"]], dtype="f8").reshape(-1, 2)
    latest["easting"], latest["northing"] = en[:, 0], en[:, 1]
    ok = np.isfinite(latest["easting"]) & (latest["easting"] > 0) & (latest["northing"] > 0)
    log.info("storm_overflows: %d with a grid reference, %d without (dropped)", ok.sum(), (~ok).sum())
    latest = latest[ok].reset_index(drop=True)
    latest["spill_hours"] = latest["spill_hours"].round(2)
    latest["high_spill"] = np.where(latest["spill_count"] >= HIGH_SPILLS, "Y", "N")
    for c in ("asset_type", "receiving_water", "wfd_water_body_id", "ngr"):
        latest[c] = latest[c].astype("string")
    io.write_table(pa.Table.from_pandas(latest, preserve_index=False), out,
                   meta={"years": years, "high_spill_threshold": HIGH_SPILLS})
    return [out]


# ---------------------------------------------------------------------------- WFD river status
WFD_URL = ("https://environment.data.gov.uk/api/file/download?fileDataSetId=7f8a213a-41f0-4491-801e-67bfd86f05ba"
           "&fileName=WFD_River_Water_Body_Catchments_Cycle_4_Classification_2025_Simplified.gpkg.zip")
SCORE = {"High": 5, "Good": 4, "Moderate": 3, "Poor": 2, "Bad": 1}


@source("wfd_status", order=68, keys=["geometry", "water_body_id"],
        description="EA river water body catchments with their 2025 WFD classification (England)")
def wfd_status(settings, params):
    import pyogrio
    out = settings.out("wfd_status") / "river_catchments.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    raw = settings.raw("wfd_status")
    z = dl.download(params.get("url") or WFD_URL, raw / "catchments_2025.gpkg.zip", force=settings.force,
                    timeout=max(settings.timeout, 600))
    with zipfile.ZipFile(z) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".gpkg"))
        if not (raw / member).exists():
            zf.extract(member, raw)
    g = pyogrio.read_dataframe(raw / member, columns=[
        "water_body_id", "water_body_name", "water_body_type", "water_body_hmd", "operational_catchment",
        "river_basin_district", "classification_year", "overall_water_body_class", "ecological_class",
        "chemical_class", "priority_substances_class", "phosphate_class"])
    river = g["water_body_type"] == "River"
    g["eco_score"] = g["ecological_class"].map(SCORE).astype("float64")
    g["overall_score"] = g["overall_water_body_class"].map(SCORE).astype("float64")
    g["phosphate_score"] = g["phosphate_class"].map(SCORE).astype("float64")
    # 100 / 0 flags, so averages over areas are shares in %; blank where not assessed or a coastal catchment
    g["eco_good_pct"] = np.where(g["eco_score"].notna(), (g["eco_score"] >= 4) * 100.0, np.nan)
    g["eco_good"] = np.where(g["eco_score"].isna(), None, np.where(g["eco_score"] >= 4, "Y", "N"))
    ps = g["priority_substances_class"]
    g["priority_substances_pass_pct"] = np.where(ps.isin(["Good", "Fail"]), (ps == "Good") * 100.0, np.nan)
    g["chemical_pass_pct"] = np.where(g["chemical_class"].isin(["Good", "Fail"]),
                                      (g["chemical_class"] == "Good") * 100.0, np.nan)
    g["water_body_id"] = g["water_body_id"].astype(str)
    log.info("wfd_status: %d river catchments + %d coastal; ecological good or better %d (%.0f%% of rivers), "
             "chemical pass %d", river.sum(), (~river).sum(), (g["eco_score"] >= 4).sum(),
             100 * (g["eco_score"] >= 4).sum() / max(river.sum(), 1), (g["chemical_class"] == "Good").sum())
    io.write_gdf(g.set_crs(27700, allow_override=True), out)
    return [out]


# ---------------------------------------------------------------------------- tap water (Stream)
ARC = "https://services-eu1.arcgis.com/XxS6FebPX29TRGDJ/arcgis/rest/services/"
# the latest full year of domestic tap water samples per company (Stream portal, December 2026).
# Not on Stream: Thames, Bristol, Essex & Suffolk, South East and Hartlepool Water
TAP_DATASETS = {
    "Affinity Water": ARC + "2025_Affinity_Water_Domestic_Water_Quality/FeatureServer/0",
    "Anglian Water": ARC + "Anglian_Water_Domestic_Water_Quality_2025/FeatureServer/0",
    "Cambridge Water": ARC + "CAM_DomesticWaterQuality/FeatureServer/0",
    "Dwr Cymru Welsh Water": ARC + "Dwr_Cymru_Welsh_Water_Drinking_Water_Quality_2024/FeatureServer/0",
    "Hafren Dyfrdwy": ARC + "Combined_Final_Water_Quality_extract_2025_HD_Stream_formatted_1/FeatureServer/0",
    "Northumbrian Water": ARC + "Northumbrian_Water_Domestic_Water_Quality/FeatureServer/0",
    "Portsmouth Water": ARC + "Portsmouth_Water_Drinking_Water_Quality_Data_2016_-_2024/FeatureServer/0",
    "SES Water": ARC + "SES_Water_Water_Quality_250515/FeatureServer/0",
    "South Staffs Water": ARC + "South_Staffs_Domestic_Water_Quality/FeatureServer/0",
    "Southern Water": ARC + "Southern_Water_Domestic_Drinking_Water_Quality_2025/FeatureServer/0",
    "South West Water": ARC + "South_West_Water_(SWB)_Drinking_Water_Quality_2025/FeatureServer/0",
    "Severn Trent Water": ARC + "Combined_Final_Water_Quality_extract_2025_STW_Stream_formatted_1/FeatureServer/0",
    "United Utilities": ARC + "United_Utilities_Domestic_Drinking_Water_Quality_2025/FeatureServer/0",
    "Wessex Water": "https://services.arcgis.com/3SZ6e0uCvPROr4mS/arcgis/rest/services/"
                    "Wessex_Water_Domestic_Water_Quality_2022_2024_view/FeatureServer/0",
    "Yorkshire Water": "https://services-eu1.arcgis.com/1WqkK5cDKUbF0CkH/arcgis/rest/services/"
                       "Yorkshire%20Water%20Drinking%20Water%20Quality%202025/FeatureServer/0",
}
# determinand -> (column stem, unit) ; hardness is mg/l as calcium carbonate
TAP_DETS = {"hardness": "hardness_mgl", "nitrate": "nitrate_mgl", "lead": "lead_ugl", "conductivity": "conductivity_uscm"}
LEAD_LIMIT = 10.0     # µg/l, the drinking water standard
DATE_FORMATS = ["%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%b-%y", "%d/%m/%y"]


def _det(name: str) -> str | None:
    u = str(name or "").upper()
    if "HARDNESS" in u:
        return "hardness"
    if "LEAD" in u:
        return "lead"
    if "NITRATE" in u and "NITRITE" not in u and "INDEX" not in u:
        return "nitrate"
    if "CONDUCTIV" in u:
        return "conductivity"
    return None


def _dates(s: pd.Series) -> pd.Series:
    """Sample dates as published: epoch milliseconds or text in one of several day/month orders."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s, unit="ms", errors="coerce").dt.normalize()
    txt = s.astype(str).str.strip().str.split(" ").str[0]
    best, best_n = None, -1
    for f in DATE_FORMATS:
        d = pd.to_datetime(txt, format=f, errors="coerce")
        n = int(d.notna().sum())
        if n > best_n:
            best, best_n = d, n
    return best


def _values(s: pd.Series) -> pd.Series:
    """Results as numbers; '<x' (below the limit of detection) counts as half of x."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float64")
    t = s.astype(str).str.strip()
    below = t.str.startswith("<")
    v = pd.to_numeric(t.str.lstrip("<>").str.strip(), errors="coerce")
    return v.where(~below, v / 2)


def _fetch_tap(company: str, url: str) -> pd.DataFrame:
    from .. import arcgis
    info = arcgis.layer_info(url)
    f = {x["name"].lower(): x["name"] for x in info["fields"]}
    det = f["determinand"]
    where = " OR ".join(f"UPPER({det}) LIKE '%{w}%'" for w in ("HARDNESS", "LEAD", "NITRATE", "CONDUCTIV"))
    lsoa = f.get("lsoa") or f.get("lsoa21cd") or f.get("lsoa_name")
    cols = [f["sample_id"], f["sample_date"], det, f["units"], f["result"], lsoa]
    df = arcgis.fetch_layer(url, fields=cols, where=where, threads=4)
    df = pd.DataFrame(df.drop(columns="geometry", errors="ignore"))
    out = pd.DataFrame({
        "company": company,
        "sample_id": df[f["sample_id"]].astype(str),
        "date": _dates(df[f["sample_date"]]),
        "determinand_raw": df[det].astype(str).str.strip(),
        "units": df[f["units"]].astype(str).str.strip(),
        "value": _values(df[f["result"]]),
        "lsoa_code": df[lsoa].astype(str).str.strip().str.upper(),
    })
    out["determinand"] = out["determinand_raw"].map(_det)
    return out[out["determinand"].notna() & out["value"].notna() & out["date"].notna()]


def _tap_units(df: pd.DataFrame) -> pd.DataFrame:
    """Bring every result to one unit per determinand (see TAP_DETS)."""
    u = df["units"].str.lower()
    lead_mg = (df["determinand"] == "lead") & u.str.contains("mg") & ~u.str.contains("µ|μ|ug")
    df.loc[lead_mg, "value"] *= 1000
    # hardness published as calcium (mg Ca/l) -> as calcium carbonate
    ca = (df["determinand"] == "hardness") & u.str.contains(r"\bca\b") & ~u.str.contains("caco3")
    df.loc[ca, "value"] *= 2.497
    # nitrate: Wessex labels some mg/l results µg/l (values match mg/l): only divide clearly µg-sized values
    ug = (df["determinand"] == "nitrate") & u.str.contains("µ|μ|ug") & (df["value"] > 500)
    df.loc[ug, "value"] /= 1000
    # implausible results (typing slips): hardness over 1,000 mg/l, conductivity over 5,000 µS/cm
    bad = ((df["determinand"] == "hardness") & (df["value"] > 1000)) | \
          ((df["determinand"] == "conductivity") & (df["value"] > 5000)) | (df["value"] < 0)
    if bad.any():
        log.info("tap_water: %d implausible results left out", int(bad.sum()))
    return df[~bad]


def _area_means(s: pd.DataFrame, key: str, level: str) -> pd.DataFrame:
    g = s.groupby([key, "determinand"])["value"]
    m = g.mean().unstack()
    n = g.size().unstack()
    out = pd.DataFrame(index=m.index.union(n.index))
    for d, stem in TAP_DETS.items():
        if d in m:
            out[f"tap_{stem}_{level}"] = m[d].round(3)
            out[f"tap_{stem}_{level}_n"] = n[d].astype("Int64")
    lead = s[s["determinand"] == "lead"]
    if len(lead):
        out[f"tap_lead_over_10_pct_{level}"] = (lead.groupby(key)["value"].apply(lambda v: (v > LEAD_LIMIT).mean() * 100)
                                               .round(2))
    comp = s.groupby(key)["company"].agg(lambda c: c.value_counts().index[0])
    out[f"tap_company_{level}"] = comp
    return out.reset_index().rename(columns={"index": key})


@source("tap_water", order=69, keys=["lsoa21cd", "msoa21cd"],
        licence="CC BY 4.0",
        description="Stream domestic tap water samples: hardness, nitrate, lead and conductivity by LSOA and MSOA (E&W)")
def tap_water(settings, params):
    outs = {k: settings.out("tap_water") / f"{k}.parquet" for k in ("samples", "lsoa", "msoa", "companies")}
    if all(io.is_fresh(p, settings.reprocess or settings.force) for p in outs.values()):
        return list(outs.values())
    datasets = params.get("datasets") or TAP_DATASETS
    months = int(params.get("months", 12))
    raw = settings.raw("tap_water")
    parts, cover = [], []
    for company, url in datasets.items():
        cache = raw / f"{re.sub(r'[^a-z0-9]+', '_', company.lower())}.parquet"
        if cache.exists() and not settings.force:
            df = pd.read_parquet(cache)
        else:
            df = _fetch_tap(company, url)
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache, index=False)
        # the latest `months` months the company has published
        end = df["date"].max()
        df = df[df["date"] > end - pd.DateOffset(months=months)]
        parts.append(df)
        cnt = df["determinand"].value_counts()
        cover.append({"company": company, "url": url, "period_start": df["date"].min().date().isoformat(),
                      "period_end": end.date().isoformat(), "samples": len(df),
                      **{f"n_{d}": int(cnt.get(d, 0)) for d in TAP_DETS}})
        log.info("tap_water %-22s %s to %s: %s", company, cover[-1]["period_start"], cover[-1]["period_end"],
                 ", ".join(f"{d} {int(cnt.get(d, 0)):,}" for d in TAP_DETS))
    s = _tap_units(pd.concat(parts, ignore_index=True))

    lk = pq.read_table(settings.out_dir / "ons_nspl" / "nspl.parquet", columns=["lsoa21cd", "msoa21cd"]).to_pandas()
    lk = lk.dropna().drop_duplicates("lsoa21cd").set_index("lsoa21cd")["msoa21cd"]
    s["lsoa21cd"] = s["lsoa_code"].where(s["lsoa_code"].isin(lk.index))
    s["msoa21cd"] = s["lsoa21cd"].map(lk)
    bad = s["lsoa21cd"].isna()
    log.info("tap_water: %s results, %s (%.1f%%) without a 2021 LSOA code (left out of the averages)",
             f"{len(s):,}", f"{bad.sum():,}", 100 * bad.mean())
    s = s[~bad]
    io.write_table(pa.Table.from_pandas(s.drop(columns=["lsoa_code"]), preserve_index=False), outs["samples"])
    io.write_table(pa.Table.from_pandas(_area_means(s, "lsoa21cd", "lsoa"), preserve_index=False), outs["lsoa"])
    io.write_table(pa.Table.from_pandas(_area_means(s, "msoa21cd", "msoa"), preserve_index=False), outs["msoa"])
    io.write_table(pa.Table.from_pandas(pd.DataFrame(cover), preserve_index=False), outs["companies"])
    return list(outs.values())


# ---------------------------------------------------------------------------- bathing waters
_BWQ_PROPS = ("?_pageSize=1000&_properties=samplingPoint.easting,samplingPoint.northing,"
              "latestComplianceAssessment.complianceClassification.name,latestComplianceAssessment.sampleYear,country.name")
# the same linked-data API for England (EA) and Wales (NRW)
BWQ_URLS = {"England": "https://environment.data.gov.uk/doc/bathing-water.json" + _BWQ_PROPS,
            "Wales": "https://environment.data.gov.uk/wales/bathing-waters/doc/bathing-water.json" + _BWQ_PROPS}
BW_SCORE = {"Excellent": 4, "Good": 3, "Sufficient": 2, "Poor": 1}


def _v(x):
    """A linked-data value: {'_value': ..} or a plain value."""
    if isinstance(x, dict):
        return x.get("_value", x.get("_about"))
    if isinstance(x, list):
        return _v(x[0]) if x else None
    return x


@source("bathing_water", order=70, keys=["id", "easting/northing"],
        description="EA and NRW bathing waters with their latest classification (England and Wales)")
def bathing_water(settings, params):
    out = settings.out("bathing_water") / "bathing_waters.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    items = []
    for nation, url in (params.get("urls") or BWQ_URLS).items():
        got = dl.get_json(url, timeout=max(settings.timeout, 300))["result"]["items"]
        log.info("bathing_water: %d sites from the %s API", len(got), nation)
        items += got
    rows = []
    for it in items:
        sp = it.get("samplingPoint") or {}
        lca = it.get("latestComplianceAssessment") or {}
        cls = _v((lca.get("complianceClassification") or {}).get("name")) if isinstance(lca, dict) else None
        yr = str(lca.get("sampleYear") or "").rsplit("/", 1)[-1] if isinstance(lca, dict) else ""
        types = " ".join(str(_v(t)) for t in (it.get("type") or []))
        kind = next((k for k in ("River", "Lake", "Transitional", "Coastal") if f"{k}BathingWater" in types), "")
        rows.append({"id": it.get("eubwidNotation") or str(it["_about"]).rsplit("/", 1)[-1],
                     "name": _v(it.get("name")),
                     "kind": {"Transitional": "estuary"}.get(kind, kind.lower()) or None,
                     "country": _v((it.get("country") or {}).get("name")),
                     "classification": cls, "class_year": int(yr) if yr.isdigit() else None,
                     "class_score": BW_SCORE.get(cls),
                     "easting": sp.get("easting"), "northing": sp.get("northing")})
    df = pd.DataFrame(rows)
    df = df[df["classification"].isin(list(BW_SCORE)) & df["easting"].notna()].reset_index(drop=True)
    df["class_score"] = df["class_score"].astype("Int64")
    log.info("bathing_water: %d sites (%s), classes %s", len(df), df["kind"].value_counts().to_dict(),
             df["classification"].value_counts().to_dict())
    io.write_table(pa.Table.from_pandas(df, preserve_index=False), out)
    return [out]
