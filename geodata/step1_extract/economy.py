"""Rents and local economy.

* ``private_rents``    ONS Price Index of Private Rents (PIPR): latest average monthly rent per local
  authority (all homes and by bedrooms), its annual change and the 5-year change of the index.
* ``business_counts``  Nomis: UK Business Counts (workplaces, by size band) and BRES employment (jobs)
  per MSOA, with jobs and workplaces per resident (Census 2021 residents).
"""
from __future__ import annotations

import logging
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .. import download as dl
from .. import io
from . import source

log = logging.getLogger(__name__)

PIPR_PAGE = "https://www.ons.gov.uk/economy/inflationandpriceindices/datasets/priceindexofprivaterentsukmonthlypricestatistics"
RENT_COLS = {"Rental price": "rent_pcm", "Rental price one bed": "rent_1bed_pcm", "Rental price two bed": "rent_2bed_pcm",
             "Rental price three bed": "rent_3bed_pcm", "Rental price four or more bed": "rent_4bed_pcm",
             "Annual change": "rent_annual_change_pct"}


@source("private_rents", order=14, keys=["lad26cd"],
        description="ONS Price Index of Private Rents: average rent and its change by local authority")
def private_rents(settings, params):
    out = settings.out("private_rents") / "rents_la.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    links = re.findall(r'href="(/file\?uri=[^"]+\.xlsx)"', dl.get_text(PIPR_PAGE))
    if not links:
        raise LookupError(f"no .xlsx link on {PIPR_PAGE}")
    url = "https://www.ons.gov.uk" + links[0]                 # the page lists the newest edition first
    release = url.split("/")[-2]                              # e.g. 18november2026
    f = dl.download(url, settings.raw("private_rents") / f"pipr_{release}.xlsx", force=settings.force,
                    timeout=settings.timeout)
    d = pd.read_excel(f, sheet_name="Table 1", header=2, engine="calamine")
    d["Time period"] = pd.to_datetime(d["Time period"], errors="coerce")
    last = d["Time period"].max()
    cur = d[d["Time period"] == last].set_index("Area code")
    old = d[d["Time period"] == last - pd.DateOffset(years=5)].set_index("Area code")
    df = pd.DataFrame({new: pd.to_numeric(cur[c], errors="coerce") for c, new in RENT_COLS.items()})
    df["rent_change_5y"] = (pd.to_numeric(cur["Index"], errors="coerce") /
                            pd.to_numeric(old["Index"], errors="coerce").reindex(cur.index) - 1).round(4)
    df = df[df.index.str.match(r"^[EWSN]\d{8}$", na=False)].rename_axis("lad26cd").reset_index()
    io.write_table(pa.Table.from_pandas(df, preserve_index=False), out,
                   meta={"source": url, "month": f"{last:%Y-%m}"})
    log.info("private rents: %d areas, %s", len(df), f"{last:%Y-%m}")
    return [out]


NOMIS = "https://www.nomisweb.co.uk/api/v01/dataset/{ds}.data.csv"
SIZEBANDS = {0: "units", 10: "units_micro", 20: "units_small", 30: "units_medium", 40: "units_large"}


def _nomis(ds: str, **q) -> pd.DataFrame:
    """One Nomis query for every 2021 MSOA (geography TYPE152), latest date, paged by Nomis's 25,000 row limit."""
    import io as _io
    rows, offset = [], 0
    while True:
        params = dict(geography="TYPE152", date="latest", measures=20100, recordoffset=offset, recordlimit=25000,
                      select="date_name,geography_code,obs_value", **q)
        txt = dl.get_text(NOMIS.format(ds=ds), params=params)
        part = pd.read_csv(_io.StringIO(txt))
        rows.append(part)
        if len(part) < 25000:
            break
        offset += 25000
    return pd.concat(rows, ignore_index=True)


@source("business_counts", order=15, keys=["msoa21cd"],
        description="Nomis UK Business Counts (workplaces by size) and BRES jobs per MSOA (England and Wales)")
def business_counts(settings, params):
    out = settings.out("business_counts") / "business_msoa.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    parts, years = [], {}
    for band, name in SIZEBANDS.items():          # NM_141_1: local units (workplaces), all industries
        u = _nomis("NM_141_1", industry=37748736, employment_sizeband=band, legal_status=0)
        years["business_counts"] = str(u["DATE_NAME"].iloc[0])
        parts.append(u.set_index("GEOGRAPHY_CODE")["OBS_VALUE"].rename(name))
    for status, name in {4: "jobs", 1: "employees"}.items():   # NM_189_1: BRES open access, rounded counts
        b = _nomis("NM_189_1", industry=37748736, employment_status=status, measure=1)
        years["bres"] = str(b["DATE_NAME"].iloc[0])
        parts.append(b.set_index("GEOGRAPHY_CODE")["OBS_VALUE"].rename(name))
    df = pd.concat(parts, axis=1).rename_axis("msoa21cd")
    for c in ("micro", "small", "medium", "large"):
        df[f"units_{c}_pct"] = (100 * df[f"units_{c}"] / df["units"].where(df["units"] > 0)).round(1)

    # residents per MSOA from Census 2021 output areas
    res_f = settings.out("census_2021") / "ts001_oa.parquet"
    if res_f.exists():
        oa = pq.read_table(res_f).to_pandas()
        tot = next(c for c in oa.columns if c.startswith("ts001_total"))
        nspl = pq.read_table(settings.out("ons_nspl") / "nspl.parquet", columns=["oa21cd", "msoa21cd"]).to_pandas()
        lk = nspl.dropna().drop_duplicates("oa21cd")
        res = oa[["oa21cd", tot]].merge(lk, on="oa21cd").groupby("msoa21cd")[tot].sum()
        df["residents"] = res.reindex(df.index)
        df["jobs_per_resident"] = (df["jobs"] / df["residents"].where(df["residents"] > 0)).round(3)
        df["units_per_1000_residents"] = (1000 * df["units"] / df["residents"].where(df["residents"] > 0)).round(1)
    df = df.drop(columns=[f"units_{c}" for c in ("micro", "small", "medium", "large")]).reset_index()
    io.write_table(pa.Table.from_pandas(df, preserve_index=False), out, meta={"years": years})
    log.info("business counts: %d MSOAs (UBC %s, BRES %s)", len(df), years.get("business_counts"), years.get("bres"))
    return [out]
