"""VOA Council Tax stock of properties (England and Wales, LSOA).

* ``voa_ctsop``  shares of dwellings in each Council Tax band (CTSOP1.1) and by
  build period (CTSOP4.1), per 2021 LSOA. Counts are rounded to 10 by the VOA.
  Wales has band I and revalued in 2003, so its bands are not on England's scale.
  Suppressed counts ([c], under 5 dwellings) are taken as 0.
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

PAGE = "government/statistics/council-tax-stock-of-properties-{year}"
BANDS = list("abcdefghi")
# build periods (CTSOP4.1 columns) grouped into wider bands
PERIODS = {
    "pre_1919": ["bp_pre_1900", "bp_1900_1918"],
    "1919_1944": ["bp_1919_1929", "bp_1930_1939"],
    "1945_1972": ["bp_1945_1954", "bp_1955_1964", "bp_1965_1972"],
    "1973_1999": ["bp_1973_1982", "bp_1983_1992", "bp_1993_1999"],
    "2000_2008": ["bp_2000_2008"],
}


def _lsoa_rows(zpath, rx: str) -> pd.DataFrame:
    member = io.zip_members(zpath, rx)[0]
    t = io.read_csv_from_zip(zpath, member, strings=True).to_pandas()
    t = t[t["geography"].str.strip() == "LSOA"].copy()
    for c in t.columns:
        if c == "all_properties" or c.startswith(("band_", "bp_")):
            # [c] = suppressed (a handful of dwellings) and - = none: both count as 0; [z] (n/a) stays blank
            v = t[c].str.replace(",", "").replace({"[c]": "0", "-": "0"})
            t[c] = pd.to_numeric(v, errors="coerce")
    return t.rename(columns={"ecode": "lsoa21cd"})


@source("voa_ctsop", order=13, keys=["lsoa21cd"],
        description="VOA Council Tax stock of properties: shares by band and build period, LSOA (E&W)")
def voa_ctsop(settings, params):
    out = settings.out("voa_ctsop") / "ctsop_lsoa.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    this = dt.date.today().year
    year, a11 = govuk.latest_in_series(PAGE, range(this - 3, this + 1), r"^CTSOP1\.1")
    a41 = govuk.find_attachment(PAGE.format(year=year), r"^CTSOP4\.1")
    raw = settings.raw("voa_ctsop") / str(year)
    z11 = dl.download(a11["url"], raw / "ctsop1_1.zip", force=settings.force, timeout=settings.timeout)
    z41 = dl.download(a41["url"], raw / "ctsop4_1.zip", force=settings.force, timeout=settings.timeout)

    b = _lsoa_rows(z11, r"CTSOP1_1.*\.csv$")
    tot = b["all_properties"].where(b["all_properties"] > 0)
    df = pd.DataFrame({"lsoa21cd": b["lsoa21cd"], "dwellings": b["all_properties"]})
    for x in BANDS:
        df[f"band_{x}_pct"] = 100 * b[f"band_{x}"] / tot
    # average band, A = 1 ... I = 9 (from the band shares)
    w = np.column_stack([b[f"band_{x}"].fillna(0) for x in BANDS])
    df["band_mean"] = (w * np.arange(1, 10)).sum(1) / np.where(w.sum(1) > 0, w.sum(1), np.nan)

    p = _lsoa_rows(z41, r"CTSOP4_1.*\.csv$")
    p = p[p["band"].str.strip() == "All"].set_index("lsoa21cd")
    ptot = p["all_properties"].where(p["all_properties"] > 0)
    since = [c for c in p.columns if c.startswith("bp_20") and c[3:].isdigit() and int(c[3:]) >= 2009]
    groups = dict(PERIODS, **{"2009_on": since, "unknown": ["bp_unkw"]})
    # counts are rounded to 10, so a share can come out just over 100
    per = pd.DataFrame({f"built_{g}_pct": (100 * p[cols].sum(1, min_count=1) / ptot).clip(upper=100)
                        for g, cols in groups.items()})
    df = df.merge(per, left_on="lsoa21cd", right_index=True, how="left")
    io.write_table(pa.Table.from_pandas(df, preserve_index=False), out,
                   meta={"source": [a11["url"], a41["url"]], "year": year})
    return [out]
