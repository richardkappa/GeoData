"""Domestic Energy Performance Certificates (England and Wales).

* ``epc``  the latest certificate of each home (by UPRN, else by postcode + address), then
  summaries per postcode and per LSOA: floor area, rooms, energy rating, age and tenure.
  ``epc_history.parquet`` keeps every certificate's home details (no address, only the home key)
  so step 5 can use the certificate in force at the time of each sale.

The bulk file needs a (free) GOV.UK One Login: download "domestic-csv.zip" from
https://get-energy-performance-data.communities.gov.uk/ and put it in data/1_raw/epc/.
The per-home table keeps addresses for a later match to Land Registry sales; it stays
in data/ (git-ignored) and nothing with an address goes into any public output.
"""
from __future__ import annotations

import logging
import re
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .. import io
from ..postcode import add_postcode_ns
from . import source

log = logging.getLogger(__name__)

COLS = ["uprn", "address1", "postcode", "property_type", "built_form", "total_floor_area",
        "number_habitable_rooms", "current_energy_rating", "current_energy_efficiency",
        "construction_age_band", "tenure", "lodgement_date", "local_authority"]
MIN_CERTS = 3            # postcode summaries need at least this many homes (else blank)


def _age_start(band: pd.Series) -> pd.Series:
    """'England and Wales: 1930-1949' -> 1930, 'before 1900' -> 1899, '2012 onwards' -> 2012, '1987' -> 1987."""
    s = band.fillna("").str.lower()
    year = pd.to_numeric(s.str.extract(r"(\d{4})", expand=False), errors="coerce")
    return year.where(~s.str.contains("before|pre-"), 1899)


def _home_key(t: pd.DataFrame) -> pd.Series:
    """UPRN where there is one, else postcode + first address line."""
    uprn = t["uprn"].fillna("").str.strip()
    addr = t["postcode"].fillna("").str.replace(" ", "").str.upper() + "|" + \
        t["address1"].fillna("").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    return ("U" + uprn).where(uprn != "", "A" + addr)


def _latest(t: pd.DataFrame) -> pd.DataFrame:
    """Keep the newest certificate per home."""
    if "home_key" not in t:
        t = t.assign(home_key=_home_key(t))
    return t.sort_values("lodgement_date").drop_duplicates("home_key", keep="last")


def _history(t: pd.DataFrame) -> pd.DataFrame:
    """Every certificate's home details, keyed by a hash of the home key (no address)."""
    return pd.DataFrame({
        "home_id": pd.util.hash_pandas_object(t["home_key"].astype(str), index=False).to_numpy(),
        "lodgement_date": pd.to_datetime(t["lodgement_date"].astype(str), errors="coerce").to_numpy(),
        "total_floor_area": pd.to_numeric(t["total_floor_area"], errors="coerce").astype("float32").to_numpy(),
        "number_habitable_rooms": pd.to_numeric(t["number_habitable_rooms"], errors="coerce").astype("float32").to_numpy(),
        "current_energy_efficiency": pd.to_numeric(t["current_energy_efficiency"], errors="coerce").astype("float32").to_numpy(),
        "age_start": _age_start(t["construction_age_band"].astype(str)).astype("float32").to_numpy(),
        "is_flat": t["property_type"].isin(["Flat", "Maisonette"]).to_numpy(bool),
    })


def _read_year(z: zipfile.ZipFile, member: str, hist: list) -> pd.DataFrame:
    conv = pacsv.ConvertOptions(include_columns=COLS, column_types={c: pa.string() for c in COLS},
                                strings_can_be_null=True)
    parts = []
    with z.open(member) as f:
        reader = pacsv.open_csv(f, read_options=pacsv.ReadOptions(block_size=1 << 25, use_threads=False),
                                parse_options=pacsv.ParseOptions(newlines_in_values=True), convert_options=conv)
        for batch in reader:
            b = batch.to_pandas(types_mapper=pd.ArrowDtype)                     # Arrow strings: far less memory
            b["home_key"] = _home_key(b)
            hist.append(_history(b))
            parts.append(_latest(b))
    return _latest(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame(columns=COLS)


def _summaries(df: pd.DataFrame, key: str, min_n: int = 1) -> pd.DataFrame:
    g = df.groupby(key)
    out = pd.DataFrame({"certificates": g.size()})
    out["floor_area_median"] = g["total_floor_area"].median()
    out["rooms_median"] = g["number_habitable_rooms"].median()
    out["efficiency_median"] = g["current_energy_efficiency"].median()
    flags = {
        "rating_abc_pct": df["current_energy_rating"].isin(list("ABC")),
        "rating_efg_pct": df["current_energy_rating"].isin(list("EFG")),
        "built_pre_1930_pct": df["age_start"] < 1930,
        "built_1930_1982_pct": df["age_start"].between(1930, 1982),
        "built_1983_2011_pct": df["age_start"].between(1983, 2011),
        "built_2012_on_pct": df["age_start"] >= 2012,
        "flat_pct": df["property_type"].isin(["Flat", "Maisonette"]),
        "detached_pct": df["built_form"].str.startswith("Detached", na=False),
        "private_rented_pct": df["tenure_group"] == "private_rented",
        "social_rented_pct": df["tenure_group"] == "social_rented",
    }
    known = {"rating": df["current_energy_rating"].isin(list("ABCDEFG")), "built": df["age_start"].notna(),
             "flat": df["property_type"].notna(), "detached": df["built_form"].notna(),
             "private": df["tenure_group"].notna(), "social": df["tenure_group"].notna()}
    for name, flag in flags.items():
        k = known[name.split("_")[0]]
        num = flag.astype(float).where(k).groupby(df[key]).sum()
        den = k.groupby(df[key]).sum()
        out[name] = (100 * num / den.where(den > 0)).round(1)
    if min_n > 1:
        out.loc[out["certificates"] < min_n, out.columns.drop("certificates")] = np.nan
    return out.reset_index()


@source("epc", order=35, keys=["postcode_ns", "lsoa21cd", "uprn"],
        description="Domestic EPCs (E&W): latest certificate per home, summaries by postcode and LSOA")
def epc(settings, params):
    out_dir = settings.out("epc")
    outs = [out_dir / "epc_latest.parquet", out_dir / "epc_postcode.parquet", out_dir / "epc_lsoa.parquet",
            out_dir / "epc_history.parquet"]
    if all(io.is_fresh(p, settings.reprocess or settings.force) for p in outs):
        return outs
    src = settings.raw("epc") / params.get("file", "domestic-csv.zip")
    if not src.exists():
        raise FileNotFoundError(f"{src} missing: download domestic-csv.zip from "
                                "https://get-energy-performance-data.communities.gov.uk/ (GOV.UK One Login)")
    with zipfile.ZipFile(src) as z:
        members = sorted(n for n in z.namelist() if re.search(r"certificates-\d{4}\.csv$", n))
        years, hist = [], []
        for m in members:
            years.append(_read_year(z, m, hist))
            log.info("epc %s: %s homes", m, f"{len(years[-1]):,}")
    df = _latest(pd.concat(years, ignore_index=True))
    del years
    h = pd.concat(hist, ignore_index=True)
    del hist
    h.loc[~h["total_floor_area"].between(10, 2000), "total_floor_area"] = np.nan
    h.loc[~h["number_habitable_rooms"].between(1, 50), "number_habitable_rooms"] = np.nan
    h.loc[~h["age_start"].between(1600, 2030), "age_start"] = np.nan
    h = h.dropna(subset=["lodgement_date"]).drop_duplicates(["home_id", "lodgement_date"], keep="last")
    io.write_table(pa.Table.from_pandas(h, preserve_index=False), outs[3], meta={"file": src.name})
    log.info("epc history: %s certificates", f"{len(h):,}")
    del h

    for c in ("total_floor_area", "number_habitable_rooms", "current_energy_efficiency"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["total_floor_area"].between(10, 2000), "total_floor_area"] = np.nan      # typos
    df.loc[~df["number_habitable_rooms"].between(1, 50), "number_habitable_rooms"] = np.nan
    df["age_start"] = _age_start(df["construction_age_band"])
    ten = df["tenure"].fillna("").str.lower()
    df["tenure_group"] = np.select([ten.str.contains("owner"), ten.str.contains("social"),
                                    ten.str.contains("private")],
                                   ["owner_occupied", "social_rented", "private_rented"], None)
    df["lodgement_date"] = pd.to_datetime(df["lodgement_date"], errors="coerce").dt.date
    df["home_id"] = pd.util.hash_pandas_object(df["home_key"].astype(str), index=False).to_numpy()
    t = add_postcode_ns(pa.Table.from_pandas(df.drop(columns=["home_key"]), preserve_index=False), "postcode")
    io.write_table(t, outs[0], meta={"file": src.name})
    df["postcode_ns"] = t["postcode_ns"].to_numpy(zero_copy_only=False)   # by position, not index
    del t

    pc = _summaries(df[df["postcode_ns"].notna()], "postcode_ns", params.get("min_certificates", MIN_CERTS))
    io.write_table(pa.Table.from_pandas(pc, preserve_index=False), outs[1], meta={"file": src.name})
    nspl = pq.read_table(settings.out("ons_nspl") / "nspl.parquet", columns=["postcode_ns", "lsoa21cd"]).to_pandas()
    df = df.merge(nspl, on="postcode_ns", how="inner")
    ls = _summaries(df[df["lsoa21cd"].notna()], "lsoa21cd")
    io.write_table(pa.Table.from_pandas(ls, preserve_index=False), outs[2], meta={"file": src.name})
    log.info("epc: %s homes, %s postcodes, %s LSOAs", f"{len(df):,}", f"{len(pc):,}", f"{len(ls):,}")
    return outs
