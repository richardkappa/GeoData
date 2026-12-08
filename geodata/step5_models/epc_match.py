"""Match Land Registry sales to the home's Energy Performance Certificate (England and Wales).

Each sale's address (PAON, SAON) from the raw yearly Price Paid files is matched to the latest EPC of a home
in the same postcode, by the house and flat numbers in both addresses (or the house name when there is no
number). A key that fits more than one home in the postcode is dropped rather than guessed.

Rules, first match wins:
  1. numbers   every number in SAON + PAON equals every number in the EPC's first address line
  2. flat      the SAON's numbers alone (EPC first lines often leave out the building number)
  3. name      SAON + PAON, or PAON alone, equals the start of the EPC first line (houses without numbers)

The sale then takes the home's latest certificate lodged in or before the month of the sale
(``epc_history.parquet``), so the model only sees what was known when the home was sold; ``which="latest"``
uses the newest certificate instead (for comparisons). The result is keyed by the hashed transaction id and
holds only home details (floor area, rooms, energy efficiency, age, months since the certificate): no addresses.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import house_prices as hp

log = logging.getLogger(__name__)
COLUMNS = ["epc_floor_area", "epc_rooms", "epc_efficiency", "epc_age_start", "epc_months_since_cert"]
EPC_COLS = ["postcode_ns", "address1", "home_id"]
HIST_COLS = ["home_id", "lodgement_date", "total_floor_area", "number_habitable_rooms", "current_energy_efficiency",
             "age_start", "is_flat"]


def _norm(s: pd.Series) -> pd.Series:
    """Upper case, punctuation to spaces, '12 A' -> '12A', single spaces."""
    s = s.fillna("").astype(str).str.upper().str.replace(r"[^A-Z0-9]+", " ", regex=True)
    s = s.str.replace(r"\b(\d+) ([A-Z])\b", r"\1\2", regex=True)
    return s.str.strip()


def _numbers(s: pd.Series) -> pd.Series:
    """Sorted tokens that contain a digit ('' if none)."""
    return s.str.findall(r"\b[A-Z]*\d[A-Z0-9]*\b").map(lambda t: " ".join(sorted(t)))


def _unique(keys: pd.Series, pc: pd.Series) -> pd.Series:
    """postcode|key -> EPC row position, for keys held by exactly one home in the postcode."""
    k = (pc + "|" + keys)[keys != ""]
    counts = k.value_counts()
    k = k[k.isin(counts.index[counts == 1])]
    return pd.Series(k.index.to_numpy(), index=k.to_numpy())


def load_epc(epc_file: Path, postcodes: set) -> pd.DataFrame:
    e = pq.read_table(epc_file, columns=EPC_COLS).to_pandas()
    e = e[e["postcode_ns"].isin(postcodes)].reset_index(drop=True)
    a = _norm(e["address1"])
    e["num"] = _numbers(a)
    e["name"] = _norm(e["address1"].fillna("").str.split(",").str[0]).where(e["num"] == "", "")
    return e.drop(columns=["address1"])


def read_sale_addresses(raw_dir: Path) -> pd.DataFrame:
    raw = sorted((raw_dir / "land_registry").glob("pp-*.csv"))
    if not raw:
        raise FileNotFoundError(f"EPC matching needs the yearly Price Paid files in {raw_dir / 'land_registry'}")
    parts = []
    for f in raw:
        d = pd.read_csv(f, header=None, usecols=[0, 3, 4, 7, 8], dtype=str, keep_default_na=False)
        parts.append(pd.DataFrame({"tid": hp.tid_hash(d[0]),
                                   "postcode_ns": d[3].str.replace(" ", "").str.upper(),
                                   "lr_type": d[4], "paon": _norm(d[7]), "saon": _norm(d[8])}))
    return pd.concat(parts, ignore_index=True).drop_duplicates("tid")


def match(sales: pd.DataFrame, epc: pd.DataFrame) -> pd.DataFrame:
    """sales: tid, postcode_ns, paon, saon. Returns tid, epc row position and the rule that matched."""
    pc_s, pc_e = sales["postcode_ns"], epc["postcode_ns"]
    both = (sales["saon"] + " " + sales["paon"]).str.strip()
    by_num = _unique(epc["num"], pc_e)
    by_name = _unique(epc["name"], pc_e)
    tries = [
        ("numbers", by_num, pc_s + "|" + _numbers(both)),
        ("flat", by_num, (pc_s + "|" + _numbers(sales["saon"])).where(sales["saon"] != "", "")),
        ("name", by_name, (pc_s + "|" + both).where(_numbers(both) == "", "")),
        ("name", by_name, (pc_s + "|" + sales["paon"]).where(_numbers(sales["paon"]) == "", "")),
    ]
    pos = pd.Series(np.nan, index=sales.index)
    rule = pd.Series("", index=sales.index, dtype=object)
    for name, table, key in tries:
        todo = pos.isna() & ~key.str.endswith("|") & (key != "")
        hit = key[todo].map(table)
        hit = hit.dropna()
        pos.loc[hit.index] = hit
        rule.loc[hit.index] = name
    ok = pos.notna()
    return pd.DataFrame({"tid": sales.loc[ok, "tid"].to_numpy(), "epc_row": pos[ok].astype(np.int64).to_numpy(),
                         "rule": rule[ok].to_numpy()})


def epc_for_sales(data_dir: Path, raw_dir: Path, full: pd.DataFrame, cache: Path | None = None,
                  which: str = "pre_sale") -> pd.DataFrame:
    """EPC home details per sale, indexed by tid. full: every sale with tid, postcode_ns, month, property_type.

    The address match (tid -> home) is cached in ``cache`` and rebuilt when the EPC or Price Paid files are newer.
    """
    ed = data_dir / "1_extract" / "epc"
    epc_file, hist_file = ed / "epc_latest.parquet", ed / "epc_history.parquet"
    for f in (epc_file, hist_file):
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: run step 1 for the epc source first")
    raws = sorted((raw_dir / "land_registry").glob("pp-*.csv"))
    newest = max([epc_file.stat().st_mtime] + [f.stat().st_mtime for f in raws])
    if cache is not None and cache.exists() and cache.stat().st_mtime > newest:
        m = pd.read_parquet(cache)
    else:
        addr = read_sale_addresses(raw_dir)
        addr = addr[addr["tid"].isin(full["tid"])].reset_index(drop=True)
        epc = load_epc(epc_file, set(addr["postcode_ns"]))
        m = match(addr, epc)
        m = pd.DataFrame({"tid": m["tid"].to_numpy(), "rule": m["rule"].to_numpy(),
                          "home_id": epc["home_id"].to_numpy()[m["epc_row"].to_numpy()]})
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            m.to_parquet(cache, index=False)

    h = pd.read_parquet(hist_file, columns=HIST_COLS)
    h = h[h["home_id"].isin(m["home_id"])]
    d = pd.to_datetime(h["lodgement_date"])
    h = h.assign(epc_month=(d.dt.year * 12 + d.dt.month - 1).astype("int64")).drop(columns="lodgement_date")
    s = m.merge(full[["tid", "month", "property_type"]], on="tid", how="inner").drop_duplicates("tid")
    s["month"] = s["month"].astype("int64")
    n_matched = len(s)
    if which == "latest":
        s = s.merge(h.sort_values("epc_month").drop_duplicates("home_id", keep="last"), on="home_id", how="inner")
    else:                                           # latest certificate lodged in or before the sale month
        s = pd.merge_asof(s.sort_values("month"), h.sort_values("epc_month"), left_on="month",
                          right_on="epc_month", by="home_id", direction="backward").dropna(subset=["epc_month"])
    n_cert = len(s)
    # a house matched to a flat certificate (or the reverse) is a wrong match: drop it
    s = s[s["is_flat"].astype(bool) == (s["property_type"] == "F")]
    out = pd.DataFrame({"epc_floor_area": s["total_floor_area"], "epc_rooms": s["number_habitable_rooms"],
                        "epc_efficiency": s["current_energy_efficiency"], "epc_age_start": s["age_start"],
                        "epc_months_since_cert": s["month"] - s["epc_month"]}).astype("float32")
    out.index = s["tid"].to_numpy()
    n = full["tid"].nunique()
    log.info("epc (%s): %s of %s sales matched to a home (%.1f%%), %s with a certificate (%.1f%%), "
             "%s after the flat/house check (%.1f%%); by rule: %s", which, f"{n_matched:,}", f"{n:,}",
             100 * n_matched / n, f"{n_cert:,}", 100 * n_cert / n, f"{len(out):,}", 100 * len(out) / n,
             m["rule"].value_counts().to_dict())
    return out[COLUMNS]
