"""Engineered features for the house price model, shared by the live model and the model lab.

Every sale-derived feature uses only sales from months strictly before the row's month, like the local
reference. Works on sales and on postcode rows for a future month (the map) alike.

Groups (names match the lab's feature_groups.json):
  extra_columns       Census counts turned into shares of their total
  reference_variants  ref_level, type_premium_sector, type_premium_district
  target_encoding     te_*_gap: mean gap from the reference over the 12 months before, shrunk to 0
  repeat_sales        prev_gap, months_since_prev (previous sale of the same address; sales only)
  epc_home            epc_floor_area, epc_rooms, ... (the home's matched EPC; sales only, see epc_match.py)
  space_interactions  rotated coordinates, share_same_type
  time_seasonal       month_of_year (already in the base frame)
  time_trend          time_index, ref_age_months
  time_momentum       3 month v 12 month reference changes
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import house_prices as hp

log = logging.getLogger(__name__)
LEAKY = ("hp_", "property_sales_", "sales_per_100_", "lr_")
ROT_ANGLES = (15, 30, 45, 60)
GROUP_COLUMNS = {
    "reference_variants": ["ref_level", "type_premium_sector", "type_premium_district"],
    "target_encoding": ["te_sector_gap", "te_district_gap", "te_sector_type_gap"],
    "repeat_sales": ["prev_gap", "months_since_prev"],
    "epc_home": ["epc_floor_area", "epc_rooms", "epc_efficiency", "epc_age_start", "epc_months_since_cert"],
    "space_interactions": [f"rot{a}_{xy}" for a in ROT_ANGLES for xy in "xy"] + ["share_same_type"],
    "time_seasonal": ["month_of_year"],
    "time_trend": ["time_index", "ref_age_months"],
    "time_momentum": ["momentum_ref", "momentum_sector", "momentum_district", "momentum_region", "r3_sector_type_n"],
}


def check_not_leaky(columns) -> None:
    bad = [c for c in columns if str(c).startswith(LEAKY)]
    if bad:
        raise ValueError(f"leaky columns in the feature lists: {bad}")


def share_name(col: str) -> str:
    return "share_" + col.split("_", 1)[1][:40]


def census_columns(census_shares: dict) -> list[str]:
    return [c for tot, parts in (census_shares or {}).items() for c in [tot, *parts]]


def groups_for(columns) -> set[str]:
    """Engineered groups needed to make ``columns``."""
    cols = set(columns)
    return {g for g, cs in GROUP_COLUMNS.items() if cols & set(cs)}


def join_prior(df: pd.DataFrame, stats: dict, level: str, prefix: str) -> pd.DataFrame:
    s = stats[level].rename(columns={f"{level}_mean": f"{prefix}_mean", f"{level}_n": f"{prefix}_n"})
    return df.join(s, on=hp.LEVELS[level] + ["month"])


class PriorStats:
    """Prior-only statistics behind the engineered features, built once from every sale (warm-up included).

    raw: sales from hp.prepare_sales; with_ref: the same after hp.add_reference.
    """

    def __init__(self, raw: pd.DataFrame, with_ref: pd.DataFrame, last_month: int, first_model_month: int,
                 groups: set[str], window: int = 12):
        self.first_model_month = first_model_month
        self.gap = self.r3 = self.mm = None
        if groups & {"target_encoding"}:
            g = with_ref[with_ref["ref"].notna()]
            self.gap = hp.prior_stats(g.assign(log_price=g["log_price"] - g["ref"]), window, last_month)
        if groups & {"time_momentum"}:
            self.r3 = hp.prior_stats(raw, 3, last_month)
        if groups & {"time_trend"}:
            self.mm = hp.prior_stats(raw.assign(log_price=raw["month"].astype("float64")), window, last_month)


def add_census_shares(X: pd.DataFrame, census_shares: dict) -> list[str]:
    """Replace Census counts with shares of their total (in place). Returns the new column names."""
    out = []
    for tot, parts in (census_shares or {}).items():
        for c in parts:
            if c in X and tot in X:
                name = share_name(c)
                X[name] = (X[c] / X[tot].where(X[tot] > 0)).astype("float32")
                out.append(name)
        X.drop(columns=[c for c in [tot, *parts] if c in X.columns], inplace=True)
    return out


def add_engineered(df: pd.DataFrame, X: pd.DataFrame, stats: PriorStats, groups: set[str], cfg: dict,
                   repeat: pd.DataFrame | None = None, epc: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add the engineered columns for ``groups`` to X (rows aligned with df).

    df needs sector, district, region, property_type, month and ref (and tid for repeat sales).
    X is hp.feature_frame output with Census shares already added.
    """
    k = cfg.get("target_encoding_smoothing", 20)
    s = df[["sector", "district", "region", "property_type", "month", "ref"]].copy()
    if stats.r3 is not None:
        for lvl in ("sector_type", "district_type", "region_type"):
            s = join_prior(s, stats.r3, lvl, f"r3_{lvl}")
    if stats.mm is not None:
        for lvl in ("sector_type", "district_type"):
            s = join_prior(s, stats.mm, lvl, f"mm_{lvl}")
    if stats.gap is not None:
        for lvl in ("sector", "district", "sector_type"):
            s = join_prior(s, stats.gap, lvl, f"te_{lvl}")
    s.index = X.index

    # reference structure (always cheap; ref_level is also used by the time groups). add_reference stores log1p(n)
    ms = cfg.get("min_sales", 5) - 1e-6
    ref_level = pd.Series(np.select([X["sector_type_n"] >= np.log1p(ms), X["district_type_n"] >= np.log1p(ms)],
                                    [0, 1], 2).astype("float32"), index=X.index)
    if "reference_variants" in groups:
        X["ref_level"] = ref_level
        X["type_premium_sector"] = (X["sector_type_mean"] - X["sector_mean"]).astype("float32")
        X["type_premium_district"] = (X["district_type_mean"] - X["district_mean"]).astype("float32")

    if "target_encoding" in groups:
        for lvl in ("sector", "district", "sector_type"):
            n = s[f"te_{lvl}_n"].fillna(0)
            X[f"te_{lvl}_gap"] = (s[f"te_{lvl}_mean"].fillna(0) * n / (n + k)).astype("float32")

    if "repeat_sales" in groups:
        if repeat is not None and "tid" in df:
            rs = repeat.reindex(df["tid"].to_numpy())
            X["prev_gap"] = rs["prev_gap"].to_numpy(np.float32)
            X["months_since_prev"] = rs["months_since_prev"].to_numpy(np.float32)
        else:                                       # postcode rows: no particular property
            X["prev_gap"] = np.float32(np.nan)
            X["months_since_prev"] = np.float32(np.nan)

    if "epc_home" in groups:
        cols = GROUP_COLUMNS["epc_home"]
        if epc is not None and "tid" in df:
            e = epc.reindex(df["tid"].to_numpy())
            for c in cols:
                X[c] = e[c].to_numpy(np.float32)
        else:                                       # postcode rows: no particular home
            for c in cols:
                X[c] = np.float32(np.nan)

    if "space_interactions" in groups:
        for a in ROT_ANGLES:
            r = np.deg2rad(a)
            X[f"rot{a}_x"] = (X["easting"] * np.cos(r) + X["northing"] * np.sin(r)).astype("float32")
            X[f"rot{a}_y"] = (X["northing"] * np.cos(r) - X["easting"] * np.sin(r)).astype("float32")
        types = (cfg.get("census_shares") or {}).get("ts044_total_all_households", [])
        same = pd.Series(np.nan, index=X.index, dtype="float32")
        pt = df["property_type"].to_numpy()
        for t, c in zip("DSTF", types):
            c = share_name(c)
            if c in X:
                m = pt == t
                same[m] = X.loc[m, c]
        X["share_same_type"] = same.astype("float32")

    if "time_trend" in groups:
        X["time_index"] = (df["month"].to_numpy() - stats.first_model_month).astype("float32")
        mm = s["mm_sector_type_mean"].where(ref_level == 0, s["mm_district_type_mean"])
        X["ref_age_months"] = (df["month"].to_numpy() - mm).astype("float32")
    if "time_momentum" in groups:
        for lvl, short in (("sector_type", "sector"), ("district_type", "district"), ("region_type", "region")):
            X[f"momentum_{short}"] = (s[f"r3_{lvl}_mean"] - s["ref"] - X[f"{lvl}_mean"]).astype("float32")
        X["momentum_ref"] = (s["r3_region_type_mean"].where(ref_level == 2, s["r3_district_type_mean"].where(
            ref_level == 1, s["r3_sector_type_mean"])) - s["ref"]).astype("float32")
        X["r3_sector_type_n"] = np.log1p(s["r3_sector_type_n"].fillna(0)).astype("float32")
    return X


def repeat_sales(raw_dir, full: pd.DataFrame) -> pd.DataFrame:
    """Previous sale of the same address (postcode + PAON + SAON + street) in an earlier month, by tid.

    full: every sale with tid, month, log_price and ref. Addresses come from the raw yearly Price Paid files
    (<raw_dir>/land_registry/pp-*.csv) and are only hashed to match sales; none are kept.
    """
    raw = sorted((raw_dir / "land_registry").glob("pp-*.csv"))
    if not raw:
        raise FileNotFoundError(f"repeat sales need the yearly Price Paid files in {raw_dir / 'land_registry'}")
    parts = []
    for f in raw:
        d = pd.read_csv(f, header=None, usecols=[0, 3, 7, 8, 9], dtype=str, keep_default_na=False)
        key = (d[3] + "|" + d[7] + "|" + d[8] + "|" + d[9]).str.upper()
        parts.append(pd.DataFrame({"tid": hp.tid_hash(d[0]),
                                   "addr": pd.util.hash_pandas_object(key, index=False).to_numpy()}))
        log.info("repeat sales: read %s (%s rows)", f.name, f"{len(d):,}")
    addr = pd.concat(parts).drop_duplicates("tid")
    s = full[["tid", "month", "log_price", "ref"]].merge(addr, on="tid", how="left")
    s = s.sort_values(["addr", "month"], kind="stable")
    same = s["addr"].eq(s["addr"].shift()) & s["addr"].notna()
    prev_m, prev_lp, prev_ref = s["month"].shift(), s["log_price"].shift(), s["ref"].shift()
    ok = same & (prev_m < s["month"])
    out = pd.DataFrame({"tid": s["tid"],
                        "prev_gap": np.where(ok, prev_lp - prev_ref, np.nan),
                        "months_since_prev": np.where(ok, s["month"] - prev_m, np.nan)})
    log.info("repeat sales: %s sales have an earlier sale of the same address", f"{int(ok.sum()):,}")
    return out.drop_duplicates("tid").set_index("tid")
