"""Build the lab dataset once: sales with the champion's features plus the engineered candidates.

Reuses ``05_house_prices.load_data`` and the reference code in ``house_prices.py``. Every sale-derived feature
uses only sales from months strictly before the sale's month, like the local reference itself.
Writes cache/sales.parquet (one row per sale: ids, split, target), cache/X.parquet and cache/feature_groups.json.
"""
from __future__ import annotations

import copy
import importlib.util
import logging

import numpy as np
import pandas as pd

from geodata.config import REPO_ROOT
from geodata.step5_models import house_prices as hp

from .common import Run

log = logging.getLogger("model_lab")
LEAKY = ("hp_", "property_sales_", "sales_per_100_", "lr_")
TIME_GROUPS = ("seasonal", "trend", "momentum")
TIME_SETTINGS = {"none": (), "seasonal": ("seasonal",), "all": TIME_GROUPS}


def step5_module():
    """05_house_prices.py (its name starts with a digit, so import it by path)."""
    spec = importlib.util.spec_from_file_location("house_prices_cli", REPO_ROOT / "05_house_prices.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lab_base_config(run: Run) -> dict:
    cfg = copy.deepcopy(run.base)
    shares = run.cfg.get("census_shares") or {}
    census = [c for tot, parts in shares.items() for c in [tot, *parts]]
    cfg["features"] = list(cfg["features"]) + list(run.cfg.get("extra_features") or [])
    cfg["lookup_features"] = list(cfg["lookup_features"]) + list(run.cfg.get("extra_lookup") or []) + census
    bad = [c for c in cfg["features"] + cfg["lookup_features"] if c.startswith(LEAKY)]
    if bad:
        raise ValueError(f"leaky columns in the feature lists: {bad}")
    return cfg


def share_name(col: str) -> str:
    return "share_" + col.split("_", 1)[1][:40]


def join_prior(df: pd.DataFrame, stats: dict, level: str, prefix: str) -> pd.DataFrame:
    s = stats[level].rename(columns={f"{level}_mean": f"{prefix}_mean", f"{level}_n": f"{prefix}_n"})
    return df.join(s, on=hp.LEVELS[level] + ["month"])


def repeat_sales(settings, full: pd.DataFrame) -> pd.DataFrame:
    """Previous sale of the same address (postcode + PAON + SAON + street) in an earlier month.

    Addresses come from the raw yearly Price Paid files and are used only to match sales; none are kept.
    """
    raw = sorted((settings.raw_dir / "land_registry").glob("pp-*.csv"))
    parts = []
    for f in raw:
        d = pd.read_csv(f, header=None, usecols=[0, 3, 7, 8, 9], dtype=str, keep_default_na=False)
        key = (d[3] + "|" + d[7] + "|" + d[8] + "|" + d[9]).str.upper()
        parts.append(pd.DataFrame({"tid": hp.tid_hash(d[0]), "addr": pd.util.hash_pandas_object(key, index=False).to_numpy()}))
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


def build(run: Run, settings) -> None:
    if (run.cache / "X.parquet").exists():
        log.info("dataset cached in %s", run.cache)
        return
    mod = step5_module()
    cfg = lab_base_config(run)
    data = mod.load_data(settings, cfg)              # hp.Data: sales after warm-up with the 12 month reference
    sales = data.sales
    k = run.cfg.get("target_encoding_smoothing", 20)

    # all sales (warm-up included) with their reference, for the prior-only features
    pp = pd.read_parquet(settings.data_dir / "1_extract" / "land_registry" / "price_paid.parquet", columns=mod.PP_COLS)
    full = hp.prepare_sales(pp, data.lookup, cfg)
    del pp
    raw_full = full.copy()
    full = hp.add_reference(full, data.stats, cfg.get("min_sales", 5))
    last = data.last_month

    # 3 month references (market momentum) and the mean month of the reference sales (reference age)
    stats3 = hp.prior_stats(raw_full, 3, last)
    statsm = hp.prior_stats(raw_full.assign(log_price=raw_full["month"].astype("float64")), 12, last)
    # time-safe target encoding: mean gap from the reference over the 12 months before, shrunk to 0
    g = full[full["ref"].notna()]
    statsg = hp.prior_stats(g.assign(log_price=g["log_price"] - g["ref"]), 12, last)
    del raw_full, g

    X = data.X(sales)
    groups = {"champion": [c for c in X.columns if c in hp.CATEGORICAL or c in ("ref",) or c.endswith(("_mean", "_n"))
                           or c in run.base["features"] or c in run.base["lookup_features"]]}
    groups["champion"] = [c for c in groups["champion"] if c != "month_of_year"]

    # census counts -> shares
    shares = []
    for tot, parts in (run.cfg.get("census_shares") or {}).items():
        for c in parts:
            name = share_name(c)
            X[name] = (X[c] / X[tot].where(X[tot] > 0)).astype("float32")
            shares.append(name)
        X = X.drop(columns=[c for c in [tot, *parts] if c in X.columns])
    extra = [c for c in (run.cfg.get("extra_features") or []) + (run.cfg.get("extra_lookup") or []) if c in X.columns]
    groups["extra_columns"] = extra + shares

    s = sales[["sector", "district", "region", "property_type", "month", "ref"]].copy()
    for lvl in ("sector_type", "district_type", "region_type"):
        s = join_prior(s, stats3, lvl, f"r3_{lvl}")
    for lvl in ("sector_type", "district_type"):
        s = join_prior(s, statsm, lvl, f"mm_{lvl}")
    for lvl in ("sector", "district", "sector_type"):
        s = join_prior(s, statsg, lvl, f"te_{lvl}")

    # reference structure (not time based); add_reference stores log1p(n)
    ms = cfg.get("min_sales", 5) - 1e-6
    lvl_used = np.select([X["sector_type_n"] >= np.log1p(ms), X["district_type_n"] >= np.log1p(ms)], [0, 1], 2)
    X["ref_level"] = lvl_used.astype("float32")
    X["type_premium_sector"] = (X["sector_type_mean"] - X["sector_mean"]).astype("float32")
    X["type_premium_district"] = (X["district_type_mean"] - X["district_mean"]).astype("float32")
    groups["reference_variants"] = ["ref_level", "type_premium_sector", "type_premium_district"]

    # time-safe target encoding of district / sector
    for lvl in ("sector", "district", "sector_type"):
        n = s[f"te_{lvl}_n"].fillna(0)
        X[f"te_{lvl}_gap"] = (s[f"te_{lvl}_mean"].fillna(0) * n / (n + k)).astype("float32")
    groups["target_encoding"] = ["te_sector_gap", "te_district_gap", "te_sector_type_gap"]

    # repeat sales
    rs = repeat_sales(settings, full).reindex(sales["tid"].to_numpy())
    X["prev_gap"] = rs["prev_gap"].to_numpy(np.float32)
    X["months_since_prev"] = rs["months_since_prev"].to_numpy(np.float32)
    groups["repeat_sales"] = ["prev_gap", "months_since_prev"]

    # space: rotated coordinates; interaction: share of local homes of the sale's type
    for a in (15, 30, 45, 60):
        r = np.deg2rad(a)
        X[f"rot{a}_x"] = (X["easting"] * np.cos(r) + X["northing"] * np.sin(r)).astype("float32")
        X[f"rot{a}_y"] = (X["northing"] * np.cos(r) - X["easting"] * np.sin(r)).astype("float32")
    tshare = {t: share_name(c) for t, c in zip("DSTF", (run.cfg.get("census_shares") or {}).get("ts044_total_all_households", []))}
    X["share_same_type"] = np.nan
    for t, c in tshare.items():
        if c in X:
            m = (sales["property_type"] == t).to_numpy()
            X.loc[m, "share_same_type"] = X.loc[m, c]
    X["share_same_type"] = X["share_same_type"].astype("float32")
    groups["space_interactions"] = [f"rot{a}_{xy}" for a in (15, 30, 45, 60) for xy in "xy"] + ["share_same_type"]

    # time variables, in three switchable groups
    first_model_month = int(sales["month"].min())
    X["time_index"] = (sales["month"] - first_model_month).astype("float32")
    X["ref_age_months"] = (sales["month"] - s["mm_sector_type_mean"].where(X["ref_level"] == 0, s["mm_district_type_mean"])).astype("float32")
    for lvl, short in (("sector_type", "sector"), ("district_type", "district"), ("region_type", "region")):
        X[f"momentum_{short}"] = (s[f"r3_{lvl}_mean"] - s["ref"] - X[f"{lvl}_mean"]).astype("float32")   # 3m - 12m
    X["momentum_ref"] = (s["r3_region_type_mean"].where(X["ref_level"] == 2, s["r3_district_type_mean"].where(
        X["ref_level"] == 1, s["r3_sector_type_mean"])) - s["ref"]).astype("float32")
    X["r3_sector_type_n"] = np.log1p(s["r3_sector_type_n"].fillna(0)).astype("float32")
    groups["time_seasonal"] = ["month_of_year"]
    groups["time_trend"] = ["time_index", "ref_age_months"]
    groups["time_momentum"] = ["momentum_ref", "momentum_sector", "momentum_district", "momentum_region", "r3_sector_type_n"]

    # split
    test0 = last - run.cfg["split"]["test_months"] + 1
    valid0 = test0 - run.cfg["split"]["valid_months"]
    split = np.where(sales["month"] >= test0, "test", np.where(sales["month"] >= valid0, "valid", "train"))
    meta = pd.DataFrame({"tid": sales["tid"], "month": sales["month"].astype("int32"), "split": split,
                         "region": sales["region"], "property_type": sales["property_type"],
                         "district": sales["district"], "sector": sales["sector"], "postcode_ns": sales["postcode_ns"],
                         "log_price": sales["log_price"], "ref": sales["ref"],
                         "gap": sales["log_price"] - sales["ref"]})
    allg = [c for v in groups.values() for c in v]
    missing = [c for c in X.columns if c not in allg]
    if missing:
        log.info("columns not in any group (dropped): %s", missing)
        X = X.drop(columns=missing)
    dupes = [c for c in set(allg) if allg.count(c) > 1]
    assert not dupes, dupes
    X = X[[c for g in groups.values() for c in g]].reset_index(drop=True)
    meta.to_parquet(run.cache / "sales.parquet", index=False)
    X.to_parquet(run.cache / "X.parquet", index=False)
    (run.cache / "feature_groups.json").write_text(pd.Series(groups).to_json(indent=1))

    # leakage spot checks on a sample: recompute the prior-only features from the raw sales directly
    checks = leakage_checks(full, sales, X, meta, k)
    pd.DataFrame(checks).to_csv(run.cache / "leakage_checks.csv", index=False)
    log.info("dataset: %s sales x %s features; splits %s", f"{len(X):,}", X.shape[1],
             meta["split"].value_counts().to_dict())


def leakage_checks(full, sales, X, meta, k, n=300, seed=1) -> list[dict]:
    """For a sample of sales, recompute the time-safe features from scratch using only earlier months."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(sales), n, replace=False)
    f = full[full["ref"].notna()]
    by_d = {d: g for d, g in f[f["district"].isin(sales["district"].iloc[idx])].groupby("district")}
    errs_te, errs_prev = [], []
    for i in idx:
        r = sales.iloc[i]
        g = by_d.get(r["district"])
        w = g[(g["month"] >= r["month"] - 12) & (g["month"] < r["month"])] if g is not None else g
        gap = (w["log_price"] - w["ref"]) if w is not None else pd.Series([], dtype=float)
        te = gap.sum() / (len(gap) + k) if len(gap) else 0.0
        errs_te.append(abs(te - X["te_district_gap"].iloc[i]))
        if not np.isnan(X["months_since_prev"].iloc[i]):
            errs_prev.append(X["months_since_prev"].iloc[i] >= 1)
    return [
        {"check": "te_district_gap recomputed from sales in the 12 months before", "sample": n,
         "max_abs_diff": float(np.max(errs_te)), "passed": bool(np.max(errs_te) < 1e-3)},
        {"check": "previous sale of the same address is in an earlier month", "sample": len(errs_prev),
         "max_abs_diff": None, "passed": bool(all(errs_prev))},
        {"check": "no hp_*, property_sales_*, sales_per_100_* or lr_* columns", "sample": X.shape[1],
         "max_abs_diff": None, "passed": not any(c.startswith(LEAKY) for c in X.columns)},
    ]
