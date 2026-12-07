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
from geodata.step5_models import features as fe
from geodata.step5_models import house_prices as hp

from .common import Run

log = logging.getLogger("model_lab")
LEAKY = fe.LEAKY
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
    # the lab builds every candidate itself: drop the live model's feature-set settings
    for key in ("model_features", "census_shares", "extra_features", "extra_lookup", "map_drop"):
        cfg.pop(key, None)
    census = fe.census_columns(run.cfg.get("census_shares"))
    cfg["features"] = list(cfg["features"]) + list(run.cfg.get("extra_features") or [])
    cfg["lookup_features"] = list(cfg["lookup_features"]) + list(run.cfg.get("extra_lookup") or []) + census
    fe.check_not_leaky(cfg["features"] + cfg["lookup_features"])
    return cfg


share_name, join_prior = fe.share_name, fe.join_prior


def repeat_sales(settings, full: pd.DataFrame) -> pd.DataFrame:
    return fe.repeat_sales(settings.raw_dir, full)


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

    eng = set(fe.GROUP_COLUMNS) - {"time_seasonal"}
    stats = fe.PriorStats(raw_full, full, last, int(sales["month"].min()), eng, cfg.get("window_months", 12))
    del raw_full

    X = data.X(sales)
    groups = {"champion": [c for c in X.columns if c in hp.CATEGORICAL or c in ("ref",) or c.endswith(("_mean", "_n"))
                           or c in run.base["features"] or c in run.base["lookup_features"]]}
    groups["champion"] = [c for c in groups["champion"] if c != "month_of_year"]
    shares = fe.add_census_shares(X, run.cfg.get("census_shares"))
    extra = [c for c in (run.cfg.get("extra_features") or []) + (run.cfg.get("extra_lookup") or []) if c in X.columns]
    groups["extra_columns"] = extra + shares
    rs = repeat_sales(settings, full)
    X = fe.add_engineered(sales, X, stats, eng, dict(cfg, census_shares=run.cfg.get("census_shares"),
                                                      target_encoding_smoothing=k), repeat=rs)
    for g in ("reference_variants", "target_encoding", "repeat_sales", "space_interactions",
              "time_seasonal", "time_trend", "time_momentum"):
        groups[g] = list(fe.GROUP_COLUMNS[g])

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
