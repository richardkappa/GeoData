#!/usr/bin/env python
"""Section 5 - house price model from Land Registry Price Paid and the postcode features.

    python 05_house_prices.py --train     # compare models on the latest months, save the best (fitted on everything)
    python 05_house_prices.py --score     # score saved models on newly published sales; promote a better challenger
    python 05_house_prices.py --predict   # typical price per postcode and property type, from the champion
    python 05_house_prices.py --monthly   # score, then train a new challenger, then predict (after a data update)
    python 05_house_prices.py --promote ID  # one-off: make a saved model the champion (the old one stays on disk)

Needs steps 1-3. Outputs in <data_dir>/5_models/: models/, comparison.csv, score_history.csv,
registry.json and postcode_predictions.parquet.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geodata.config import REPO_ROOT, load_settings
from geodata.step5_models import house_prices as hp

log = logging.getLogger("house_prices")
PP_COLS = ["transaction_id", "price", "date_of_transfer", "postcode_ns", "property_type", "old_new",
           "duration", "ppd_category_type"]


class Store:
    """Saved models, the IDs of sales each has seen or been scored on, the registry and the score history."""

    def __init__(self, root: Path, keep: int):
        self.root, self.keep = root, keep
        (root / "models").mkdir(parents=True, exist_ok=True)
        self.reg_path = root / "registry.json"
        self.reg = json.loads(self.reg_path.read_text()) if self.reg_path.exists() else \
            {"champion": None, "challenger": None, "models": {}}

    def save_model(self, m: hp.PriceModel, seen: np.ndarray, comparison_best: str | None = None) -> str:
        d = self.root / "models"
        with open(d / f"{m.id}.pkl", "wb") as f:
            pickle.dump(m, f)
        np.save(d / f"{m.id}_seen.npy", np.unique(seen))
        self.reg["models"][m.id] = {"family": m.family, "cutoff": hp.month_label(m.cutoff), "created": m.created}
        if self.reg["champion"] is None:
            self.reg["champion"] = m.id
        else:
            self.retire(self.reg.get("challenger"))
            self.reg["challenger"] = m.id
        self.write()
        return m.id

    def load(self, mid: str) -> hp.PriceModel:
        with open(self.root / "models" / f"{mid}.pkl", "rb") as f:
            return pickle.load(f)

    def done_tids(self, mid: str) -> np.ndarray:
        """Sales a model saw in training or has already been scored on."""
        d = self.root / "models"
        parts = [np.load(p) for p in (d / f"{mid}_seen.npy", d / f"{mid}_scored.npy") if p.exists()]
        return np.concatenate(parts) if parts else np.array([], dtype=np.int64)

    def add_scored(self, mid: str, tids: np.ndarray):
        p = self.root / "models" / f"{mid}_scored.npy"
        old = np.load(p) if p.exists() else np.array([], dtype=np.int64)
        np.save(p, np.unique(np.concatenate([old, tids])))

    def retire(self, mid: str | None):
        """Mark a model retired and delete the oldest retired ones beyond ``keep``."""
        if not mid or mid == self.reg["champion"]:
            return
        self.reg["models"][mid]["retired"] = datetime.now().isoformat(timespec="seconds")
        retired = sorted((v["retired"], k) for k, v in self.reg["models"].items() if v.get("retired"))
        for _, k in retired[:-self.keep] if len(retired) > self.keep else []:
            for p in (self.root / "models").glob(f"{k}*"):
                p.unlink()
            del self.reg["models"][k]

    def write(self):
        self.reg_path.write_text(json.dumps(self.reg, indent=2))

    def history(self, rows: list[dict]):
        append_csv(self.root / "score_history.csv", pd.DataFrame(rows))


def append_csv(p: Path, df: pd.DataFrame):
    """Append rows; if the columns changed (e.g. the new ``variant`` column), rewrite with the union."""
    if p.exists():
        old_cols = list(pd.read_csv(p, nrows=0).columns)
        if old_cols != list(df.columns):
            df = pd.concat([pd.read_csv(p), df], ignore_index=True)
            df.to_csv(p, index=False)
            return
    df.to_csv(p, mode="a", header=not p.exists(), index=False)


def model_config(cfg: dict) -> dict:
    """Merge the optional feature-set settings into the plain feature lists and check for leaky columns."""
    from geodata.step5_models import features as fe
    cfg = dict(cfg)
    cfg["features"] = list(cfg.get("features") or []) + list(cfg.get("extra_features") or [])
    cfg["lookup_features"] = (list(cfg.get("lookup_features") or []) + list(cfg.get("extra_lookup") or [])
                              + fe.census_columns(cfg.get("census_shares")))
    fe.check_not_leaky(cfg["features"] + cfg["lookup_features"] + list(cfg.get("model_features") or []))
    return cfg


def load_data(settings, cfg) -> hp.Data:
    cfg = model_config(cfg)
    cfg["_raw_dir"] = settings.raw_dir
    cfg["_data_dir"] = settings.data_dir
    d = settings.data_dir
    pp = pd.read_parquet(d / "1_extract" / "land_registry" / "price_paid.parquet", columns=PP_COLS)
    lk_cols = ["postcode_ns", "rgn26cd", "ctry26cd", "live"] + list(cfg.get("lookup_features") or [])
    lookup = pd.read_parquet(d / "2_collate" / "postcode_lookup.parquet", columns=lk_cols)
    feats = list(cfg.get("features") or [])
    import pyarrow.parquet as pq
    have = set(pq.read_schema(d / "3_features" / "postcode_features.parquet").names)
    missing = [c for c in feats if c not in have]
    if missing:
        log.warning("features not found, skipped: %s", ", ".join(missing))
    feats = [c for c in feats if c in have]
    pcf = pd.read_parquet(d / "3_features" / "postcode_features.parquet", columns=["postcode_ns", *feats])
    pcf = pcf.merge(lookup[["postcode_ns", *(cfg.get("lookup_features") or [])]], on="postcode_ns", how="outer")
    pcf = pcf.drop_duplicates("postcode_ns").set_index("postcode_ns")
    pcf = pcf.apply(pd.to_numeric, errors="coerce").astype("float32")
    return hp.Data(pp, lookup, pcf, cfg)


def do_train(data, store, out):
    families = list((data.cfg.get("models") or {}).keys())
    families = ["baseline", *[f for f in families if f != "baseline"]]
    keep = data.cfg.get("train_families") or families
    families = [f for f in families if f == "baseline" or f in keep]
    rows, best = hp.compare(data, families)
    run = datetime.now().isoformat(timespec="seconds")
    append_csv(out / "comparison.csv", pd.DataFrame([{"run": run, **r} for r in rows]))
    m = hp.fit_all(data, best)
    mid = store.save_model(m, data.sales["tid"].to_numpy())
    role = "champion" if store.reg["champion"] == mid else "challenger"
    log.info("best on the holdout: %s. Saved %s as the %s", best, mid, role)


def do_score(data, store, min_compare: int):
    today = datetime.now().date().isoformat()
    roles = {store.reg.get("champion"): "champion", store.reg.get("challenger"): "challenger"}
    roles.pop(None, None)
    promote_on = data.cfg.get("promote_on", "map")
    rows, preds = [], {}
    for mid, role in roles.items():
        m = store.load(mid)
        variants = m.variants if hasattr(m, "map_drop") else ["sale"]
        for v in variants:
            new, pred = hp.score(data, m, store.done_tids(mid), v)
            # head to head uses promote_on; a model without a map variant (older champions) uses its only one
            if v == promote_on or len(variants) == 1:
                preds[mid] = (new, pred)
            if not len(new):
                log.info("%s (%s): no new sales to score", mid, role)
                break
            r = hp.metrics(new["log_price"].to_numpy(), pred)
            rows.append({"date": today, "model": mid, "role": role, "variant": v, "batch": "new sales", **r})
            log.info("%s (%s, %s): %s new sales, median abs error %s%%", mid, role, v, r["n"],
                     r["median_abs_pct_error"])
    champ, chall = store.reg.get("champion"), store.reg.get("challenger")
    if champ in preds and chall in preds:
        # head to head on sales neither has seen or been scored on: the challenger's new sales
        new_c, pred_c = preds[chall]
        new_h, pred_h = preds[champ]
        common = np.intersect1d(new_c["tid"].to_numpy(), new_h["tid"].to_numpy())
        if len(common) >= min_compare:
            ic, ih = np.isin(new_c["tid"].to_numpy(), common), np.isin(new_h["tid"].to_numpy(), common)
            rc = hp.metrics(new_c["log_price"].to_numpy()[ic], pred_c[ic])
            rh = hp.metrics(new_h["log_price"].to_numpy()[ih], pred_h[ih])
            won = rc["median_abs_pct_error"] < rh["median_abs_pct_error"]
            rows += [{"date": today, "model": chall, "role": "challenger", "variant": promote_on,
                      "batch": "head to head", **rc},
                     {"date": today, "model": champ, "role": "champion", "variant": promote_on,
                      "batch": "head to head", **rh}]
            log.info("head to head on %s sales: challenger %s%% vs champion %s%%%s", len(common),
                     rc["median_abs_pct_error"], rh["median_abs_pct_error"], " -> challenger promoted" if won else "")
            if won:
                store.reg["champion"], store.reg["challenger"] = chall, None
                store.retire(champ)
        else:
            log.info("head to head skipped: only %s new sales in common (need %s)", len(common), min_compare)
    for mid, (new, _) in preds.items():
        store.add_scored(mid, new["tid"].to_numpy())
    store.write()
    if rows:
        store.history(rows)


def do_predict(data, store, out):
    mid = store.reg.get("champion")
    if not mid:
        log.error("no champion model yet: run --train first")
        return 1
    res = hp.predict_postcodes(data, store.load(mid))
    res["model"] = mid
    res["for_month"] = res.attrs["month"]
    res.to_parquet(out / "postcode_predictions.parquet", index=False)
    log.info("predicted %s postcode/type prices for %s with %s", f"{res['predicted_price'].notna().sum():,}",
             res.attrs["month"], mid)
    return 0


def do_promote(store, mid: str) -> int:
    """One-off promotion of a saved model (e.g. on the model lab's test). The old champion is retired, not deleted
    straight away (keep_models applies), so it can be promoted back."""
    if mid not in store.reg["models"]:
        log.error("no saved model %s", mid)
        return 1
    old = store.reg.get("champion")
    store.reg["champion"] = mid
    if store.reg.get("challenger") == mid:
        store.reg["challenger"] = None
    store.reg["models"][mid].pop("retired", None)
    store.reg["models"][mid]["promoted"] = datetime.now().isoformat(timespec="seconds") + " (manual)"
    store.retire(old)
    store.write()
    log.info("promoted %s to champion (was %s)", mid, old)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "config" / "5_house_prices.yaml"))
    ap.add_argument("--data-dir")
    g = ap.add_mutually_exclusive_group(required=True)
    for a in ("train", "score", "predict", "monthly"):
        g.add_argument(f"--{a}", action="store_true")
    g.add_argument("--promote", metavar="MODEL_ID")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config, encoding="utf-8")) or {}
    settings = load_settings(data_dir=Path(a.data_dir) if a.data_dir else None)
    out = settings.data_dir / cfg.get("output", "5_models")
    out.mkdir(parents=True, exist_ok=True)
    # the usual log, unless the outputs go somewhere else (e.g. a smoke run)
    log_file = settings.data_dir / "house_prices.log" if out.parent == settings.data_dir else out / "house_prices.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S", handlers=[logging.StreamHandler(sys.stdout),
                                                      logging.FileHandler(log_file)])
    store = Store(out, cfg.get("keep_models", 6))
    if a.promote:
        return do_promote(store, a.promote)
    data = load_data(settings, cfg)
    if a.train:
        do_train(data, store, out)
    if a.score:
        do_score(data, store, cfg.get("min_compare", 1000))
    if a.monthly:
        do_score(data, store, cfg.get("min_compare", 1000))
        do_train(data, store, out)
    if a.predict or a.monthly:
        return do_predict(data, store, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
