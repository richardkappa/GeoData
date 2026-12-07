"""Lab stages. Each reads the cached dataset, writes results/<stage>.json and is skipped once finished.

Target everywhere: the gap = log price - local reference (as in the champion). Errors are median absolute %
errors on the price. Validation months choose features and settings; test months are used only from ``test`` on.
"""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from .common import (CATEGORICAL, HGB_DEFAULT, Run, Timer, clean, hgb, mdape, metric_row, ridge, sample_idx,
                     skewed_columns)
from .data import TIME_SETTINGS

log = logging.getLogger("model_lab")


# ============================================================================ helpers
class Frame:
    """The cached dataset with split indices."""

    def __init__(self, run: Run, columns=None):
        self.meta = run.meta()
        self.X = run.X(columns)
        self.groups = run.groups()
        sp = self.meta["split"].to_numpy()
        self.tr, self.va, self.te = (np.flatnonzero(sp == s) for s in ("train", "valid", "test"))
        self.y = self.meta["gap"].to_numpy()

    def time_cols(self, setting: str) -> list[str]:
        return [c for g in TIME_SETTINGS[setting] for c in self.groups[f"time_{g}"]]

    def champion_cols(self) -> list[str]:
        return self.groups["champion"] + ["month_of_year"]

    def candidates(self, setting: str) -> list[str]:
        non_time = [c for g, cols in self.groups.items() if not g.startswith("time_") for c in cols]
        return non_time + self.time_cols(setting)


def fit_predict(F: Frame, cols, train_idx, eval_idx, family="hgb", **params):
    with Timer() as t:
        est = hgb(cols, **params) if family == "hgb" else ridge(cols, **params)
        est.fit(F.X.iloc[train_idx][cols], F.y[train_idx])
    with Timer() as tp:
        pred = est.predict(F.X.iloc[eval_idx][cols])
    return est, pred, t.s, tp.s


def score(F: Frame, idx, pred_gap) -> dict:
    return metric_row(F.meta["log_price"].to_numpy()[idx], F.meta["ref"].to_numpy()[idx] + pred_gap)


def breakdown(F: Frame, idx, pred_gap, label) -> list[dict]:
    m = F.meta.iloc[idx]
    lp, ref = m["log_price"].to_numpy(), m["ref"].to_numpy()
    rows = [{"model": label, "by": "all", "group": "all", **metric_row(lp, ref + pred_gap)}]
    for col in ("region", "property_type", "month"):
        for k, ii in m.groupby(col).indices.items():
            r = metric_row(lp[ii], ref[ii] + pred_gap[ii])
            r["bias_pct"] = float((np.exp(np.mean(ref[ii] + pred_gap[ii] - lp[ii])) - 1) * 100)
            rows.append({"model": label, "by": col, "group": str(k), **r})
    return rows


def month_label(m: int) -> str:
    return f"{m // 12:04d}-{m % 12 + 1:02d}"


def study_train(F: Frame, run: Run, seed=0) -> np.ndarray:
    return F.tr[sample_idx(len(F.tr), run.cfg.get("study_rows"), seed)]


# ============================================================================ 1. splits
def stage_splits(run: Run):
    from sklearn.model_selection import GroupShuffleSplit
    F = Frame(run)
    cols, n = F.champion_cols(), run.cfg.get("study_rows")
    hold = run.cfg["split"]["other_holdout"]
    pool = np.concatenate([F.tr, F.va])
    rows = []
    # time: train months -> validation months
    _, p, ft, _ = fit_predict(F, cols, study_train(F, run), F.va)
    rows.append({"split": "time (train months -> validation months)", **score(F, F.va, p), "fit_s": ft})
    # random
    rng = np.random.default_rng(0)
    perm = rng.permutation(pool)
    k = int(len(pool) * hold)
    te_r, tr_r = perm[:k], perm[k:]
    _, p, ft, _ = fit_predict(F, cols, tr_r[:n], te_r)
    rows.append({"split": "random 80/20 of the same months", **score(F, te_r, p), "fit_s": ft})
    # spatial: hold out whole postcode districts
    g = F.meta["district"].to_numpy()[pool]
    tr_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=hold, random_state=0).split(pool, groups=g))
    tr_s, te_s = rng.permutation(pool[tr_i]), pool[te_i]
    _, p, ft, _ = fit_predict(F, cols, tr_s[:n], te_s)
    rows.append({"split": "spatial: 20% of postcode districts held out", **score(F, te_s, p), "fit_s": ft})
    for r in rows:
        log.info("split %-45s median abs error %.2f%% (n=%s)", r["split"], r["median_abs_pct_error"], r["n"])
    by_month = F.meta.groupby(["month", "split"]).size().unstack(fill_value=0)
    run.save("splits", {
        "rows": rows,
        "months": {s: [month_label(F.meta["month"].iloc[idx].min()), month_label(F.meta["month"].iloc[idx].max()), len(idx)]
                   for s, idx in (("train", F.tr), ("valid", F.va), ("test", F.te))},
        "by_month": {"month": [month_label(m) for m in by_month.index],
                     **{c: by_month[c].tolist() for c in by_month.columns}},
        "train_rows": n, "features": len(cols)})


# ============================================================================ 2. capacity
def _capacity_cell(cache: str, rows: int, leaves: int, cfg: dict, out: str):
    """Runs in a child process so the parent can watch (and stop) its memory use."""
    Xtr = np.load(Path(cache) / "cap_Xtr.npy", mmap_mode="r")
    ytr = np.load(Path(cache) / "cap_ytr.npy", mmap_mode="r")
    Xva, yva = np.load(Path(cache) / "cap_Xva.npy"), np.load(Path(cache) / "cap_yva.npy")
    lp, ref = np.load(Path(cache) / "cap_lpva.npy"), np.load(Path(cache) / "cap_refva.npy")
    cat = np.load(Path(cache) / "cap_cat.npy")
    idx = sample_idx(len(Xtr), rows, 0)
    X, y = np.ascontiguousarray(Xtr[idx]), np.asarray(ytr[idx])
    from sklearn.ensemble import HistGradientBoostingRegressor
    est = HistGradientBoostingRegressor(max_iter=cfg["max_iter"], learning_rate=cfg["learning_rate"],
                                        max_leaf_nodes=leaves, min_samples_leaf=100, early_stopping=False,
                                        categorical_features=cat, random_state=0)
    t0 = time.perf_counter()
    est.fit(X, y)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    est.predict(Xva)
    pred_s = time.perf_counter() - t0
    curve, want = {}, set(cfg["eval_iters"])
    for i, p in enumerate(est.staged_predict(Xva), start=1):
        if i in want:
            curve[i] = mdape(lp, ref + p)
    j = idx[:200000] if len(idx) > 200000 else idx
    ptr = est.predict(np.ascontiguousarray(Xtr[np.sort(j)]))
    tr_err = float(np.median(np.abs(np.exp(ptr - np.asarray(ytr[np.sort(j)])) - 1)) * 100)
    Path(out).write_text(json.dumps({"rows": int(len(idx)), "leaves": leaves, "fit_s": fit_s,
                                     "predict_s_per_100k": pred_s / len(Xva) * 1e5, "curve": curve,
                                     "train_err": tr_err, "valid_err": curve[max(curve)]}))


def stage_capacity(run: Run):
    cfg = run.cfg["capacity"]
    vm = psutil.virtual_memory()
    du = psutil.disk_usage(str(run.root))
    machine = {"ram_gb": vm.total / 2**30, "ram_available_gb_at_start": vm.available / 2**30,
               "cpu_cores": psutil.cpu_count(logical=False), "cpu_threads": psutil.cpu_count(),
               "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""), "disk_free_gb": du.free / 2**30,
               "disk_total_gb": du.total / 2**30}
    c = run.cache
    if not (c / "cap_cat.npy").exists():
        F = Frame(run)
        cols = F.champion_cols()
        np.save(c / "cap_Xtr.npy", F.X.iloc[F.tr][cols].to_numpy(np.float32))
        np.save(c / "cap_ytr.npy", F.y[F.tr])
        np.save(c / "cap_Xva.npy", F.X.iloc[F.va][cols].to_numpy(np.float32))
        np.save(c / "cap_yva.npy", F.y[F.va])
        np.save(c / "cap_lpva.npy", F.meta["log_price"].to_numpy()[F.va])
        np.save(c / "cap_refva.npy", F.meta["ref"].to_numpy()[F.va])
        np.save(c / "cap_cat.npy", np.array([x in CATEGORICAL for x in cols]))
        del F
    n_train = len(np.load(c / "cap_ytr.npy", mmap_mode="r"))
    cells_dir = run.results / "capacity_cells"
    cells_dir.mkdir(exist_ok=True)
    limit = cfg.get("max_memory_pct", 80)
    rows_list = sorted({n_train if r == "all" else min(int(r), n_train) for r in cfg["rows"]})
    ctx = mp.get_context("spawn")
    cells = []
    for leaves in cfg["max_leaf_nodes"]:
        done_here = []
        for rows in rows_list:
            out = cells_dir / f"r{rows}_l{leaves}.json"
            if out.exists():
                r = json.loads(out.read_text())
                cells.append(r)
                done_here.append(r)
                continue
            # predicted peak from the previous sizes at this complexity (linear in rows)
            ok = [d for d in done_here if d.get("status") == "ok"]
            if len(ok) >= 2:
                a = np.polyfit([d["rows"] for d in ok], [d["peak_gb"] for d in ok], 1)
                est_gb = float(np.polyval(a, rows))
                used = psutil.virtual_memory().used / 2**30
                if used + est_gb > machine["ram_gb"] * limit / 100:
                    r = {"rows": rows, "leaves": leaves, "status": "skipped", "est_peak_gb": est_gb,
                         "note": f"predicted to pass {limit}% of RAM"}
                    out.write_text(json.dumps(r)); cells.append(r); done_here.append(r)
                    continue
            tmp = cells_dir / f"r{rows}_l{leaves}.part"
            p = ctx.Process(target=_capacity_cell, args=(str(c), rows, leaves, cfg, str(tmp)))
            t0 = time.perf_counter()
            p.start()
            proc, peak, killed = psutil.Process(p.pid), 0, False
            while p.is_alive():
                try:
                    peak = max(peak, proc.memory_info().rss)
                except psutil.Error:
                    pass
                if psutil.virtual_memory().percent > limit:
                    p.kill(); killed = True
                    break
                time.sleep(0.25)
            p.join()
            wall = time.perf_counter() - t0
            if killed or not tmp.exists():
                r = {"rows": rows, "leaves": leaves, "status": "stopped" if killed else "failed",
                     "peak_gb": peak / 2**30, "wall_s": wall,
                     "note": f"memory passed {limit}%" if killed else f"exit code {p.exitcode}"}
            else:
                r = json.loads(tmp.read_text()) | {"status": "ok", "peak_gb": peak / 2**30, "wall_s": wall}
                tmp.unlink()
            out.write_text(json.dumps(r))
            cells.append(r); done_here.append(r)
            log.info("capacity rows=%s leaves=%s: %s, fit %.0fs, peak %.1f GB, valid %.2f%%", rows, leaves, r["status"],
                     r.get("fit_s", 0), r.get("peak_gb", 0), r.get("valid_err") or float("nan"))
    ok = [r for r in cells if r["status"] == "ok"]
    best = min(ok, key=lambda r: r["valid_err"])
    # where more rows stop helping: smallest size within 0.1 points of the best at the best complexity
    same = sorted([r for r in ok if r["leaves"] == best["leaves"]], key=lambda r: r["rows"])
    enough = next(r for r in same if r["valid_err"] <= best["valid_err"] + 0.1)
    run.save("capacity", {"machine": machine, "cells": cells, "n_train": n_train, "best": best, "enough": enough,
                          "memory_limit_pct": limit})


# ============================================================================ 3. features
FEATURE_NOTES = {
    "ref_level": "Which level gave the local reference: 0 sector, 1 district, 2 region (same type).",
    "type_premium_sector": "Sector mean of this type minus the sector mean of all types (earlier sales).",
    "type_premium_district": "As above, for the postcode district.",
    "te_sector_gap": "Mean gap (price v reference) of the sector's sales in the 12 months before, shrunk towards 0.",
    "te_district_gap": "Same for the district: a time-safe target encoding.",
    "te_sector_type_gap": "Same for the sector and property type.",
    "prev_gap": "Previous sale of the same address: how far above its own local reference it sold.",
    "months_since_prev": "Months since that previous sale.",
    "share_same_type": "Census 2021 share of local households living in the sale's property type.",
    "rot15_x": "Easting/northing rotated by 15, 30, 45 or 60 degrees (rot*_x, rot*_y): lets trees cut diagonally.",
    "month_of_year": "Calendar month of the sale (0 = January).",
    "time_index": "Months since the first modelled month (2021-01).",
    "ref_age_months": "Months between the sale and the average month of the sales behind its local reference.",
    "momentum_ref": "3 month reference minus 12 month reference, at the level the reference used.",
    "momentum_sector": "3 month minus 12 month mean log price, same type in the sector.",
    "momentum_district": "Same for the district.",
    "momentum_region": "Same for the region.",
    "r3_sector_type_n": "Number of same-type sector sales in the last 3 months (log).",
}


def stage_features(run: Run):
    F = Frame(run)
    setting = run.cfg.get("time_features", "seasonal")
    base = F.groups["champion"] + F.time_cols(setting)
    tr = study_train(F, run)
    order = ["extra_columns", "reference_variants", "target_encoding", "repeat_sales", "space_interactions"]
    rows, cols = [], list(base)
    _, p, ft, _ = fit_predict(F, cols, tr, F.va)
    rows.append({"step": "champion features", "kind": "cumulative", "n_features": len(cols), **score(F, F.va, p), "fit_s": ft})
    for g in order:
        cols = cols + F.groups[g]
        _, p, ft, _ = fit_predict(F, cols, tr, F.va)
        rows.append({"step": f"+ {g}", "kind": "cumulative", "n_features": len(cols), **score(F, F.va, p), "fit_s": ft})
        log.info("features cumulative %-22s %.2f%%", g, rows[-1]["median_abs_pct_error"])
    for g in order:
        c2 = base + F.groups[g]
        _, p, ft, _ = fit_predict(F, c2, tr, F.va)
        rows.append({"step": f"champion + {g} only", "kind": "single", "n_features": len(c2), **score(F, F.va, p), "fit_s": ft})
    # ridge: raw v log1p distances and counts
    for name, logc in (("ridge, raw columns", ()), ("ridge, log1p of distances and counts", skewed_columns(base))):
        _, p, ft, _ = fit_predict(F, F.champion_cols(), tr, F.va, family="ridge", alpha=1.0, log_cols=logc)
        rows.append({"step": name, "kind": "ridge", "n_features": len(F.champion_cols()), **score(F, F.va, p), "fit_s": ft})
    # leakage: checks on the build plus each feature's rank correlation with the gap, train v validation months
    s_tr = sample_idx(len(F.tr), 200000, 1)
    s_va = sample_idx(len(F.va), 100000, 1)
    corr = []
    for c in F.candidates("all"):
        if c in CATEGORICAL:
            continue
        a = pd.Series(F.X[c].to_numpy()[F.tr[s_tr]]).corr(pd.Series(F.y[F.tr[s_tr]]), method="spearman")
        b = pd.Series(F.X[c].to_numpy()[F.va[s_va]]).corr(pd.Series(F.y[F.va[s_va]]), method="spearman")
        grp = next(g for g, v in F.groups.items() if c in v)
        corr.append({"feature": c, "group": grp, "rho_train": a, "rho_valid": b,
                     "missing_pct": float(F.X[c].isna().mean() * 100),
                     "flag": bool(abs(a or 0) > 0.5 or abs((a or 0) - (b or 0)) > 0.15)})
    checks = pd.read_csv(run.cache / "leakage_checks.csv").to_dict("records")
    run.save("features", {"rows": rows, "groups": F.groups, "notes": FEATURE_NOTES, "leak_corr": corr,
                          "checks": checks, "time_setting": setting})


# ============================================================================ 4. correlation
def stage_correlation(run: Run):
    from scipy.cluster import hierarchy
    from scipy.spatial.distance import squareform
    F = Frame(run)
    setting = run.cfg.get("time_features", "seasonal")
    cols = [c for c in F.candidates(setting) if c not in CATEGORICAL]
    idx = F.tr[sample_idx(len(F.tr), 200000, 2)]
    X = F.X.iloc[idx][cols]
    keep = [c for c in cols if X[c].notna().mean() > 0.05 and X[c].nunique() > 1]
    X = X[keep].fillna(X[keep].median())
    pear = np.corrcoef(X.to_numpy(np.float64), rowvar=False)
    spear = np.corrcoef(X.rank().to_numpy(np.float64), rowvar=False)
    dist = 1 - np.abs(spear)
    np.fill_diagonal(dist, 0)
    Z = hierarchy.linkage(squareform(np.clip(dist, 0, None), checks=False), "average")
    order = hierarchy.leaves_list(Z)
    lab = hierarchy.fcluster(Z, t=0.1, criterion="distance")
    clusters = [[keep[i] for i in np.flatnonzero(lab == k)] for k in np.unique(lab)]
    clusters = sorted([c for c in clusters if len(c) > 1], key=len, reverse=True)
    # VIF for ridge: same transforms as the ridge model (log1p of skewed columns), from the inverse correlation matrix
    Xr = X.copy()
    for c in skewed_columns(keep):
        Xr[c] = np.log1p(Xr[c].clip(lower=0))
    R = np.corrcoef(Xr.to_numpy(np.float64), rowvar=False)
    vif = np.diag(np.linalg.pinv(R))
    y = F.y[idx]
    target = [{"feature": c, "pearson": float(np.corrcoef(X[c], y)[0, 1]),
               "spearman": float(pd.Series(X[c].to_numpy()).corr(pd.Series(y), method="spearman")),
               "vif": float(vif[i])} for i, c in enumerate(keep)]
    pairs = [{"a": keep[i], "b": keep[j], "spearman": float(spear[i, j]), "pearson": float(pear[i, j])}
             for i in range(len(keep)) for j in range(i + 1, len(keep)) if abs(spear[i, j]) > 0.8]
    o = [keep[i] for i in order]
    run.save("correlation", {"order": o, "pearson": np.round(pear[np.ix_(order, order)], 3),
                             "spearman": np.round(spear[np.ix_(order, order)], 3), "clusters": clusters,
                             "target": target, "pairs": sorted(pairs, key=lambda p: -abs(p["spearman"])),
                             "dropped_sparse": [c for c in cols if c not in keep], "rows": len(idx)})


# ============================================================================ 5. selection
def stage_selection(run: Run):
    from sklearn.inspection import permutation_importance
    F = Frame(run)
    setting = run.cfg.get("time_features", "seasonal")
    corr = run.load("correlation")
    cand = [c for c in F.candidates(setting) if c in CATEGORICAL or c in set(corr["order"])]
    tr = study_train(F, run)
    est, p, ft, _ = fit_predict(F, cand, tr, F.va)
    full_err = score(F, F.va, p)["median_abs_pct_error"]
    vs = F.va[sample_idx(len(F.va), 40000, 3)]
    pi = permutation_importance(est, F.X.iloc[vs][cand], F.y[vs], scoring="neg_mean_absolute_error",
                                n_repeats=3, random_state=0)
    imp = pd.DataFrame({"feature": cand, "importance": pi.importances_mean, "std": pi.importances_std})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    rank = {f: i for i, f in enumerate(imp["feature"])}
    # near duplicates: of each pair above the threshold keep the more important one
    thr = run.cfg.get("near_duplicate_rho", 0.95)
    dropped = {}
    for pr in corr["pairs"]:
        if abs(pr["spearman"]) < thr:
            continue
        a, b = sorted((pr["a"], pr["b"]), key=lambda f: rank.get(f, 1e9))
        if a not in dropped and b not in dropped:
            dropped[b] = f"near duplicate of {a} (rho {pr['spearman']:.3f})"
    ranked = [f for f in imp["feature"] if f not in dropped]
    ks = sorted({k for k in (5, 10, 15, 20, 25, 30, 40, 50, 60, 80) if k < len(ranked)} | {len(ranked)})
    sweep = []
    for k in ks:
        cols = ranked[:k]
        _, p, ft, _ = fit_predict(F, cols, tr, F.va)
        sweep.append({"k": k, **score(F, F.va, p), "fit_s": ft})
        log.info("selection top %3d features: %.2f%%", k, sweep[-1]["median_abs_pct_error"])
    best = min(s["median_abs_pct_error"] for s in sweep)
    chosen_k = next(s["k"] for s in sweep if s["median_abs_pct_error"] <= best + 0.05)
    chosen = ranked[:chosen_k]
    run.save("selection", {"importance": imp.to_dict("records"), "dropped": dropped, "sweep": sweep,
                           "chosen_k": chosen_k, "chosen": chosen, "all_features_err": full_err,
                           "n_candidates": len(cand), "time_setting": setting})


# ============================================================================ 6. tuning
def _sample_params(rng) -> dict:
    return {"learning_rate": float(np.exp(rng.uniform(np.log(0.03), np.log(0.2)))),
            "max_leaf_nodes": int(rng.choice([31, 63, 127, 255, 511])),
            "min_samples_leaf": int(rng.choice([20, 50, 100, 200, 500, 1000])),
            "l2_regularization": float(np.exp(rng.uniform(np.log(1e-3), np.log(10)))),
            "max_features": float(rng.uniform(0.4, 1.0)),
            "loss": str(rng.choice(["squared_error", "absolute_error"]))}


def stage_tuning(run: Run):
    F = Frame(run)
    cfg = run.cfg["tuning"]
    cols = run.load("selection")["chosen"]
    tr = study_train(F, run)
    path = run.results / "tuning_trials.jsonl"
    trials = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    rng = np.random.default_rng(run.cfg.get("seed", 0) + len(trials) * 7919)
    t_end = time.time() + cfg["budget_minutes"] * 60 - sum(t["fit_s"] for t in trials)
    while len(trials) < cfg["max_trials"] and time.time() < t_end:
        params = HGB_DEFAULT | {"loss": "squared_error"} if not trials else _sample_params(rng)
        fit = dict(params, max_iter=2000, n_iter_no_change=30) if trials else dict(params)
        est, p, ft, pt = fit_predict(F, cols, tr, F.va, **fit)
        t = {"trial": len(trials), "params": params, **score(F, F.va, p), "fit_s": ft, "n_iter": int(est.n_iter_)}
        trials.append(clean(t))
        with open(path, "a") as f:
            f.write(json.dumps(clean(t)) + "\n")
        log.info("trial %d: %.2f%% (%s, %.0fs, %d iters)", t["trial"], t["median_abs_pct_error"],
                 {k: (round(v, 3) if isinstance(v, float) else v) for k, v in params.items()}, ft, t["n_iter"])
    best = min(trials, key=lambda t: t["median_abs_pct_error"])
    # scale the best settings up to more training rows
    cap = run.load("capacity")
    scale = []
    for n in sorted({min(len(F.tr), cap["n_train"] if r == "all" else int(r)) for r in cfg.get("scale_rows", ["all"])}
                    | {run.cfg.get("study_rows")}):
        idx = F.tr[sample_idx(len(F.tr), n, 0)]
        est, p, ft, _ = fit_predict(F, cols, idx, F.va, **dict(best["params"], max_iter=3000, n_iter_no_change=30))
        scale.append({"rows": len(idx), **score(F, F.va, p), "fit_s": ft, "n_iter": int(est.n_iter_)})
        log.info("best settings on %s rows: %.2f%%", f"{len(idx):,}", scale[-1]["median_abs_pct_error"])
    best_rows = min(scale, key=lambda s: s["median_abs_pct_error"] + 0.02 * (s["rows"] > scale[0]["rows"]))["rows"]
    # ridge alpha
    rid = []
    for a in cfg["ridge_alphas"]:
        _, p, ft, _ = fit_predict(F, cols, tr, F.va, family="ridge", alpha=a, log_cols=skewed_columns(cols))
        rid.append({"alpha": a, **score(F, F.va, p), "fit_s": ft})
    run.save("tuning", {"trials": trials, "best": best, "scale": scale, "best_rows": best_rows, "ridge": rid,
                        "ridge_best": min(rid, key=lambda r: r["median_abs_pct_error"]), "features": cols})


# ============================================================================ 7. test
def stage_test(run: Run):
    F = Frame(run)
    tun, sel = run.load("tuning"), run.load("selection")
    pool = np.concatenate([F.tr, F.va])                       # everything before the test months
    rows, preds = [], {}
    preds["baseline"] = np.zeros(len(F.te))
    ref = run.cfg.get("champion_reference") or {}     # the pre-lab champion, frozen so reruns compare like for like
    champ = ref.get("hgb") or run.base.get("models", {}).get("hgb", {})
    rows = ref.get("max_train_rows", run.cfg.get("base_max_train_rows", run.base.get("max_train_rows")))
    _, preds["champion (current settings)"], _, _ = fit_predict(F, F.champion_cols(), pool[sample_idx(len(pool), rows, 0)], F.te, **champ)
    cols = tun["features"]
    idx = pool[sample_idx(len(pool), None if tun["best_rows"] >= len(F.tr) else tun["best_rows"], 0)]
    _, preds["ridge (tuned)"], _, _ = fit_predict(F, cols, pool[sample_idx(len(pool), run.cfg.get("study_rows"), 0)], F.te,
                                                  family="ridge", alpha=tun["ridge_best"]["alpha"], log_cols=skewed_columns(cols))
    bp = dict(tun["best"]["params"], max_iter=3000, n_iter_no_change=30)
    est, preds["best model"], ft, _ = fit_predict(F, cols, idx, F.te, **bp)
    no_rs = [c for c in cols if c not in F.groups["repeat_sales"]]
    _, preds["best model without repeat sales"], _, _ = fit_predict(F, no_rs, idx, F.te, **bp)
    for k, p in preds.items():
        rows += breakdown(F, F.te, p, k)
        log.info("test %-32s %.2f%%", k, score(F, F.te, p)["median_abs_pct_error"])
    with open(run.cache / "best_model.pkl", "wb") as f:
        pickle.dump({"est": est, "columns": cols}, f)
    out = F.meta.iloc[F.te][["tid", "month", "region", "property_type", "log_price", "ref", "gap"]].copy()
    for k, p in preds.items():
        out[f"pred_{k}"] = p
    out.to_parquet(run.cache / "test_predictions.parquet", index=False)
    run.save("test", {"rows": rows, "train_rows": len(idx), "fit_s": ft, "params": bp, "features": cols,
                      "test_months": [month_label(F.meta["month"].iloc[F.te].min()), month_label(F.meta["month"].iloc[F.te].max())]})


# ============================================================================ 7b. time variables
TIME_NOTES = {"none": "No time variables.", "seasonal": "Month of year only (the champion's choice).",
              "all": "Month of year + trend (time index, reference age) + market momentum (3 v 12 month references)."}


def stage_time(run: Run):
    F = Frame(run)
    tun = run.load("tuning")
    tcols_all = F.time_cols("all")
    base = [c for c in tun["features"] if c not in tcols_all]
    bp = dict(tun["best"]["params"], max_iter=3000, n_iter_no_change=30)
    pool = np.concatenate([F.tr, F.va])
    n = run.cfg.get("time_rows", run.cfg.get("study_rows"))   # relative comparison: study rows keep it quick
    months = F.meta["month"].to_numpy()
    res = []
    # main: train on everything before the test months; long horizon: stop training 6 months earlier
    for horizon, cut in (("test months", months[F.te].min()), ("9 month horizon", months[F.te].min() - 6)):
        tr_all = np.flatnonzero(months < cut)
        ev = np.flatnonzero(months >= cut)
        tr = tr_all[sample_idx(len(tr_all), n, 0)]
        for setting in ("none", "seasonal", "all"):
            cols = base + F.time_cols(setting)
            _, p, ft, _ = fit_predict(F, cols, tr, ev, **bp)
            m = F.meta.iloc[ev]
            lp, ref = m["log_price"].to_numpy(), m["ref"].to_numpy()
            r = {"horizon": horizon, "setting": setting, "n_features": len(cols), **metric_row(lp, ref + p),
                 "train_to": month_label(cut - 1), "by_month": []}
            for mo, ii in m.groupby("month").indices.items():
                r["by_month"].append({"month": month_label(mo), **metric_row(lp[ii], ref[ii] + p[ii]),
                                      "bias_pct": float((np.exp(np.mean(ref[ii] + p[ii] - lp[ii])) - 1) * 100)})
            res.append(r)
            log.info("time %-16s %-8s %.2f%%", horizon, setting, r["median_abs_pct_error"])
    run.save("time", {"results": res, "variables": {g: F.groups[f"time_{g}"] for g in ("seasonal", "trend", "momentum")},
                      "notes": {c: FEATURE_NOTES.get(c, "") for c in tcols_all}, "settings": TIME_NOTES,
                      "configured": run.cfg.get("time_features", "seasonal")})


# ============================================================================ 8. AvE and ALE
def _bins(x: np.ndarray, q=10):
    ok = ~np.isnan(x)
    edges = np.unique(np.nanquantile(x[ok], np.linspace(0, 1, q + 1))) if ok.any() else np.array([0, 1])
    b = np.full(len(x), -1)
    if len(edges) > 1:
        b[ok] = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
    return b, edges


def _top_numeric(run: Run, k: int) -> list[str]:
    imp = run.load("selection")["importance"]
    chosen = set(run.load("tuning")["features"])
    return [r["feature"] for r in imp if r["feature"] in chosen and r["feature"] not in CATEGORICAL][:k]


def ale_1d(est, X: pd.DataFrame, col: str, bins=20):
    x = X[col].to_numpy()
    ok = ~np.isnan(x)
    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
    Xo = X[ok]
    b = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
    lo, hi = Xo.copy(), Xo.copy()
    lo[col], hi[col] = edges[b], edges[b + 1]
    d = est.predict(hi) - est.predict(lo)
    eff = pd.Series(d).groupby(b).mean().reindex(range(len(edges) - 1)).fillna(0).to_numpy()
    cnt = np.bincount(b, minlength=len(edges) - 1)
    acc = np.concatenate([[0], np.cumsum(eff)])
    centre = np.sum((acc[:-1] + acc[1:]) / 2 * cnt) / cnt.sum()
    return {"x": edges, "ale": acc - centre, "counts": cnt}


def stage_ave(run: Run):
    F = Frame(run)
    tp = pd.read_parquet(run.cache / "test_predictions.parquet")
    m = pickle.load(open(run.cache / "best_model.pkl", "rb"))
    est, cols = m["est"], m["columns"]
    Xte = F.X.iloc[F.te].reset_index(drop=True)
    act, pred = tp["gap"].to_numpy(), tp["pred_best model"].to_numpy()
    price_a, price_p = np.exp(tp["log_price"].to_numpy()), np.exp(tp["ref"].to_numpy() + pred)
    out = {"features": [], "ale": []}

    def summarise(name, keys, labels):
        df = pd.DataFrame({"k": keys, "a": act, "p": pred, "pa": price_a, "pp": price_p})
        df = df[df["k"] >= 0] if pd.api.types.is_numeric_dtype(df["k"]) else df
        g = df.groupby("k").agg(n=("a", "size"), actual_gap=("a", "mean"), pred_gap=("p", "mean"),
                                actual_price=("pa", "mean"), pred_price=("pp", "mean")).reset_index()
        g["label"] = [labels(k) for k in g["k"]]
        out["features"].append({"feature": name, **{c: g[c].tolist() for c in ("label", "n", "actual_gap", "pred_gap",
                                                                                   "actual_price", "pred_price")}})

    for c in _top_numeric(run, 10):
        b, e = _bins(Xte[c].to_numpy())
        summarise(c, b, lambda k, e=e: f"{e[k]:.3g}–{e[k + 1]:.3g}")
    summarise("region", tp["region"].to_numpy(), str)
    summarise("property_type", tp["property_type"].to_numpy(), str)
    summarise("month", tp["month"].to_numpy(), month_label)
    s = Xte.iloc[sample_idx(len(Xte), 20000, 4)][cols]
    for c in _top_numeric(run, 8):
        a = ale_1d(est, s, c)
        if a:
            out["ale"].append({"feature": c, **a})
    run.save("ave", out)


# ============================================================================ 9. PDP and ICE
def _grid(x: np.ndarray, n: int, lo=0.02, hi=0.98) -> np.ndarray:
    """PDP grid from the non-missing values (sklearn's percentiles fail on columns with NaN)."""
    return np.unique(np.nanquantile(x, np.linspace(lo, hi, n)))


def _pd(est, S, feats, grids, kind="average"):
    from sklearn.inspection import partial_dependence
    return partial_dependence(est, S, feats, kind=kind, custom_values={f: g for f, g in zip(feats, grids)}, method="brute")


def stage_pdp(run: Run):
    F = Frame(run)
    m = pickle.load(open(run.cache / "best_model.pkl", "rb"))
    est, cols = m["est"], m["columns"]
    Xte = F.X.iloc[F.te].reset_index(drop=True)[cols].astype("float64")   # pandas 3: PDP grid values are float64
    n_s = run.cfg.get("pdp_sample", 2000)
    S = Xte.iloc[sample_idx(len(Xte), n_s, 5)]
    top = _top_numeric(run, 8)
    one = []
    for c in top:
        # sales that have the feature (e.g. only repeat sales have prev_gap)
        has = Xte[Xte[c].notna()]
        Sc = has.iloc[sample_idx(len(has), n_s, 5)]
        keep = sample_idx(len(Sc), run.cfg.get("ice_lines", 150), 6)
        r = _pd(est, Sc, [c], [_grid(Sc[c].to_numpy(), 25)], kind="both")
        grid, ice, avg = r["grid_values"][0], r["individual"][0], r["average"][0]
        one.append({"feature": c, "grid": grid, "pdp": avg, "ice_centred": ice[keep] - ice[keep][:, :1],
                    "pdp_centred": avg - avg[0], "deciles": np.nanquantile(Sc[c], np.linspace(0.1, 0.9, 9)),
                    "sales_with_value_pct": float(Xte[c].notna().mean() * 100), "sample": len(Sc)})
    # interaction strength (Friedman's H) for pairs of the top 5, on a small sample
    S2 = S.iloc[:400]
    g = {c: _grid(Xte[c].to_numpy(), 10, 0.05, 0.95) for c in top[:5]}
    pd1 = {c: _pd(est, S2, [c], [g[c]])["average"][0] for c in top[:5]}
    hs = []
    for i, a in enumerate(top[:5]):
        for b in top[i + 1:5]:
            jk = _pd(est, S2, [a, b], [g[a], g[b]])["average"][0]
            jk_c = jk - jk.mean()
            fa, fb = pd1[a][:, None], pd1[b][None, :]
            resid = jk_c - (fa - fa.mean()) - (fb - fb.mean())
            hs.append({"a": a, "b": b, "h2": float((resid ** 2).sum() / max((jk_c ** 2).sum(), 1e-12))})
    hs.sort(key=lambda h: -h["h2"])
    a, b = hs[0]["a"], hs[0]["b"]
    r = _pd(est, S.iloc[:1000], [a, b], [_grid(Xte[a].to_numpy(), 20, 0.03, 0.97), _grid(Xte[b].to_numpy(), 20, 0.03, 0.97)])
    two = {"a": a, "b": b, "x": r["grid_values"][0], "y": r["grid_values"][1], "z": r["average"][0]}
    run.save("pdp", {"one_way": one, "h": hs, "two_way": two, "sample": len(S)})


# ============================================================================ 6b. LightGBM + Optuna
def _lgb_data(F: Frame, cols, idx):
    import lightgbm as lgb
    return lgb.Dataset(F.X.iloc[idx][cols], F.y[idx], categorical_feature=[c for c in cols if c in CATEGORICAL],
                       free_raw_data=True)


def _lgb_params(trial) -> dict:
    return {"objective": trial.suggest_categorical("objective", ["regression", "l1", "huber"]),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 1023, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 1000, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10, log=True)}


def _lgb_fit(F: Frame, cols, tr, params: dict, n_rounds: int, valid=None):
    import lightgbm as lgb
    p = dict(params, bagging_freq=1, verbose=-1, seed=0, num_threads=psutil.cpu_count(logical=False))
    cb, sets = [], []
    if valid is not None:
        sets = [_lgb_data(F, cols, valid)]
        cb = [lgb.early_stopping(50, verbose=False)]
    with Timer() as t:
        b = lgb.train(p, _lgb_data(F, cols, tr), num_boost_round=n_rounds, valid_sets=sets, callbacks=cb)
    return b, t.s


def stage_lgbm(run: Run):
    import optuna
    F = Frame(run)
    cfg = run.cfg.get("lgbm", {})
    cols = run.load("selection")["chosen"]
    tr = study_train(F, run)
    storage = f"sqlite:///{(run.results / 'optuna_lgbm.db').as_posix()}"
    study = optuna.create_study(study_name="lgbm", storage=storage, load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=run.cfg.get("seed", 0)))
    if not study.trials:   # start from the scikit-learn winner's shape
        study.enqueue_trial({"objective": "l1", "learning_rate": 0.1, "num_leaves": 255, "min_child_samples": 50,
                             "feature_fraction": 1.0, "bagging_fraction": 1.0, "lambda_l2": 0.03})

    def objective(trial):
        params = _lgb_params(trial)
        b, fs = _lgb_fit(F, cols, tr, params, cfg.get("max_rounds", 4000), valid=F.va)
        r = score(F, F.va, b.predict(F.X.iloc[F.va][cols], num_iteration=b.best_iteration))
        trial.set_user_attr("fit_s", fs)
        trial.set_user_attr("n_iter", int(b.best_iteration))
        trial.set_user_attr("metrics", r)
        log.info("lgbm trial %d: %.2f%% (%s, %.0fs, %d rounds)", trial.number, r["median_abs_pct_error"],
                 {k: (round(v, 3) if isinstance(v, float) else v) for k, v in params.items()}, fs, b.best_iteration)
        return r["median_abs_pct_error"]

    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    left = cfg.get("budget_minutes", 90) * 60 - sum(t.user_attrs.get("fit_s", 0) for t in done)
    if left > 0 and len(done) < cfg.get("max_trials", 80):
        study.optimize(objective, timeout=left, n_trials=cfg.get("max_trials", 80) - len(done))
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    best = min(done, key=lambda t: t.value)
    trials = [{"trial": t.number, "params": t.params, **t.user_attrs["metrics"], "fit_s": t.user_attrs["fit_s"],
               "n_iter": t.user_attrs["n_iter"]} for t in done]
    # scale up: best settings on more rows (early stopping on validation picks the rounds)
    scale = []
    for n in sorted({run.cfg.get("study_rows"), 2_000_000, len(F.tr)}):
        idx = F.tr[sample_idx(len(F.tr), n, 0)]
        b, fs = _lgb_fit(F, cols, idx, best.params, cfg.get("max_rounds", 4000) * 2, valid=F.va)
        r = score(F, F.va, b.predict(F.X.iloc[F.va][cols], num_iteration=b.best_iteration))
        scale.append({"rows": len(idx), **r, "fit_s": fs, "n_iter": int(b.best_iteration)})
        log.info("lgbm best settings on %s rows: %.2f%% (%d rounds)", f"{len(idx):,}", r["median_abs_pct_error"], b.best_iteration)
    top = min(scale, key=lambda s: s["median_abs_pct_error"])
    # final: train on every month before the test months with the rounds found above (+5% for the extra data)
    pool = np.concatenate([F.tr, F.va])
    pidx = pool if top["rows"] >= len(F.tr) else pool[sample_idx(len(pool), top["rows"], 0)]
    rounds = int(top["n_iter"] * 1.05) + 1
    final, fs = _lgb_fit(F, cols, pidx, best.params, rounds)
    pred = final.predict(F.X.iloc[F.te][cols])
    no_rs = [c for c in cols if c not in F.groups["repeat_sales"]]
    final2, _ = _lgb_fit(F, no_rs, pidx, best.params, rounds)
    pred2 = final2.predict(F.X.iloc[F.te][no_rs])
    rows = breakdown(F, F.te, pred, "LightGBM (Optuna)") + breakdown(F, F.te, pred2, "LightGBM without repeat sales")
    log.info("test LightGBM (Optuna)  %.2f%%; without repeat sales %.2f%%", rows[0]["median_abs_pct_error"],
             score(F, F.te, pred2)["median_abs_pct_error"])
    final.save_model(str(run.cache / "lgbm_model.txt"))
    tp = pd.read_parquet(run.cache / "test_predictions.parquet")
    tp["pred_LightGBM (Optuna)"], tp["pred_LightGBM without repeat sales"] = pred, pred2
    tp.to_parquet(run.cache / "test_predictions.parquet", index=False)
    run.save("lgbm", {"trials": trials, "best": {"trial": best.number, "params": best.params, "value": best.value},
                      "scale": scale, "rounds": rounds, "train_rows": len(pidx), "fit_s": fs, "test_rows": rows,
                      "features": cols})


# ============================================================================ 9b. SHAP
def stage_shap(run: Run):
    import lightgbm as lgb
    import shap
    F = Frame(run)
    lg = run.load("lgbm")
    cols = lg["features"]
    booster = lgb.Booster(model_file=str(run.cache / "lgbm_model.txt"))
    X = F.X.iloc[F.te].reset_index(drop=True)[cols]
    S = X.iloc[sample_idx(len(X), run.cfg.get("shap_sample", 5000), 7)]
    # TreeSHAP: LightGBM's own multithreaded implementation (same values as shap.TreeExplainer, far faster on
    # thousands of trees); shap checks a few rows below
    sv = booster.predict(S, pred_contrib=True)[:, :-1]
    chk = shap.TreeExplainer(booster).shap_values(S.iloc[:20]) if run.cfg.get("shap_check", True) else None
    check_diff = float(np.max(np.abs(chk - sv[:20]))) if chk is not None else None
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(-mean_abs)
    top = [cols[i] for i in order[:15]]
    pts = sample_idx(len(S), 1500, 8)
    bees = []
    for i in order[:15]:
        x = S.iloc[pts, i].to_numpy(dtype=float)
        ok = ~np.isnan(x)
        rank = np.full(len(x), np.nan)
        if ok.any():
            rank[ok] = pd.Series(x[ok]).rank(pct=True).to_numpy()
        bees.append({"feature": cols[i], "shap": sv[pts, i], "value_pct": rank})
    dep = []
    for i in order[:8]:
        if cols[i] in CATEGORICAL:
            continue
        dep.append({"feature": cols[i], "x": S.iloc[pts, i].to_numpy(dtype=float), "shap": sv[pts, i]})
    run.save("shap", {"importance": [{"feature": cols[i], "mean_abs_shap": float(mean_abs[i])} for i in order],
                      "beeswarm": bees, "dependence": dep, "sample": len(S), "top": top,
                      "check_max_diff": check_diff})


# ============================================================================ 10. extra data
def stage_extra(run: Run):
    import yaml
    from geodata.config import REPO_ROOT
    ideas = yaml.safe_load(open(Path(__file__).with_name("extra_data.yaml"), encoding="utf-8"))
    src = yaml.safe_load(open(REPO_ROOT / "config" / "sources.yaml", encoding="utf-8"))
    have = set((src.get("sources") or src).keys())
    for i in ideas:
        i["in_sources_yaml"] = i.get("source_key") in have if i.get("source_key") else False
    run.save("extra", {"ideas": ideas})


STAGES = {"splits": stage_splits, "capacity": stage_capacity, "features": stage_features,
          "correlation": stage_correlation, "selection": stage_selection, "tuning": stage_tuning, "test": stage_test,
          "time": stage_time, "ave": stage_ave, "pdp": stage_pdp, "extra": stage_extra, "lgbm": stage_lgbm,
          "shap": stage_shap}
