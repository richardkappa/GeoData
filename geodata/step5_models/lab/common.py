"""Lab helpers: the run folder, JSON results, the cached dataset, metrics and model builders."""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from geodata.step5_models import house_prices as hp

log = logging.getLogger("model_lab")
CATEGORICAL = hp.CATEGORICAL                      # property_type, old_new, duration, region


@dataclass
class Run:
    root: Path
    cfg: dict          # lab config
    base: dict         # 5_house_prices.yaml

    @property
    def cache(self) -> Path:
        p = self.root / "cache"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def results(self) -> Path:
        p = self.root / "results"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def done(self, stage: str) -> bool:
        return (self.results / f"{stage}.json").exists()

    def save(self, stage: str, obj: dict):
        (self.results / f"{stage}.json").write_text(json.dumps(clean(obj), indent=1), encoding="utf-8")

    def load(self, stage: str) -> dict:
        return json.loads((self.results / f"{stage}.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------ cached dataset
    def meta(self) -> pd.DataFrame:
        return pd.read_parquet(self.cache / "sales.parquet")

    def X(self, columns=None) -> pd.DataFrame:
        return pd.read_parquet(self.cache / "X.parquet", columns=columns)

    def groups(self) -> dict:
        return json.loads((self.cache / "feature_groups.json").read_text())


def clean(o):
    """JSON-safe: numpy scalars to Python, NaN/inf to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------- metrics
def ape(actual_log, pred_log) -> np.ndarray:
    return np.abs(np.exp(np.asarray(pred_log) - np.asarray(actual_log)) - 1)


def mdape(actual_log, pred_log) -> float:
    """Median absolute % error, as used for the champion."""
    return float(np.median(ape(actual_log, pred_log)) * 100)


def metric_row(actual_log, pred_log) -> dict:
    m = hp.metrics(np.asarray(actual_log), np.asarray(pred_log))
    return {k: m[k] for k in ("n", "median_abs_pct_error", "within_10pct", "within_20pct", "rmse_log")}


# ---------------------------------------------------------------- models
HGB_DEFAULT = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=100)


def hgb(columns, **params):
    """HistGradientBoosting on the gap, with the sale-detail columns treated as categories."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    p = dict(HGB_DEFAULT, early_stopping=True, random_state=0) | params
    return HistGradientBoostingRegressor(categorical_features=[c in CATEGORICAL for c in columns], **p)


def ridge(columns, alpha=1.0, log_cols=()):
    """Ridge on the gap: categories one-hot, skewed columns log1p, then median impute and scale."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
    cat = [c for c in columns if c in CATEGORICAL]
    logc = [c for c in columns if c in set(log_cols) and c not in CATEGORICAL]
    num = [c for c in columns if c not in CATEGORICAL and c not in set(logc)]
    parts = [("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cat),
             ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)]
    if logc:
        parts.append(("log", make_pipeline(SimpleImputer(strategy="median"),
                                           FunctionTransformer(lambda a: np.log1p(np.clip(a, 0, None))),
                                           StandardScaler()), logc))
    return make_pipeline(ColumnTransformer(parts), Ridge(alpha=alpha))


def skewed_columns(columns) -> list[str]:
    """Distances, travel times and counts: long right tails, so ridge gets log1p of them."""
    keys = ("dist_", "walk_", "drive_", "_within_", "population_", "residents_", "households_", "uprn_count",
            "bua_hectares", "persons_per_square", "footfall")
    return [c for c in columns if any(k in c for k in keys)]


def sample_idx(n_total: int, n: int | None, seed: int = 0) -> np.ndarray:
    if n is None or n >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, n, replace=False))


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t0
