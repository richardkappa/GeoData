"""House price model: predict each Land Registry sale's price, then score saved models on newly published sales.

Every model predicts how far a sale's log price sits from a *local reference*: the geometric mean price of
same-type sales in its postcode sector over the months before the sale (falling back to the district, then
the region). Only earlier months feed the reference, so nothing leaks from the sale itself or from later sales.

Families compared: ``baseline`` (the reference alone), ``ridge`` (linear) and ``hgb`` (gradient boosting).
Plain pandas / numpy / scikit-learn in here; reading and writing files is done by ``05_house_prices.py``.
"""
from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TYPES = ["D", "S", "T", "F"]                       # detached, semi, terraced, flat (O = other, dropped)
VOCAB = {"property_type": TYPES, "old_new": ["N", "Y"], "duration": ["F", "L"]}
LEVELS = {                                          # local reference levels, narrowest first
    "sector_type": ["sector", "property_type"],
    "sector": ["sector"],
    "district_type": ["district", "property_type"],
    "district": ["district"],
    "region_type": ["region", "property_type"],
}
REF_ORDER = ["sector_type", "district_type", "region_type"]
EW = ("E92000001", "W92000004")


# ----------------------------------------------------------------------------- sales
def month_index(dates) -> np.ndarray:
    d = pd.to_datetime(pd.Series(dates))
    return (d.dt.year * 12 + d.dt.month - 1).to_numpy(np.int32)


def month_label(m: int) -> str:
    return f"{m // 12:04d}-{m % 12 + 1:02d}"


def tid_hash(ids) -> np.ndarray:
    """Land Registry transaction IDs are GUIDs; both halves XORed make a compact int64 key."""
    h = pd.Series(ids).astype(str).str.replace(r"[{}\-]", "", regex=True).str.ljust(32, "0")
    return np.array([int(x[:16], 16) ^ int(x[16:32], 16) for x in h], dtype=np.uint64).view(np.int64)


def prepare_sales(pp: pd.DataFrame, lookup: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Standard residential sales (category A, types D/S/T/F) within the price limits, with geography."""
    f = cfg.get("filters", {})
    s = pp[(pp["ppd_category_type"].astype(str) == "A") & pp["property_type"].astype(str).isin(TYPES)]
    s = s[s["price"].between(f.get("min_price", 10_000), f.get("max_price", 5_000_000))]
    s = s.dropna(subset=["postcode_ns", "date_of_transfer"])
    out = pd.DataFrame({
        "tid": tid_hash(s["transaction_id"]),
        "postcode_ns": s["postcode_ns"].astype(str).to_numpy(),
        "month": month_index(s["date_of_transfer"]),
        "property_type": s["property_type"].astype(str).to_numpy(),
        "old_new": s["old_new"].astype(str).to_numpy(),
        "duration": s["duration"].astype(str).to_numpy(),
        "log_price": np.log(s["price"].astype("float64").to_numpy()),
    })
    return add_geo(out, lookup)


def add_geo(df: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    pc = df["postcode_ns"]
    df["sector"] = pc.str[:-2]                      # outward code + first inward digit, e.g. AL100
    df["district"] = pc.str[:-3]                    # outward code, e.g. AL10
    reg = lookup.set_index("postcode_ns")["region"]
    df["region"] = pc.map(reg).fillna("unknown").to_numpy()
    return df


def region_column(lookup: pd.DataFrame) -> pd.Series:
    """English regions, plus Wales as one region (its rgn code is a pseudo code)."""
    r = lookup["rgn26cd"].astype(str)
    return r.where(r.str.startswith("E12"), lookup["ctry26cd"].astype(str))


# ----------------------------------------------------------------------------- local reference prices
def prior_stats(sales: pd.DataFrame, window: int, last_month: int) -> dict[str, pd.DataFrame]:
    """Per level: mean log price and count over the ``window`` months before each month, up to last_month + 1."""
    months = np.arange(sales["month"].min(), last_month + 2)
    out = {}
    for name, keys in LEVELS.items():
        g = sales.groupby(keys + ["month"], observed=True)["log_price"].agg(["sum", "count"])
        wide_s = g["sum"].unstack("month").reindex(columns=months, fill_value=0).fillna(0).to_numpy()
        wide_c = g["count"].unstack("month").reindex(columns=months, fill_value=0).fillna(0).to_numpy()
        idx = g["sum"].unstack("month").index
        cs = np.concatenate([np.zeros((len(idx), 1)), np.cumsum(wide_s, axis=1)], axis=1)
        cc = np.concatenate([np.zeros((len(idx), 1)), np.cumsum(wide_c, axis=1)], axis=1)
        j = np.arange(len(months))
        lo = np.maximum(j - window, 0)
        ws, wc = cs[:, j] - cs[:, lo], cc[:, j] - cc[:, lo]     # sum over months [m - window, m)
        arrays = [np.repeat(idx.get_level_values(i).to_numpy(), len(months)) for i in range(len(keys))]
        mi = pd.MultiIndex.from_arrays(arrays + [np.tile(months, len(idx))], names=keys + ["month"])
        long = pd.DataFrame({"n": wc.ravel(), "s": ws.ravel()}, index=mi)
        long = long[long["n"] > 0]
        out[name] = pd.DataFrame({f"{name}_mean": (long["s"] / long["n"]).astype("float32"),
                                  f"{name}_n": long["n"].astype("float32")})
    return out


def add_reference(df: pd.DataFrame, stats: dict, min_sales: int) -> pd.DataFrame:
    for name, keys in LEVELS.items():
        df = df.join(stats[name], on=keys + ["month"])
    ref = pd.Series(np.nan, index=df.index)
    for name in reversed(REF_ORDER):               # narrowest level with enough sales wins
        ok = df[f"{name}_n"] >= min_sales
        ref = ref.mask(ok, df[f"{name}_mean"])
    df["ref"] = ref.astype("float64")
    for name in LEVELS:                             # level means relative to the reference
        df[f"{name}_mean"] = df[f"{name}_mean"] - df["ref"]
        df[f"{name}_n"] = np.log1p(df[f"{name}_n"].fillna(0))
    return df


# ----------------------------------------------------------------------------- features
def feature_frame(df: pd.DataFrame, pc_features: pd.DataFrame) -> pd.DataFrame:
    """Model inputs: sale details, local reference columns and postcode features (joined on postcode_ns)."""
    X = pd.DataFrame(index=df.index)
    for c, vocab in VOCAB.items():
        codes = pd.Categorical(df[c], categories=vocab).codes.astype("float32")
        X[c] = np.where(codes >= 0, codes, np.nan).astype("float32")
    X["region"] = df["region_code"].astype("float32")
    X["month_of_year"] = (df["month"] % 12).astype("float32")
    X["ref"] = df["ref"].astype("float32")
    for name in LEVELS:
        X[f"{name}_mean"] = df[f"{name}_mean"].astype("float32")
        X[f"{name}_n"] = df[f"{name}_n"].astype("float32")
    pcf = pc_features.reindex(df["postcode_ns"].to_numpy())
    pcf.index = df.index
    return pd.concat([X, pcf], axis=1)


CATEGORICAL = list(VOCAB) + ["region"]


# ----------------------------------------------------------------------------- models
class PriceModel:
    """A fitted model plus what it needs to predict: regions, cut-off month and the families' settings."""

    def __init__(self, family: str, params: dict, regions: list[str], cutoff: int):
        self.family, self.params, self.regions, self.cutoff = family, params, regions, cutoff
        self.created = dt.datetime.now().isoformat(timespec="seconds")
        self.est = None
        self.columns: list[str] = []

    @property
    def id(self) -> str:
        return f"{self.family}_{month_label(self.cutoff)}_{self.created.replace(':', '').replace('-', '')}"

    def _estimator(self, X: pd.DataFrame):
        if self.family == "baseline":
            return None
        if self.family == "ridge":
            from sklearn.compose import ColumnTransformer
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import Ridge
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import OneHotEncoder, StandardScaler
            num = [c for c in X.columns if c not in CATEGORICAL]
            pre = ColumnTransformer([
                ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
                ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)])
            return make_pipeline(pre, Ridge(alpha=self.params.get("alpha", 1.0)))
        if self.family == "hgb":
            from sklearn.ensemble import HistGradientBoostingRegressor
            p = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=100) | self.params
            return HistGradientBoostingRegressor(categorical_features=[c in CATEGORICAL for c in X.columns],
                                                 early_stopping=True, random_state=0, **p)
        raise ValueError(f"unknown model family {self.family}")

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "PriceModel":
        self.columns = list(X.columns)
        self.est = self._estimator(X)
        if self.est is not None:
            self.est.fit(X, y)
        return self

    def predict_resid(self, X: pd.DataFrame) -> np.ndarray:
        if self.est is None:
            return np.zeros(len(X))
        return self.est.predict(X.reindex(columns=self.columns))


# ----------------------------------------------------------------------------- metrics
def metrics(actual_log: np.ndarray, pred_log: np.ndarray) -> dict:
    ape = np.abs(np.exp(pred_log - actual_log) - 1)
    return {"n": int(len(ape)),
            "median_abs_pct_error": round(float(np.median(ape)) * 100, 2) if len(ape) else None,
            "within_10pct": round(float(np.mean(ape <= 0.10)) * 100, 1) if len(ape) else None,
            "within_20pct": round(float(np.mean(ape <= 0.20)) * 100, 1) if len(ape) else None,
            "rmse_log": round(float(np.sqrt(np.mean((pred_log - actual_log) ** 2))), 4) if len(ape) else None}


def metrics_by(df: pd.DataFrame, pred_log: np.ndarray, label: str) -> list[dict]:
    rows = [{"model": label, "group": "all", **metrics(df["log_price"].to_numpy(), pred_log)}]
    for col in ("region", "property_type"):
        for k, idx in df.groupby(col).indices.items():
            rows.append({"model": label, "group": f"{col}={k}",
                         **metrics(df["log_price"].to_numpy()[idx], pred_log[idx])})
    return rows


# ----------------------------------------------------------------------------- workflow
class Data:
    """Sales with reference prices and features, built once per run."""

    def __init__(self, pp, lookup, pc_features, cfg):
        lookup = lookup.copy()
        lookup["region"] = region_column(lookup)
        self.cfg = cfg
        self.lookup = lookup
        self.regions = sorted(r for r in lookup["region"].dropna().unique() if r.startswith(("E12", "W92")))
        self.pc_features = pc_features
        sales = prepare_sales(pp, lookup, cfg)
        self.last_month = int(sales["month"].max())
        self.first_month = int(sales["month"].min())
        self.stats = prior_stats(sales, cfg.get("window_months", 12), self.last_month)
        sales = add_reference(sales, self.stats, cfg.get("min_sales", 5))
        sales["region_code"] = pd.Categorical(sales["region"], categories=self.regions).codes
        sales.loc[sales["region_code"] < 0, "region_code"] = np.nan
        self.sales = sales[(sales["month"] >= self.first_month + cfg.get("warmup_months", 12))
                           & sales["ref"].notna()].reset_index(drop=True)
        log.info("sales %s to %s: %s usable (%s without a local reference dropped)", month_label(self.first_month),
                 month_label(self.last_month), f"{len(self.sales):,}", f"{int(sales['ref'].isna().sum()):,}")

    def X(self, df):
        return feature_frame(df, self.pc_features)

    def sample(self, df, seed=0):
        n = self.cfg.get("max_train_rows", 1_000_000)
        return df.sample(n, random_state=seed) if len(df) > n else df


def compare(data: Data, families: list[str]) -> tuple[list[dict], str]:
    """Fit each family on the months before the holdout and score it on the holdout months."""
    cut = data.last_month - data.cfg.get("holdout_months", 3)
    train = data.sample(data.sales[data.sales["month"] <= cut])
    test = data.sales[data.sales["month"] > cut].reset_index(drop=True)
    Xtr, Xte = data.X(train), data.X(test)
    rows, best = [], (None, np.inf)
    for fam in families:
        t0 = dt.datetime.now()
        m = PriceModel(fam, (data.cfg.get("models") or {}).get(fam) or {}, data.regions, cut)
        m.fit(Xtr, train["log_price"].to_numpy() - train["ref"].to_numpy())
        pred = test["ref"].to_numpy() + m.predict_resid(Xte)
        r = metrics_by(test, pred, fam)
        secs = (dt.datetime.now() - t0).total_seconds()
        for x in r:
            x.update(train_rows=len(train), holdout=f"{month_label(cut + 1)}..{month_label(data.last_month)}",
                     seconds=round(secs))
        rows += r
        log.info("%-8s holdout median abs error %.1f%%  within 10%%: %.0f%%  (%ds)", fam,
                 r[0]["median_abs_pct_error"], r[0]["within_10pct"], secs)
        if r[0]["median_abs_pct_error"] < best[1]:
            best = (fam, r[0]["median_abs_pct_error"])
    return rows, best[0]


def fit_all(data: Data, family: str) -> PriceModel:
    """Refit a family on every usable sale (sampled) for use on future sales."""
    train = data.sample(data.sales, seed=1)
    m = PriceModel(family, (data.cfg.get("models") or {}).get(family) or {}, data.regions, data.last_month)
    return m.fit(data.X(train), train["log_price"].to_numpy() - train["ref"].to_numpy())


def score(data: Data, model: PriceModel, skip_tids: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Predictions for sales the model has never seen (tids not in ``skip_tids``)."""
    new = data.sales[~np.isin(data.sales["tid"].to_numpy(), skip_tids)].reset_index(drop=True)
    pred = new["ref"].to_numpy() + model.predict_resid(data.X(new)) if len(new) else np.array([])
    return new, pred


def predict_postcodes(data: Data, model: PriceModel) -> pd.DataFrame:
    """Typical price for every live England and Wales postcode and property type, for the month after the data."""
    lk = data.lookup
    live = lk["live"].astype(bool) if "live" in lk else pd.Series(True, index=lk.index)
    pcs = lk.loc[live & lk["ctry26cd"].isin(EW), "postcode_ns"].astype(str)
    out = []
    for t in TYPES:
        df = pd.DataFrame({"postcode_ns": pcs.to_numpy(), "property_type": t, "old_new": "N",
                           "duration": "L" if t == "F" else "F", "month": data.last_month + 1})
        df = add_geo(df, lk)
        df = add_reference(df, data.stats, data.cfg.get("min_sales", 5))
        df["region_code"] = pd.Categorical(df["region"], categories=data.regions).codes
        df.loc[df["region_code"] < 0, "region_code"] = np.nan
        ok = df["ref"].notna().to_numpy()
        pred = np.full(len(df), np.nan)
        if ok.any():
            pred[ok] = df.loc[ok, "ref"].to_numpy() + model.predict_resid(data.X(df[ok]))
        out.append(pd.DataFrame({"postcode_ns": df["postcode_ns"], "property_type": t,
                                 "predicted_price": (np.round(np.exp(pred) / 100) * 100).astype("float32")}))
    res = pd.concat(out, ignore_index=True)
    res.attrs["month"] = month_label(data.last_month + 1)
    return res
