"""Where police.uk crime data is complete enough to use.

Forces sometimes send nothing, or part of a month, and Greater Manchester Police sends nothing at all. Counting those
months as they stand would read as low or falling crime, so places policed by such a force are left blank:

* a month is incomplete if the force sent under ``min_month`` (default 0.5) of its usual month (the median);
* one crime type is incomplete in those months, and in any with under ``min_month_type`` (default 0.3) of its usual
  month (Gloucestershire sent almost no anti-social behaviour from February 2026). The bar is lower because single
  types swing more: bike theft halves every winter;
* a force is covered over a period, for all crime or one type, if what its incomplete months lack is at most
  ``max_missing`` (default 0.025) of the period's usual crimes;
* each council belongs to the force that records most of its crime. It has no data if that crime comes to under
  ``min_rate`` (default 0.2) of the typical council's per resident (Greater Manchester, Scotland).

British Transport Police works everywhere, so its gaps blank nowhere: if it is not covered, all its crimes are
left out of every count, so that periods and places are compared like for like.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

FILE = "police/crimes.parquet"
TABLE = "police_cover.parquet"          # in 3_features: one row per council, read by step 4
NATIONAL = "British Transport Police"


ALL = "all crime"
MIN_USUAL = 50                          # crime types with fewer a month are too few to judge on their own


def shortfalls(counts: pd.DataFrame, min_month: float = 0.5, min_month_type: float = 0.3) -> tuple[dict, dict]:
    """What each force's incomplete months lack. ``counts``: (force, crime type) x months.
    Returns ({force: {type: {month: crimes short}}}, {force: {type: usual crimes a month}}), with ALL as a type."""
    def usual_and_low(c, share):
        u = c.where(c > 0).median(axis=1)
        return u, c.lt(u * share, axis=0)
    total = counts.groupby(level=0).sum()
    u_t, low_t = usual_and_low(counts, min_month_type)
    u_a, low_a = usual_and_low(total, min_month)
    low_t &= (u_t >= MIN_USUAL).to_numpy()[:, None]
    low_t |= low_a.loc[counts.index.get_level_values(0)].to_numpy()
    lack_t = counts.rsub(u_t, axis=0).clip(lower=0).where(low_t, 0.0)
    lack_a = total.rsub(u_a, axis=0).clip(lower=0)
    # all crime is short in its own low months, and by no more than its missing types in the others
    lack_a = lack_a.where(low_a, np.minimum(lack_a, lack_t.groupby(level=0).sum()))
    short: dict = {}
    for (force, kind), row in lack_t.iterrows():
        if (row > 0).any():
            short.setdefault(force, {})[kind] = {m: round(float(v), 1) for m, v in row.items() if v > 0}
    for force, row in lack_a.iterrows():
        if (row > 0).any():
            short.setdefault(force, {})[ALL] = {m: round(float(v), 1) for m, v in row.items() if v > 0}
    usual = {f: {ALL: float(u_a[f]), **{k: float(v) for k, v in u_t[f].items()}} for f in total.index}
    return short, usual


class Cover:
    def __init__(self, table: pd.DataFrame, months: list[str], short: dict, usual: dict, max_missing: float = 0.025):
        self.table, self.months, self.short, self.usual, self.max_missing = table, months, short, usual, max_missing
        self.leave_out = [NATIONAL] if NATIONAL in self.gaps() else []

    def gaps(self, kind: str | None = None, last: int | None = None) -> dict[str, float]:
        """{force: share of the period's crimes missing}, for forces not covered (see the top of this file)."""
        want = self.months[-last:] if last else self.months
        out = {}
        for force, kinds in self.short.items():
            lack = sum(kinds.get(kind or ALL, {}).get(m, 0) for m in want)
            share = lack / max(self.usual[force].get(kind or ALL, 0) * len(want), 1)
            if share > self.max_missing:
                out[force] = round(share, 3)
        return out

    def councils(self, last: int | None = None, kind: str | None = None) -> set[str]:
        """Councils covered over the last ``last`` months (default: all) for all crime or one crime type."""
        t = self.table
        return set(t.loc[t["force"].notna() & ~t["force"].isin(self.gaps(kind, last)), "lad26cd"])

    def mask(self, lad: pa.ChunkedArray | pa.Array, last: int | None = None, kind: str | None = None) -> np.ndarray:
        """True for each row of council codes that is covered."""
        ok = pc.is_in(pc.cast(lad, pa.string()), value_set=pa.array(sorted(self.councils(last, kind)), pa.string()))
        return pc.fill_null(ok, False).to_numpy(zero_copy_only=False)

    def save(self, path: Path) -> None:
        from .. import io
        t = self.table.assign(covered=self.table["lad26cd"].isin(self.councils()))
        io.write_table(pa.Table.from_pandas(t, preserve_index=False), path,
                       meta={"months": self.months, "short": self.short, "usual": self.usual,
                             "max_missing": self.max_missing})


def load(path: Path) -> Cover | None:
    import json
    if not path.exists():
        return None
    t = pq.read_table(path)
    m = json.loads(t.schema.metadata[b"geodata"])
    return Cover(t.to_pandas(), m["months"], m["short"], m["usual"], m["max_missing"])


def build(data_dir: Path, full, residents: np.ndarray, cfg: dict | None = None) -> Cover | None:
    """Coverage of every council from the extracted crimes. ``full``: every postcode; ``residents``: people in each."""
    from scipy.spatial import cKDTree
    cfg = cfg or {}
    f = data_dir / "1_extract" / FILE
    if not f.exists() or "lad26cd" not in full.table.column_names:
        return None
    t = pq.read_table(f, columns=["month", "falls_within", "crime_type", "easting", "northing"]).to_pandas()
    for c in ("month", "falls_within", "crime_type"):
        t[c] = t[c].astype(str)
    counts = t.groupby(["falls_within", "crime_type", "month"]).size().unstack(fill_value=0).sort_index(axis=1)
    short, usual = shortfalls(counts, float(cfg.get("min_month", 0.5)), float(cfg.get("min_month_type", 0.3)))

    lad = pd.Series(full.table["lad26cd"].to_pandas()).to_numpy(dtype=object)
    ok = np.isfinite(full.x) & np.isfinite(full.y) & pd.notna(lad)
    t = t[t["falls_within"] != NATIONAL]
    p = t.groupby(["easting", "northing", "falls_within"]).size().rename("n").reset_index()   # map points repeat a lot
    i = cKDTree(np.column_stack([full.x[ok], full.y[ok]])).query(p[["easting", "northing"]].to_numpy(), workers=-1)[1]
    p["lad26cd"] = lad[ok][i]
    by = p.groupby(["lad26cd", "falls_within"])["n"].sum().reset_index()
    top = by.sort_values("n", ascending=False).drop_duplicates("lad26cd").set_index("lad26cd")
    people = pd.Series(residents[ok]).groupby(lad[ok]).sum()
    out = pd.DataFrame({"residents": people, "crimes": top["n"], "force": top["falls_within"]}).reindex(people.index)
    out["crimes"] = out["crimes"].fillna(0)
    rate = out["crimes"] / out["residents"].clip(lower=1)
    out.loc[rate < float(cfg.get("min_rate", 0.2)) * rate[rate > 0].median(), "force"] = None
    cover = Cover(out.rename_axis("lad26cd").reset_index(), list(counts.columns), short, usual,
                  float(cfg.get("max_missing", 0.025)))
    for kind in (None, *sorted({k for f in short.values() for k in f} - {ALL})):
        for force, share in cover.gaps(kind).items():
            log.info("police: %s not covered for %s: %.0f%% missing", force, kind or ALL, 100 * share)
    log.info("police: %d of %d councils covered for %s .. %s", len(cover.councils()), len(out),
             counts.columns[0], counts.columns[-1])
    return cover


def is_police(spec: dict) -> bool:
    return spec.get("file") == FILE


def crime_type(spec: dict) -> str | None:
    """The one crime type a point dataset holds, or None (all crime)."""
    t = (spec.get("filter") or {}).get("crime_type")
    return t if isinstance(t, str) else None


def covered_points(cover: Cover, P, full, kind: str | None = None) -> np.ndarray:
    """True for the crimes to count: in a covered council and not by a force left out (needs P.table falls_within)."""
    from scipy.spatial import cKDTree
    ok = np.isfinite(full.x) & np.isfinite(full.y)
    good = cover.mask(full.table["lad26cd"], kind=kind)[ok]
    at = pd.DataFrame({"x": P.x, "y": P.y})              # look each map point up once: they repeat a lot
    group = at.groupby(["x", "y"], sort=False).ngroup().to_numpy()
    xy = at.drop_duplicates().to_numpy()                 # in order of first appearance, like the group numbers
    keep = good[cKDTree(np.column_stack([full.x[ok], full.y[ok]])).query(xy, workers=-1)[1]][group]
    if cover.leave_out:
        by = pc.is_in(pc.cast(P.table["falls_within"], pa.string()), value_set=pa.array(cover.leave_out))
        keep &= ~pc.fill_null(by, False).to_numpy(zero_copy_only=False)
    return keep
