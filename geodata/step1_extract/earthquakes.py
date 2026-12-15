"""Earthquakes: the BGS UK earthquake catalogue (historical from 1382, instrumental from 1970).

Every earthquake in the British Geological Survey's database for the box 49-63°N, 12°W-5°E (the UK, Ireland,
the North Sea and the near continent), from its public search (www.earthquakes.bgs.ac.uk, "Earthquake Database
Search", CSV output). Before 1970 the events come from historical accounts (magnitudes estimated from felt reports,
mostly 3 and over); from 1970 they are recorded by the BGS seismic network, which picks up much smaller events
and has improved over time (the 1970s caught fewer small events than later decades).

Output ``bgs_earthquakes/earthquakes.parquet``: ``date``, ``year``, ``time``, ``lat``, ``lon``, ``depth_km``,
``ml`` (local magnitude), ``induced`` (true where BGS flags the event as caused by people: mining, fracking,
quarrying), ``locality``, ``easting``/``northing`` (BNG).

Licence: free to use with acknowledgement (BGS metadata: "no restrictions on use, but an appropriate copyright
acknowledgement must be made"): "Contains British Geological Survey materials © UKRI <year>".
"""
from __future__ import annotations

import datetime as dt
import logging
import re

import numpy as np
import pandas as pd
import pyarrow as pa

from .. import download as dl
from .. import io
from . import source

log = logging.getLogger(__name__)

URL = "https://www.earthquakes.bgs.ac.uk/cgi-bin/get_events"
BOX = {"lat1": 49, "lat2": 63, "lon1": -12, "lon2": 5}
# the search is asked in pieces so that no reply gets too big
PERIODS = [("1000-01-01", "1969-12-31"), ("1970-01-01", "1989-12-31"), ("1990-01-01", "2009-12-31"),
           ("2010-01-01", None)]
ROW = re.compile(r"^\s*\d{4}-\d{2}-\d{2},")


def _query(date1: str, date2: str, timeout: int) -> list[list[str]]:
    params = {**BOX, "lat0": "", "lon0": "", "radius": "", "date1": date1, "date2": date2, "dep1": "", "dep2": "",
              "mag1": "", "mag2": "", "nsta1": "", "nsta2": "", "output": "csv"}
    text = dl.get_text(URL, params=params, timeout=timeout)
    if "yyyy-mm-dd" not in text:
        raise RuntimeError(f"BGS earthquake search: unexpected reply for {date1} to {date2}: {text[:200]!r}")
    rows = []
    for line in re.split(r"<br>", text, flags=re.I):
        line = re.sub(r"<[^>]+>", "", line).strip()
        if ROW.match(line):
            p = [s.strip() for s in line.split(",")]
            rows.append(p[:7] + [" ".join(s for s in p[7:] if s)])   # locality can hold commas
    log.info("bgs_earthquakes: %s to %s: %s events", date1, date2, f"{len(rows):,}")
    return rows


@source("bgs_earthquakes", order=67, keys=["easting/northing"],
        description="BGS UK earthquake catalogue: date, place, depth and magnitude of every recorded earthquake")
def bgs_earthquakes(settings, params):
    out = settings.out("bgs_earthquakes") / "earthquakes.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    raw = settings.raw("bgs_earthquakes") / "bgs_earthquakes.csv"
    if raw.exists() and not settings.force:
        log.info("cached  %s", raw.name)
        df = pd.read_csv(raw, dtype=str, keep_default_na=False)
    else:
        today = dt.date.today().isoformat()
        rows = [r for a, b in params.get("periods", PERIODS) for r in _query(a, b or today, max(settings.timeout, 300))]
        df = pd.DataFrame(rows, columns=["date", "time", "lat", "lon", "depth", "ml", "induced", "locality"])
        raw.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(raw, index=False)
    num = lambda c: pd.to_numeric(df[c].str.strip(), errors="coerce")
    t = pd.DataFrame({"date": df["date"].str.strip(), "year": pd.to_numeric(df["date"].str[:4], errors="coerce").astype("Int64"),
                      "time": df["time"].str.strip(), "lat": num("lat"), "lon": num("lon"), "depth_km": num("depth"),
                      "ml": num("ml"), "induced": df["induced"].str.strip().str.upper().eq("I"),
                      "locality": df["locality"].str.strip().str.title()})
    t = t.drop_duplicates()
    e, n = io.bng_from_lonlat(t["lon"].to_numpy(), t["lat"].to_numpy())
    t["easting"], t["northing"] = np.round(e, 1), np.round(n, 1)
    log.info("bgs_earthquakes: %s events, %s with a magnitude, %s ML 3+, %s flagged induced", f"{len(t):,}",
             f"{t['ml'].notna().sum():,}", f"{(t['ml'] >= 3).sum():,}", f"{t['induced'].sum():,}")
    io.write_table(pa.Table.from_pandas(t, preserve_index=False), out,
                   meta={"source": URL, "box": BOX, "downloaded": dt.date.today().isoformat()})
    return [out]
