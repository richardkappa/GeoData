"""GEOLYTIX Retail Points: every UK supermarket and grocery store, with brand and size.

One zip from Google Drive holds the latest release as CSV. Great Britain only:
Northern Ireland and Channel Islands / Isle of Man stores are dropped, since
the other point layers are in British National Grid.

``brand`` groups retailers into the main brands (all Co-op societies become
"Co-op") plus "Other". ``size_band`` is the GEOLYTIX letter: A < 280 m²
(convenience), B 280-1,400 m², C 1,400-2,800 m², D 2,800 m²+ (hypermarket).
Addresses are dropped; postcode is kept for matching only.
"""
from __future__ import annotations

import logging
import re
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .. import download as dl
from .. import io
from ..postcode import add_postcode_ns
from . import source

log = logging.getLogger(__name__)

URL = "https://drive.usercontent.google.com/download?id=1B8M7m86rQg2sx2TsHhFa2d-x-dZ1DbSy&export=download&confirm=t"
CSV_RE = re.compile(r"geolytix_(?:uk_)?retailpoints_v(\d+)_(\d{6})\.csv$", re.I)
KEEP = ["id", "retailer", "fascia", "store_name", "town", "postcode", "bng_e", "bng_n", "size_band", "open_date",
        "county"]
NI_COUNTIES = {"antrim", "armagh", "belfast", "down", "fermanagh", "londonderry", "tyrone"}
BRANDS = {"Tesco": "Tesco", "Sainsburys": "Sainsbury's", "Asda": "Asda", "Morrisons": "Morrisons",
          "Aldi": "Aldi", "Lidl": "Lidl", "Waitrose": "Waitrose", "Marks and Spencer": "M&S", "Iceland": "Iceland",
          "Booths": "Booths"}
# GEOLYTIX size band labels start with these sizes in ft²
BANDS = [("< 3,013", "A", "under 280 m2"), ("3,013 <", "B", "280 to 1,400 m2"),
         ("15,069 <", "C", "1,400 to 2,800 m2"), ("30,138", "D", "2,800 m2 and over")]


def _band(label: str | None) -> tuple[str | None, str | None]:
    for start, letter, m2 in BANDS:
        if label and label.strip().startswith(start):
            return letter, m2
    return None, None


@source("geolytix", order=63, keys=["postcode_ns", "id", "easting/northing"],
        licence="GEOLYTIX Open Data Licence",
        description="GEOLYTIX Retail Points: supermarkets and grocery stores with brand and size band (GB)")
def geolytix(settings, params):
    out = settings.out("geolytix") / "retail_points.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    z = dl.download(params.get("url") or URL, settings.raw("geolytix") / "retail_points.zip",
                    force=settings.force, timeout=settings.timeout)
    with zipfile.ZipFile(z) as zf:
        csvs = [(int(m[1]), m[2], n) for n in zf.namelist() if (m := CSV_RE.search(n.rsplit("/", 1)[-1]))]
    if not csvs:
        raise RuntimeError("geolytix: no geolytix_retailpoints_v*_*.csv in the zip")
    version, month, member = max(csvs)
    log.info("geolytix: %s (v%d, %s)", member, version, month)
    t = io.read_csv_from_zip(z, member, strings=True, encoding="utf-8-sig")
    t = t.select(KEEP)

    pcode = pc.fill_null(t["postcode"], "").to_pylist()
    e = io.to_numeric(t, ["bng_e", "bng_n"], pa.float64())
    x = e["bng_e"].to_numpy(zero_copy_only=False)
    y = e["bng_n"].to_numpy(zero_copy_only=False)
    county = pc.fill_null(t["county"], "").to_pylist()
    # not GB: NI / Channel Islands / Isle of Man postcodes, and NI stores with no postcode (by county)
    gb = np.array([not re.match(r"^(BT|GY|JE|IM)\d", p.upper()) and c.strip().lower() not in NI_COUNTIES
                   for p, c in zip(pcode, county)])
    ok = gb & np.isfinite(x) & np.isfinite(y) & (x > 0) & (x < 700000) & (y > 0) & (y < 1250000)
    log.info("geolytix: %d stores, %d kept (GB), %d dropped", len(ok), ok.sum(), (~ok).sum())
    t, x, y = t.filter(pa.array(ok)), x[ok], y[ok]

    retailer = t["retailer"].to_pylist()
    brand = [BRANDS.get(r) or ("Co-op" if "co-operative" in r.lower() else "Other") for r in retailer]
    bands = [_band(s) for s in t["size_band"].to_pylist()]
    # open_date is YYYYMMDD with 99 for an unknown day or month: those become the 1st / January
    od = []
    for s in t["open_date"].to_pylist():
        s = (s or "").split(".")[0]
        if len(s) == 8 and s[:4].isdigit():
            mm, dd = (s[4:6] if s[4:6] != "99" else "01"), (s[6:8] if s[6:8] != "99" else "01")
            od.append(f"{s[:4]}-{mm}-{dd}")
        else:
            od.append(None)
    open_date = pc.cast(pc.strptime(pa.array(od, pa.string()), "%Y-%m-%d", "s", error_is_null=True), pa.date32())

    res = pa.table({
        "id": pc.cast(t["id"], pa.int64()),
        "brand": pc.dictionary_encode(pa.array(brand, pa.string())),
        "retailer": pc.dictionary_encode(t["retailer"]),
        "fascia": pc.dictionary_encode(t["fascia"]),
        "store_name": t["store_name"],
        "town": t["town"],
        "postcode": t["postcode"],
        "size_band": pc.dictionary_encode(pa.array([b[0] for b in bands], pa.string())),
        "size_band_m2": pc.dictionary_encode(pa.array([b[1] for b in bands], pa.string())),
        "open_date": open_date,
        "easting": pa.array(x, pa.float64()),
        "northing": pa.array(y, pa.float64()),
    })
    res = add_postcode_ns(res, "postcode", validate=True)
    io.write_table(res, out, meta={"release": f"v{version}_{month}", "file": member})
    return [out]
