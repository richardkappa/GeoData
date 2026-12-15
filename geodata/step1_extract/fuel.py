"""Petrol stations: the government's Fuel Finder service (DESNZ, statutory open data since 2026).

Every UK forecourt with its brand, location, amenities and current prices, which retailers must report within
30 minutes of a change (Motor Fuel Price (Open Data) Regulations 2025). The CSV (updated twice a day) comes from
https://www.developer.fuel-finder.service.gov.uk/fuel-finder/access-latest-fuelprices ("Download the CSV file").
Its link is made in the browser and expires, so save the file into ``data/1_raw/fuel_finder/``; the newest CSV
there is used.

Output ``fuel_finder/forecourts.parquet``: ``id``, ``name``, ``brand``, ``postcode``, ``motorway`` / ``supermarket``
/ ``open`` (Y/N), ``e10_p`` / ``e5_p`` / ``diesel_p`` (pence a litre; null when not sold, under 100p, or over 200p for E10 / 230p for E5 and diesel: likely typos),
``has_e10`` / ``has_diesel`` (Y/N), ``e10_p_sq`` (E10 price squared, for spreads), ``lpg`` / ``car_wash`` / ``toilets`` / ``open_24h`` (Y/N), ``updated``,
``lat`` / ``lon``, ``easting`` / ``northing`` (BNG).

Licence: Open Government Licence v3.0.
"""
from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd
import pyarrow as pa

from .. import io
from . import source

log = logging.getLogger(__name__)

PAGE = "https://www.developer.fuel-finder.service.gov.uk/fuel-finder/access-latest-fuelprices"
F = "forecourts."
PRICES = {"e10_p": "E10", "e5_p": "E5", "diesel_p": "B7S"}   # B7S: standard diesel
TOP = {"e10_p": 200, "e5_p": 230, "diesel_p": 230}            # pence; dearer prices are dropped as likely typos
AMENITIES = {"lpg": "amenities.fuel_and_energy_services.lpg_pumps", "car_wash": "amenities.vehicle_services.car_wash",
             "toilets": "amenities.customer_toilets", "open_24h": "amenities.twenty_four_hour_fuel"}


def _yn(s: pd.Series) -> pd.Series:
    return np.where(s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"]), "Y", "N")


@source("fuel_finder", order=71, keys=["id", "easting/northing"],
        description="Fuel Finder: every UK petrol station with brand, amenities and current prices")
def fuel_finder(settings, params):
    out = settings.out("fuel_finder") / "forecourts.parquet"
    raw_dir = settings.raw("fuel_finder")
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(raw_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"fuel_finder: save the Fuel Finder CSV from {PAGE} into {raw_dir}")
    raw = files[-1]
    if io.is_fresh(out, settings.reprocess or settings.force) and out.stat().st_mtime >= raw.stat().st_mtime:
        return [out]
    d = pd.read_csv(raw, dtype=str, keep_default_na=False)
    col = lambda c: d[F + c] if F + c in d else pd.Series("", index=d.index)
    num = lambda c: pd.to_numeric(col(c).str.strip(), errors="coerce")
    t = pd.DataFrame({"id": col("node_id").str.strip(), "name": col("trading_name").str.strip().str.title(),
                      "brand": col("brand_name").str.strip().str.upper(),
                      "postcode": col("location.postcode").str.strip().str.upper(),
                      "motorway": _yn(col("is_motorway_service_station")),
                      "supermarket": _yn(col("is_supermarket_service_station")),
                      "open": np.where((_yn(col("temporary_closure")) == "Y") | (_yn(col("permanent_closure")) == "Y"),
                                       "N", "Y"),
                      "lat": num("location.latitude"), "lon": num("location.longitude"),
                      "updated": col("forecourt_update_timestamp").str[:19]})
    for k, f in PRICES.items():
        p = num(f"fuel_price.{f}")
        p = np.where(p < 10, p * 100, np.where(p > 1000, p / 10, p))     # pounds or tenths of a penny -> pence
        t[k] = np.where((p >= 100) & (p <= TOP[k]), np.round(p, 1), np.nan)
    t["has_e10"] = np.where(t["e10_p"].notna(), "Y", "N")
    t["e10_p_sq"] = t["e10_p"] ** 2      # for the spread of prices over an area (sum of squares)
    t["has_diesel"] = np.where(t["diesel_p"].notna(), "Y", "N")
    for k, c in AMENITIES.items():
        t[k] = _yn(col(c))
    t = t[t["lat"].between(49, 61) & t["lon"].between(-9, 2.5)].drop_duplicates("id")
    e, n = io.bng_from_lonlat(t["lon"].to_numpy(), t["lat"].to_numpy())
    t["easting"], t["northing"] = np.round(e, 1), np.round(n, 1)
    log.info("fuel_finder: %s forecourts (%s open, %s supermarket, %s motorway); median E10 %.1fp, diesel %.1fp",
             f"{len(t):,}", f"{(t['open'] == 'Y').sum():,}", f"{(t['supermarket'] == 'Y').sum():,}",
             f"{(t['motorway'] == 'Y').sum():,}", t["e10_p"].median(), t["diesel_p"].median())
    io.write_table(pa.Table.from_pandas(t, preserve_index=False), out,
                   meta={"source": PAGE, "file": raw.name, "extracted": dt.date.today().isoformat()})
    return [out]
