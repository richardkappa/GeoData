"""Geology: BGS Geology 625k (DiGMapGB-625), bedrock (version 5) and superficial deposits (version 4).

The 1:625,000 map of the UK's rocks, the only BGS geology map that is free to use (Open Government Licence;
the finer 1:50,000 map needs a paid licence). Good for the regional picture, not for one street: boundaries
can be a kilometre or more out. Each polygon gets a simple rock type (``geol_class``) from BGS's rock
description, so maps and features can use about a dozen familiar types instead of 86 mixed descriptions.

Outputs (GeoParquet, EPSG:27700):
* ``bgs_geology/bedrock.parquet``: ``geol_class``, ``unit`` (the named rock unit), ``rock`` (BGS description),
  ``period`` (geological period, oldest to youngest), ``age_group`` (period of the oldest part, or
  era for Precambrian rocks), ``age_ma`` (age of the oldest part, millions of years)
* ``bgs_geology/superficial.parquet``: ``superficial_class``, ``deposit``, ``material``. Only where deposits are
  mapped (about half of Great Britain): elsewhere bedrock is at or near the surface.
* ``bgs_geology/faults.parquet``: fault lines (for the map)

Licence: OGL. Acknowledge "Contains British Geological Survey materials © UKRI".
"""
from __future__ import annotations

import logging
import zipfile

from .. import download as dl
from .. import io
from . import source

log = logging.getLogger(__name__)

URL = "https://www.bgs.ac.uk/download/bgs-geology-625k-gis-line-and-polygon-data-shapefile-format/?wpdmdl=119623"
DIR = "BGS_Geology_625k_Shapefile"

# Rock types, tested in order on the BGS rock description (RCS_D) and unit name (LEX_D).
# Slate isn't a 625k category: slate belts are mapped as Cambrian to Devonian mudstone (Wales, the Lake District,
# Cornwall) or as pelite (metamorphosed mudstone, Scotland), so those make up "Slate and slaty mudstone".
CLAY_UNITS = ("CLAY FORMATION", "CLAYS GROUP", "GAULT", "THAMES GROUP", "LAMBETH GROUP")
OLD = {"CAMBRIAN", "ORDOVICIAN", "SILURIAN", "DEVONIAN"}


def bedrock_class(rcs: str, lex: str, period: str) -> str:
    r, u = str(rcs or "").upper(), str(lex or "").upper()
    first = r.split(",")[0].split(" AND ")[0].split(" WITH ")[0].strip()
    if r.startswith("CHALK"):
        return "Chalk"
    if r.startswith("CLAY") or any(k in u for k in CLAY_UNITS):
        return "Clay"
    if (first in ("LIMESTONE", "DOLOMITISED LIMESTONE", "DOLOSTONE", "METALIMESTONE") or "OOLITE" in u):
        return "Limestone"
    if "COAL" in r and first == "MUDSTONE":
        return "Coal Measures"
    if first in ("PELITE", "GRAPHITIC PELITE", "SEMIPELITE") and "PSAMMITE" not in r:
        return "Slate and slaty mudstone"
    if first in ("MUDSTONE", "SILTSTONE"):
        return "Slate and slaty mudstone" if str(period).upper() in OLD else "Mudstone and siltstone"
    if first == "WACKE":
        return "Greywacke"
    if first in ("SAND", "GRAVEL"):
        return "Sand and gravel"
    if first in ("SANDSTONE", "CONGLOMERATE", "BRECCIA", "QUARTZ-ARENITE") or r.startswith("SEDIMENTARY ROCK CYCLES"):
        return "Sandstone"
    if any(k in r for k in ("LAVA", "TUFF", "PYROCLASTIC", "VOLCANICLASTIC")):
        return "Volcanic rocks"
    if any(k in r for k in ("GNEISS", "MIGMATITIC")):
        return "Gneiss"
    if any(k in r for k in ("PSAMMITE", "PELITE", "QUARTZITE", "SCHIST", "METASEDIMENTARY", "CALCSILICATE")):
        return "Schist and psammite"
    if any(k in r for k in ("FELSIC", "MAFIC", "SYENITIC", "ULTRAMAF", "DOLERITE", "ANORTHOSITE", "SERPENTINITE",
                            "IGNEOUS")):
        return "Granite and other intrusions"
    return "Other"


def superficial_class(lex: str, rock: str) -> str:
    u, r = str(lex or "").upper(), str(rock or "").upper()
    # the deposit's name first; its material only for deposits not named here
    for start, cls in (("TILL", "Till (boulder clay)"), ("PEAT", "Peat"), ("ALLUVIUM", "Alluvium"),
                       ("RIVER TERRACE", "River terrace deposits"), ("GLACIAL SAND", "Glacial sand and gravel"),
                       ("BLOWN SAND", "Blown sand"), ("LACUSTRINE", "Lake deposits"), ("CLAY-WITH-FLINTS", "Clay-with-flints")):
        if u.startswith(start):
            return cls
    if "MARINE" in u or "TIDAL" in u:
        return "Marine and tidal deposits"
    if "NOT MAPPED" in u:
        return "Not mapped"
    if r == "DIAMICTON":
        return "Till (boulder clay)"
    if r == "SAND AND GRAVEL":
        return "Glacial sand and gravel"
    return "Other deposits"


def _age_group(period, era, eon) -> str:
    """Period of the oldest part (Precambrian rocks have none: their era, or eon for the Archaean)."""
    for v in (period, era, eon):
        if isinstance(v, str) and v and v.upper() != "UNDIFF":
            return v.replace("PALAEOGENE", "PALEOGENE").title().replace("Paleogene", "Palaeogene")
    return "Unknown"


def _period(a, b) -> str:
    a, b = str(a or "").title(), str(b or "").title()
    return a if a == b or not b or b == "None" else f"{a} to {b}"


@source("bgs_geology", order=66, keys=["geometry"],
        description="BGS Geology 625k: bedrock and superficial deposits, with a simple rock type")
def bgs_geology(settings, params):
    import pyogrio
    outs = {k: settings.out("bgs_geology") / f"{k}.parquet" for k in ("bedrock", "superficial", "faults")}
    if all(io.is_fresh(p, settings.reprocess or settings.force) for p in outs.values()):
        return list(outs.values())
    raw = settings.raw("bgs_geology")
    f = dl.download(params.get("url", URL), raw / "bgs625k.zip", force=settings.force, timeout=max(settings.timeout, 900))
    if not (raw / DIR).exists():
        with zipfile.ZipFile(f) as z:
            z.extractall(raw)
    base = raw / DIR

    b = pyogrio.read_dataframe(base / "Bedrock" / "625k_V5_BEDROCK_Geology_Polygons.shp",
                               columns=["LEX_D", "RCS_D", "MAX_PERIOD", "MIN_PERIOD", "MAX_ERA", "MAX_EON", "MAX_TIME_Y"])
    b["geol_class"] = [bedrock_class(r, u, p) for r, u, p in zip(b["RCS_D"], b["LEX_D"], b["MAX_PERIOD"])]
    b["unit"] = b["LEX_D"].str.capitalize()
    b["rock"] = b["RCS_D"].str.capitalize()
    b["period"] = [_period(x, y) for x, y in zip(b["MAX_PERIOD"], b["MIN_PERIOD"])]
    b["period"] = b["period"].where(b["MAX_PERIOD"].notna(), b["MAX_ERA"].fillna(b["MAX_EON"]).str.title())
    b["age_group"] = [_age_group(p, e, n) for p, e, n in zip(b["MAX_PERIOD"], b["MAX_ERA"], b["MAX_EON"])]
    b["age_ma"] = (b["MAX_TIME_Y"].astype("float64") / 1e6).round(1).where(lambda v: v > 0)
    b = b[["geol_class", "unit", "rock", "period", "age_group", "age_ma", "geometry"]].set_crs(27700, allow_override=True)
    area = b.area.groupby(b["geol_class"]).sum().sort_values(ascending=False) / 1e6
    log.info("bgs_geology: bedrock %s polygons; km² by type: %s", f"{len(b):,}",
             ", ".join(f"{k} {v:,.0f}" for k, v in area.items()))
    io.write_gdf(b, outs["bedrock"])

    s = pyogrio.read_dataframe(base / "Superficial" / "UK_625k_SUPERFICIAL_Geology_Polygons.shp",
                               columns=["LEX_D", "ROCK_D"])
    s["superficial_class"] = [superficial_class(u, r) for u, r in zip(s["LEX_D"], s["ROCK_D"])]
    s["deposit"] = s["LEX_D"].str.capitalize()
    s["material"] = s["ROCK_D"].str.capitalize()
    s = s[["superficial_class", "deposit", "material", "geometry"]].set_crs(27700, allow_override=True)
    io.write_gdf(s, outs["superficial"])

    fl = pyogrio.read_dataframe(base / "Bedrock" / "625k_V5_FAULT_Geology_Lines.shp", columns=[])
    io.write_gdf(fl.set_crs(27700, allow_override=True), outs["faults"])
    return list(outs.values())
