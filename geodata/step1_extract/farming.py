"""Farming: what is grown where (CROME, England) and the June farm surveys of the four nations.

``crome``: the Rural Payments Agency's Crop Map of England. About 32 million hexagons of 0.42 ha each, every one
classed as a crop, grassland, woodland, water or other land from satellite images (Sentinel-1 and -2) by a random
forest model checked against field visits. Downloaded county by county from the Defra Data Services Platform WFS
as CSV without the geometry: the hexagon's id holds its centre (``RPA`` + 6-digit easting + 6-digit northing), so
the shapes are not needed. Its 90-odd land use codes are grouped into crops (wheat = winter + spring wheat ...).

Outputs (``crome/``):
* ``crome_hex.parquet``: one row per hexagon: ``easting``, ``northing`` (centre), ``lucode``, ``crop`` (group),
  ``prob`` (the model's confidence), ``area_m2`` (each hexagon's area)
* ``crome_1km.parquet``: one row per 1 km national grid square: ``easting``, ``northing`` (centre), ``hexes``,
  ``pct_<group>`` (% of the square's mapped land), ``main_crop`` (the crop grown on most of it), ``farmed_pct``,
  ``arable_pct``, ``grassland_pct``

``june_survey``: farm statistics by council from the June surveys: Defra (England), the Scottish Government's June
Agricultural Census, DAERA's Agricultural Census (Northern Ireland), and the Welsh Government's agricultural small
area statistics (summed to councils; the latest year with every item is 2019). Output
``june_survey/farm_la.parquet``: one row per local authority district (``lad26cd``) with the counts and areas,
plus ten rates (``farm_*``) worked out on a common footing for all four nations.

All Open Government Licence. CROME: "© Rural Payments Agency copyright and/or database right 2025".
"""
from __future__ import annotations

import logging
import re
import time
import urllib.parse

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .. import download as dl
from .. import io
from . import source

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- CROME
WFS = "https://environment.data.gov.uk/spatialdata/crop-map-of-england-{year}/wfs"
PAGE = 300_000           # WFS page size (the server's limit)
HEX_M2 = 4157.0          # every CROME hexagon has the same area (measured on the 2025 map)

# land use code -> group. Crops first; the groups after them are the other land covers.
GROUPS = {
    "wheat": ["AC66", "AC32"],
    "barley": ["AC63", "AC01"],
    "oats": ["AC65", "AC19"],
    "oilseed_rape": ["AC67", "AC36"],
    "maize": ["AC17"],
    "field_beans": ["LG20", "LG03"],
    "peas": ["LG21", "LG07", "LG04"],
    "potatoes": ["AC44"],
    "sugar_beet": ["AC03"],
    "linseed": ["AC16", "AC64"],
    "rye": ["AC68", "AC24"],
    "triticale": ["AC69", "AC30"],
    "vegetables": ["AC07", "AC08", "AC09", "AC15", "AC20", "AC22", "AC23", "AC26", "AC27", "AC34", "AC35", "AC41",
                   "AC45", "AC50", "AC52", "AC54", "AC70"],
    "clover_lucerne": ["LG11", "LG13", "LG14"],
    "other_crops": [],    # every other AC / LG code, and short rotation coppice
    "cover_crop": ["CA02"],
    "fallow": ["FA01"],
    "temporary_grass": ["TG01"],
    "grass": ["PG01"],
    "heath": ["HE02"],
    "orchards_nursery": ["TC01", "NU01"],
    "woodland": ["WO12"],
    "water": ["WA00"],
    "non_agricultural": ["NA01"],
    "unknown": ["AC00"],
}
CROPS = list(GROUPS)[:list(GROUPS).index("other_crops") + 1]          # the groups that are crops
RANKED = [g for g in CROPS if g != "other_crops"]                       # crops a "top 10" can be picked from
ARABLE = CROPS + ["cover_crop", "fallow"]
GRASSLAND = ["grass", "temporary_grass"]
FARMED = ARABLE + GRASSLAND + ["orchards_nursery"]
LABELS = {"wheat": "Wheat", "barley": "Barley", "oats": "Oats", "oilseed_rape": "Oilseed rape", "maize": "Maize",
          "field_beans": "Field beans", "peas": "Peas", "potatoes": "Potatoes", "sugar_beet": "Sugar beet",
          "linseed": "Linseed", "rye": "Rye", "triticale": "Triticale", "vegetables": "Vegetables and strawberries",
          "clover_lucerne": "Clover, lucerne and sainfoin", "other_crops": "Other crops", "cover_crop": "Cover crops",
          "fallow": "Fallow", "temporary_grass": "Temporary grass (leys)", "grass": "Permanent grass",
          "heath": "Heath and bracken", "orchards_nursery": "Orchards, nurseries and lone trees",
          "woodland": "Trees, scrub and hedges", "water": "Water", "non_agricultural": "Bare or built land",
          "unknown": "Unknown or mixed"}


def crop_group(lucode: str) -> str:
    for g, codes in GROUPS.items():
        if lucode in codes:
            return g
    return "other_crops" if lucode[:2] in ("AC", "LG", "SR") else "unknown"


def _layers(year: int) -> list[str]:
    xml = dl.get_text(WFS.format(year=year), params={"service": "WFS", "request": "GetCapabilities", "version": "2.0.0"})
    names = re.findall(r"<Name>([^<]*Crop_Map_of_England_\d{4}_[^<]+)</Name>", xml)
    return sorted(set(names))


@source("crome", order=59, keys=["easting/northing (hexagon centre, 1 km grid)"],
        description="RPA Crop Map of England (CROME): crop of every 0.42 ha hexagon, and crop shares per 1 km square")
def crome(settings, params):
    import pandas as pd
    year = int(params.get("year", 2025))
    out_dir = settings.out("crome")
    hex_out, km_out = out_dir / "crome_hex.parquet", out_dir / "crome_1km.parquet"
    if io.is_fresh(hex_out, settings.reprocess or settings.force) and km_out.exists():
        return [hex_out, km_out]
    raw = settings.raw("crome") / str(year)
    raw.mkdir(parents=True, exist_ok=True)
    layers = _layers(year)
    if params.get("counties"):
        layers = [l for l in layers if any(l.endswith("_" + c) for c in params["counties"])]
    if not layers:
        raise RuntimeError(f"crome: no county layers in the {year} WFS")
    log.info("crome %d: %d county layers", year, len(layers))
    codes = sorted({c for cs in GROUPS.values() for c in cs})
    parts = []
    t0 = time.perf_counter()
    for i, layer in enumerate(layers, 1):
        county = layer.rsplit("_", 1)[-1]
        base = {"service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": layer}
        hits = dl.get_text(WFS.format(year=year), params={**base, "resultType": "hits"})
        n = int(re.search(r'numberMatched="(\d+)"', hits).group(1))
        tables = []
        for k, start in enumerate(range(0, n, PAGE)):   # the server returns at most 300,000 features a request
            q = urllib.parse.urlencode({**base, "propertyName": "cromeid,lucode,prob", "outputFormat": "text/csv",
                                        "count": PAGE, "startIndex": start})
            f = dl.download(f"{WFS.format(year=year)}?{q}", raw / f"{county}_{k:02d}.csv", force=settings.force,
                            timeout=max(settings.timeout, 1800))
            tables.append(pacsv.read_csv(f, convert_options=pacsv.ConvertOptions(
                include_columns=["cromeid", "lucode", "prob"],
                column_types={"cromeid": pa.string(), "lucode": pa.string(), "prob": pa.float32()})))
        t = pa.concat_tables(tables)
        if t.num_rows < n:
            raise RuntimeError(f"crome: {county} has {t.num_rows:,} of {n:,} hexagons - delete its files in {raw} and rerun")
        # cromeid = "RPA" + easting + northing. Usually 6 + 6 digits, but not zero-padded in the far west
        # (Scilly: RPA862738589 = 86273, 8589). No English easting starts with 8 or 9 at 6 digits.
        digits = t["cromeid"].to_pandas().str[3:]
        w = digits.str[0].isin(["8", "9"]).map({True: 5, False: 6}).to_numpy()
        e5, e6 = pd.to_numeric(digits.str[:5]), pd.to_numeric(digits.str[:6])
        n5, n6 = pd.to_numeric(digits.str[5:]), pd.to_numeric(digits.str[6:])
        d = pd.DataFrame({"easting": np.where(w == 5, e5, e6).astype("int32"),
                          "northing": np.where(w == 5, n5, n6).astype("int32"),
                          "lucode": t["lucode"].to_pandas().astype("category"),
                          "prob": t["prob"].to_numpy(zero_copy_only=False)})
        parts.append(d)
        log.info("crome: %2d/%d %-28s %10s hexagons (%.0fs)", i, len(layers), county, f"{len(d):,}", time.perf_counter() - t0)
    d = pd.concat(parts, ignore_index=True)
    del parts
    n0 = len(d)
    d = d.drop_duplicates(["easting", "northing"])         # a few hexagons on county boundaries come twice
    lut = {c: crop_group(c) for c in d["lucode"].astype(str).unique()}
    unknown = sorted(c for c in lut if c not in codes and c[:2] not in ("AC", "LG", "SR"))
    if unknown:
        log.warning("crome: land use codes not in the lookup (grouped by prefix): %s", unknown)
    d["crop"] = d["lucode"].astype(str).map(lut).astype(pd.CategoricalDtype(list(GROUPS)))
    d["lucode"] = d["lucode"].astype(str).astype("category")
    d["area_m2"] = np.float32(HEX_M2)
    log.info("crome: %s hexagons (%s duplicates dropped), %.0f km² mapped", f"{len(d):,}", f"{n0 - len(d):,}",
             len(d) * HEX_M2 / 1e6)
    io.write_table(pa.Table.from_pandas(d, preserve_index=False), hex_out,
                   meta={"source": "RPA Crop Map of England", "year": year, "hex_m2": HEX_M2})

    # crop shares per 1 km square
    cell = (d["easting"] // 1000).astype("int64") * 10_000 + (d["northing"] // 1000).astype("int64")
    tab = pd.crosstab(cell, d["crop"]).reindex(columns=list(GROUPS), fill_value=0)
    n = tab.sum(axis=1)
    km = pd.DataFrame({"easting": (tab.index // 10_000) * 1000 + 500, "northing": (tab.index % 10_000) * 1000 + 500,
                       "hexes": n.to_numpy()})
    pct = tab.div(n, axis=0) * 100
    for g in GROUPS:
        km[f"pct_{g}"] = pct[g].round(1).to_numpy("float32")
    km["farmed_pct"] = pct[FARMED].sum(axis=1).round(1).to_numpy("float32")
    km["arable_pct"] = pct[ARABLE].sum(axis=1).round(1).to_numpy("float32")
    km["grassland_pct"] = pct[GRASSLAND].sum(axis=1).round(1).to_numpy("float32")
    main = tab[RANKED].idxmax(axis=1).astype(str)
    main[tab[RANKED].max(axis=1) == 0] = ""
    km["main_crop"] = main.to_numpy()
    io.write_table(pa.Table.from_pandas(km.reset_index(drop=True), preserve_index=False), km_out,
                   meta={"source": "RPA Crop Map of England", "year": year})
    area = d["crop"].value_counts() * HEX_M2 / 1e6
    log.info("crome: crop areas (km²): %s", ", ".join(f"{g} {area[g]:,.0f}" for g in RANKED))
    return [hex_out, km_out]


# --------------------------------------------------------------------------- June surveys
def _norm(s) -> str:
    s = str(s).lower().replace("&", "and").replace("st.", "st").replace(", city of", "").replace(", county of", "")
    s = re.sub(r"\[.*?\]|\(.*?\)", "", s)
    s = s.replace("city of edinburgh", "edinburgh").replace("na h-eileanan siar", "na h-eileanan siar")
    s = s.replace("rhondda cynon taff", "rhondda cynon taf").replace("vale of glamorgan", "the vale of glamorgan")
    return re.sub(r"[^a-z]", "", s)


def _num(v):
    """Survey cells: '#', 'c', '[s]', 'X' mark suppressed values (blank here)."""
    import pandas as pd
    return pd.to_numeric(pd.Series(v).astype(str).str.replace(",", "").str.strip(), errors="coerce").to_numpy()


def _table_below(sheet, title_regex: str, first_col: str):
    """The block of rows under the header row whose first cell is first_col, after the title matching title_regex."""
    import pandas as pd
    col0 = sheet[0].fillna("").map(str)
    start = next(i for i, v in enumerate(col0) if re.search(title_regex, v))
    hdr = next(i for i in range(start, len(sheet)) if col0.iloc[i].strip() == first_col)
    rows = []
    for i in range(hdr + 1, len(sheet)):
        v = sheet.iloc[i, 0]
        if pd.isna(v) or str(v).strip().lower() in ("total", "") or str(v).startswith("["):
            break
        rows.append(i)
    t = sheet.iloc[rows].copy()
    t.columns = [str(c).strip() for c in sheet.iloc[hdr]]
    return t


def _england(path, sheet):
    import pandas as pd
    s = pd.read_excel(path, sheet_name=str(sheet), header=None, engine="odf")
    hdr = next(i for i in range(10) if str(s.iloc[i, 0]).startswith("Local Authority"))
    t = s.iloc[hdr + 1:].copy()
    t.columns = [re.sub(r"\(\d\)", "", str(c)).strip() for c in s.iloc[hdr]]
    t = t[t["Local Authority"].notna()]
    t = t[~t["Local Authority"].astype(str).str.contains(r"Data notes|^\(\d")]
    col = lambda pat: next(c for c in t.columns if re.match(pat, c, re.I))
    out = pd.DataFrame({
        "name": t["Local Authority"].astype(str).str.strip(),
        "holdings": _num(t[col("Number of holdings")]),
        "farmed_ha": _num(t[col("Total (farmed )?area")]),
        "cereals_ha": _num(t[col("Cereals")]),
        "crops_ha": np.nansum([_num(t[col("Cereals")]), _num(t[col("Arable crops")]), _num(t[col("Fruit and veg")])], axis=0),
        "grassland_ha": _num(t[col("Grassland")]),
        "cattle": _num(t[col("Cattle")]), "sheep": _num(t[col("Sheep")]),
        "pigs": _num(t[col("Pigs")]), "poultry": _num(t[col("Poultry")])})
    # crops: blank when cereals were suppressed (the sum would be too low)
    out.loc[np.isnan(out["cereals_ha"]), "crops_ha"] = np.nan
    return out


def _scotland(path, year):
    import pandas as pd
    x = pd.read_excel(path, sheet_name=None, header=None)
    contents = x["Contents"]
    tabs = {re.sub(r"\D", "", str(n)): str(t) for n, t in contents.iloc[:, :2].values.tolist() if str(n).startswith("Table")}
    num = next(k for k, t in tabs.items() if "Area of crops" in t and str(year) in t)
    hol = next(k for k, t in tabs.items() if "Number of holdings" in t and str(year) in t)

    def block(k):
        s = x[f"Table_{k}"]
        hdr = next(i for i in range(12) if str(s.iloc[i, 0]).strip() == "Local authority")
        t = s.iloc[hdr + 1:].copy()
        t.columns = [str(c) for c in s.iloc[hdr]]
        return t[t["Local authority"].notna() & ~t["Local authority"].astype(str).str.startswith("All")]
    a, h = block(num), block(hol)
    c = lambda t, pat: _num(t[next(cc for cc in t.columns if re.match(pat, cc, re.I))])
    land = ["Total crops", "Fallow land - 5th", "Rotational grassland", "Permanent grassland", "Rough grazing",
            "Woodland", "Other land"]
    grass = ["Rotational grassland", "Permanent grassland", "Rough grazing"]
    out = pd.DataFrame({
        "name": a["Local authority"].astype(str).str.strip(),
        "holdings": c(h, "Total number of holdings"),
        "farmed_ha": np.sum([c(a, p) for p in land], axis=0),
        "cereals_ha": np.nan,
        "crops_ha": c(a, "Total crops"),
        "grassland_ha": np.sum([c(a, p) for p in grass], axis=0),
        "cattle": c(a, "Total cattle"), "sheep": c(a, "Total sheep"),
        "pigs": c(a, "Total pigs"), "poultry": c(a, "Total poultry")})
    return out


def _northern_ireland(path):
    import pandas as pd
    x = pd.read_excel(path, sheet_name=None, header=None, engine="odf")
    sheet = lambda pre: x[next(k for k in x if k.startswith(pre))]
    farms = _table_below(sheet("Table_6_1"), r"6\.1b", "District Council")
    land = _table_below(sheet("Table_6_5"), r"6\.5b", "District Council")
    stock = _table_below(sheet("Table_6_6"), r"6\.6b", "District Council")
    nm = lambda t: t["District Council"].astype(str).str.replace(r"\s*\[.*\]", "", regex=True).str.strip()
    land.index, stock.index, farms.index = nm(land), nm(stock), nm(farms)
    stock, farms = stock.reindex(land.index), farms.reindex(land.index)
    out = pd.DataFrame({
        "name": land.index.to_numpy(),
        "holdings": _num(farms["Total"]),
        "farmed_ha": _num(land["Total"]),
        "cereals_ha": _num(land["Cereals"]),
        "crops_ha": _num(land["Total Crops"]),
        "grassland_ha": np.nansum([_num(land["Grass"]), _num(land["Rough Grazing"])], axis=0),
        "cattle": _num(stock["Total Cattle"]), "sheep": _num(stock["Total Sheep"]),
        "pigs": _num(stock["Total Pigs"]), "poultry": _num(stock["Total Poultry"])})
    return out


WALES_LA = {"ISLE": "Isle of Anglesey", "GWYN": "Gwynedd", "CONW": "Conwy", "DENB": "Denbighshire",
            "FLIN": "Flintshire", "WREX": "Wrexham", "POWY": "Powys", "CERE": "Ceredigion", "PEMB": "Pembrokeshire",
            "CARM": "Carmarthenshire", "SWAN": "Swansea", "NEAT": "Neath Port Talbot", "BRID": "Bridgend",
            "VALE": "Vale of Glamorgan", "CARD": "Cardiff", "RHON": "Rhondda Cynon Taf", "MERT": "Merthyr Tydfil",
            "CAER": "Caerphilly", "BLAE": "Blaenau Gwent", "TORF": "Torfaen", "MONM": "Monmouthshire", "NEWP": "Newport"}


def _wales(path, year):
    """Agricultural small areas summed to councils. Values suppressed in a small area are missing from its
    council's sum (pigs and poultry most: about half of Welsh poultry is in suppressed areas)."""
    import pandas as pd
    s = pd.read_excel(path, sheet_name="SmallAreas", header=None, engine="odf")
    hdr = next(i for i in range(15) if str(s.iloc[i, 0]) == "Year")
    t = s.iloc[hdr + 1:].copy()
    t.columns = [str(c) for c in s.iloc[hdr]]
    t = t[(pd.to_numeric(t["Year"], errors="coerce") == year)]
    t = t[t["Name"].fillna("").map(str).str.match(r"^[A-Z]{4}\d")]                 # small areas, e.g. MONM04
    t["la"] = t["Name"].astype(str).str[:4]
    cols = {"holdings": "Active farms", "farmed_ha": "Area farmed", "crops_ha": "Crops & horticulture",
            "grassland_ha": "Grassland", "cattle": "Total cattle (CTS)", "sheep": "Total sheep", "pigs": "Pigs",
            "poultry": "Poultry"}
    for k, c in cols.items():
        t[k] = _num(t[c])
    t["cereals_ha"] = np.nansum([_num(t[c]) for c in ("Barley", "Wheat", "Other cereals")], axis=0)
    g = t.groupby("la")[list(cols) + ["cereals_ha"]].sum(min_count=1).reset_index()
    g["name"] = g["la"].map(WALES_LA)
    return g.drop(columns="la")


RATES = {   # name: (numerator, denominator, scale, description)
    "farm_farmed_land_pct": ("farmed_ha", "land_ha", 100, "share of the council's land that is on farm holdings (%)"),
    "farm_grassland_pct": ("grassland_ha", "farmed_ha", 100, "grassland (including rough grazing) as a share of farmed land (%)"),
    "farm_crops_pct": ("crops_ha", "farmed_ha", 100, "crops (arable and horticulture) as a share of farmed land (%)"),
    "farm_cereals_pct": ("cereals_ha", "farmed_ha", 100, "cereals as a share of farmed land (%; not Scotland)"),
    "farm_cattle_per_km2": ("cattle", "land_ha", 100, "cattle and calves per km² of land"),
    "farm_sheep_per_km2": ("sheep", "land_ha", 100, "sheep and lambs per km² of land"),
    "farm_pigs_per_km2": ("pigs", "land_ha", 100, "pigs per km² of land"),
    "farm_poultry_per_km2": ("poultry", "land_ha", 100, "poultry per km² of land"),
    "farm_holdings_per_100km2": ("holdings", "land_ha", 10000, "farm holdings per 100 km² of land"),
    "farm_sheep_per_cow": ("sheep", "cattle", 1, "sheep per head of cattle"),
}


@source("june_survey", order=59, keys=["lad26cd"],
        description="June farm surveys (Defra, Scotland, Northern Ireland, Wales): crops, grassland and livestock by council")
def june_survey(settings, params):
    import pandas as pd
    out = settings.out("june_survey") / "farm_la.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    raw = settings.raw("june_survey")
    parts = []
    for nation, spec in (params.get("files") or {}).items():
        url = spec["url"]
        f = dl.download(url, raw / spec.get("file", urllib.parse.unquote(url.rsplit("/", 1)[-1]).split(":")[-1]),
                        force=settings.force)
        year = int(spec["year"])
        t = {"england": lambda: _england(f, year), "scotland": lambda: _scotland(f, year),
             "northern_ireland": lambda: _northern_ireland(f), "wales": lambda: _wales(f, year)}[nation]()
        t["nation"], t["year"] = nation.replace("_", " ").title(), year
        parts.append(t)
        log.info("june_survey: %s %d - %d areas", nation, year, len(t))
    d = pd.concat(parts, ignore_index=True)
    lad = pq.read_table(settings.out_dir / "ons_boundaries" / "lad.parquet").to_pandas()
    import geopandas as gpd
    lad = gpd.GeoDataFrame(lad, geometry=gpd.GeoSeries.from_wkb(lad["geometry"]) if lad["geometry"].dtype == object
                           and isinstance(lad["geometry"].iloc[0], bytes) else lad["geometry"], crs=27700)
    lad["land_ha"] = lad.area / 1e4
    key = {_norm(n): (c, a) for c, n, a in zip(lad["lad26cd"], lad["lad26nm"], lad["land_ha"])}
    d["key"] = d["name"].map(_norm)
    d["lad26cd"] = d["key"].map(lambda k: key.get(k, (None, None))[0])
    d["land_ha"] = d["key"].map(lambda k: key.get(k, (None, np.nan))[1])
    miss = d[d["lad26cd"].isna()]
    # England's sheet also has region and country rows: those don't match a council and are dropped
    regions = {"northeast", "northwest", "yorkshireandthehumber", "eastmidlands", "westmidlands", "east",
               "southeastandlondon", "southwest", "england"}
    unmatched = sorted(set(miss["name"]) - {n for n in miss["name"] if _norm(n) in regions})
    if unmatched:
        log.warning("june_survey: no council matches %s", unmatched)
    d = d[d["lad26cd"].notna()].drop(columns="key")
    for name, (num, den, scale, _) in RATES.items():
        v = scale * d[num].astype("float64") / d[den].astype("float64").where(lambda x: x > 0)
        d[name] = v.round(2)
    covered = set(d["lad26cd"])
    missing = sorted(set(lad["lad26cd"]) - covered)
    log.info("june_survey: %d councils (%s); without data: %s", len(d),
             ", ".join(f"{k} {v}" for k, v in d["nation"].value_counts().items()), missing or "none")
    io.write_table(pa.Table.from_pandas(d.reset_index(drop=True), preserve_index=False), out)
    return [out]
