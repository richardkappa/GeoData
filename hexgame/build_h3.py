"""Aggregate the slim postcode table to H3 cells: one small JSON per statistic.

Postcodes are weighted by their share of their output area's residents (Census 2021),
so each cell's value reflects where people live. Census counts are summed
(numerator / denominator) rather than averaged. Cells with few residents are masked.
"""
import json, math, os, sys
import numpy as np, pandas as pd, h3

src, out_dir = sys.argv[1], sys.argv[2]
RES = int(sys.argv[3]) if len(sys.argv) > 3 else 6
MIN_POP = int(sys.argv[4]) if len(sys.argv) > 4 else 500

df = pd.read_parquet(src)
extra = src.replace("postcodes_slim", "postcodes_extra")
if extra != src and os.path.exists(extra):   # same rows, same order (see extract_extra.py)
    ex = pd.read_parquet(extra)
    assert len(ex) == len(df), "extra extract does not match the slim one"
    df = pd.concat([df.reset_index(drop=True), ex.reset_index(drop=True)], axis=1)
# Game footprint: England and Wales (Richard, 10 Dec), where the Census stats exist.
extra2 = src.replace("postcodes_slim", "postcodes_extra2")   # green belt, parks, trees, solar (extract_new.py)
if extra2 != src and os.path.exists(extra2):
    ex2 = pd.read_parquet(extra2)
    assert len(ex2) == len(df), "extra2 extract does not match the slim one"
    df = pd.concat([df.reset_index(drop=True), ex2.reset_index(drop=True)], axis=1)
df = df[df["ctry26cd"].astype(str).str[0].isin(["E", "W"])].copy()
ENG = df["ctry26cd"].astype(str).str[0].eq("E")
df["cell"] = [h3.latlng_to_cell(a, b, RES) for a, b in zip(df["lat"].values, df["long"].values)]
n_oa = df.groupby("oa21cd")["oa21cd"].transform("size").astype("float64")
df["w"] = (df["ts001_total"].astype("float64") / n_oa).fillna(0)
df["_oa_n"] = n_oa

def pop_within(radius_km=5.0):
    """Residents within radius_km of each postcode: postcode weights binned on a
    1 km grid and summed over a disc (FFT convolution). Turns 'within 5 km' counts into rates."""
    x = df["long"].values * math.cos(math.radians(52.5)) * 111.32
    y = df["lat"].values * 110.57
    x0, y0 = x.min() - radius_km - 1, y.min() - radius_km - 1
    ix, iy = (x - x0).astype(int), (y - y0).astype(int)
    nx, ny = ix.max() + int(radius_km) + 2, iy.max() + int(radius_km) + 2
    grid = np.zeros((ny, nx)); np.add.at(grid, (iy, ix), df["w"].values)
    r = int(math.ceil(radius_km)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = ((xx ** 2 + yy ** 2) <= radius_km ** 2).astype(float)
    sy, sx = ny + k.shape[0], nx + k.shape[1]
    conv = np.fft.irfft2(np.fft.rfft2(grid, (sy, sx)) * np.fft.rfft2(k, (sy, sx)), (sy, sx))[r:r + ny, r:r + nx]
    return np.maximum(conv[iy, ix], 1.0)

df["pop_5km"] = pop_within(5.0)
def points_within(lat, lon, radius_km=5.0):
    """Count points (e.g. takeaways) within radius_km of each postcode, on the same 1 km grid."""
    x = df["long"].values * math.cos(math.radians(52.5)) * 111.32; y = df["lat"].values * 110.57
    px = np.asarray(lon) * math.cos(math.radians(52.5)) * 111.32; py = np.asarray(lat) * 110.57
    x0, y0 = x.min() - radius_km - 1, y.min() - radius_km - 1
    ix, iy = (x - x0).astype(int), (y - y0).astype(int)
    nx, ny = ix.max() + int(radius_km) + 2, iy.max() + int(radius_km) + 2
    jx, jy = (px - x0).astype(int), (py - y0).astype(int); ok = (jx >= 0) & (jy >= 0) & (jx < nx) & (jy < ny)
    grid = np.zeros((ny, nx)); np.add.at(grid, (jy[ok], jx[ok]), 1.0)
    r = int(math.ceil(radius_km)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = ((xx ** 2 + yy ** 2) <= radius_km ** 2).astype(float)
    sy, sx = ny + k.shape[0], nx + k.shape[1]
    conv = np.fft.irfft2(np.fft.rfft2(grid, (sy, sx)) * np.fft.rfft2(k, (sy, sx)), (sy, sx))[r:r + ny, r:r + nx]
    return np.maximum(np.round(conv[iy, ix], 6), 0)

tk_csv = os.path.join(os.path.dirname(src), "takeaways_fsa.csv")
if os.path.exists(tk_csv):   # share of rated takeaways within 5 km scoring 3 or lower (FSA, England and Wales)
    tk = pd.read_csv(tk_csv, usecols=["latitude", "longitude", "rating_numeric"]).dropna()
    allr = points_within(tk["latitude"], tk["longitude"])
    low = tk[tk["rating_numeric"] <= 3]
    lowr = points_within(low["latitude"], low["longitude"])
    df["takeaway_low_pct"] = np.where(allr >= 5, 100 * lowr / np.maximum(allr, 1), np.nan)
mot_csv = os.path.join(os.path.dirname(src), "mot_area.csv")
if os.path.exists(mot_csv) and "pc_outward" in df:   # DVSA MOT results by postcode area (letters of the outward code)
    mot = pd.read_csv(mot_csv).set_index("postcode_area")
    area = df["pc_outward"].astype(str).str.extract(r"^([A-Z]+)")[0]
    for c in ["fail_rate_pct", "avg_age_years", "avg_mileage"]:
        if c in mot: df["mot_" + c] = area.map(mot[c]).astype("float64")
if "noise_road_lden_db" in df:   # Defra maps model the loud places only: unmodelled English postcodes are below 55 dB
    df["noise55"] = np.where(ENG, (df["noise_road_lden_db"].fillna(0) >= 55) * 100.0, np.nan)
if "dwelling_fires_within_30min_drive" in df:
    df["dwelling_fires_10k"] = 1e4 * df["dwelling_fires_within_30min_drive"] / df["population_within_30min_drive"].where(lambda v: v > 0)
for c in ["in_green_belt", "share_trees_outside_woodland_2km"]:   # England-only sources: Wales has no data, not zero
    if c in df: df.loc[~ENG, c] = np.nan

df["pubs_per_10k_5km"] = 1e4 * df["pubs_bars_within_5km"].astype("float64") / df["pop_5km"]

g = df.groupby("cell")
cells = pd.DataFrame({"pop": g["w"].sum()})
cells = cells[cells["pop"] >= MIN_POP]
order = sorted(cells.index, key=lambda c: h3.cell_to_latlng(c)[::-1])
cells = cells.loc[order]
area_km2 = np.array([h3.cell_area(c, unit="km^2") for c in cells.index])
print(f"res {RES}: {len(cells)} cells kept (pop >= {MIN_POP}), "
      f"{g.ngroups - len(cells)} masked; residents kept {cells['pop'].sum()/1e6:.1f}m")

def wmean(col, log=False, min_cover=0.5):
    v = df[col].astype("float64")
    if log: v = np.log(v.where(v > 0))
    ok = v.notna()
    num = (v[ok] * df.loc[ok, "w"]).groupby(df.loc[ok, "cell"]).sum()
    den = df.loc[ok, "w"].groupby(df.loc[ok, "cell"]).sum()
    r = (num / den).reindex(cells.index)
    cover = (den.reindex(cells.index) / cells["pop"])
    r[cover < min_cover] = np.nan    # need data for enough of the cell's residents
    return np.exp(r) if log else r

def ratio(num_cols, den_col, scale=100):
    num = sum(df[c].astype("float64") for c in num_cols) / df["_oa_n"]
    den = df[den_col].astype("float64") / df["_oa_n"]
    ok = num.notna() & den.notna()
    n = num[ok].groupby(df.loc[ok, "cell"]).sum().reindex(cells.index)
    d = den[ok].groupby(df.loc[ok, "cell"]).sum().reindex(cells.index)
    r = scale * n / d
    r[(d < 0.5 * cells["pop"] * (0.4 if "household" in den_col else 0.7))] = np.nan
    return r

S = [  # id, name, unit, decimals, source, function, higher_is
 ("house_price", "Typical house price", "£", -3, "HM Land Registry Price Paid, homes sold within 1 km, last 12 months", lambda: wmean("hp_price_1000m_w0", log=True, min_cover=0.15)),
 ("deprivation", "Index of Multiple Deprivation score", "score", 1, "MHCLG English IMD 2025 (England only; Wales has its own index)", lambda: wmean("imd_index_of_multiple_deprivation_imd_score")),
 ("elevation", "Height above sea level", "m", 0, "OS Terrain 50, at each postcode", lambda: wmean("elevation_m")),
 ("rainfall", "Annual rainfall", "mm", 0, "Met Office HadUK-Grid, 2023-2025 average", lambda: wmean("climate_rainfall_mm_avg")),
 ("sunshine", "Annual sunshine hours", "hours", 0, "Met Office HadUK-Grid, 2023-2025 average", lambda: wmean("climate_sunshine_hours_avg")),
 ("air_frost", "Days of air frost a year", "days", 0, "Met Office HadUK-Grid, 2023-2025 average", lambda: wmean("climate_air_frost_days_avg")),
 ("over_65", "Residents aged 65 and over", "%", 1, "Census 2021 TS007a (England and Wales)", lambda: ratio(["ts007a_aged_65_to_69_years","ts007a_aged_70_to_74_years","ts007a_aged_75_to_79_years","ts007a_aged_80_to_84_years","ts007a_aged_85_years_and_over"], "ts007a_total")),
 ("no_car", "Households with no car or van", "%", 1, "Census 2021 TS045 (England and Wales)", lambda: ratio(["ts045_no_cars_or_vans_in_household"], "ts045_total_all_households")),
 ("oil_heating", "Homes heated only by oil", "%", 1, "Census 2021 TS046 (England and Wales)", lambda: ratio(["ts046_oil_only"], "ts046_total_all_households")),
 ("owned_outright", "Homes owned outright", "%", 1, "Census 2021 TS054 (England and Wales)", lambda: ratio(["ts054_owned_owns_outright"], "ts054_total_all_households")),
 ("degree", "Adults with a degree or higher", "%", 1, "Census 2021 TS067, level 4+ (England and Wales)", lambda: ratio(["ts067_level_4_qualifications_and_above"], "ts067_total_all_usual_residents_aged_16_years_and_over")),
 ("work_from_home", "Workers mainly working from home", "%", 1, "Census 2021 TS061 (England and Wales)", lambda: ratio(["ts061_work_mainly_at_or_from_home"], "ts061_total_all_usual_residents_aged_16_years_and_over_in_employment_the_week_before_the_census")),
 ("bad_health", "Residents in bad or very bad health", "%", 1, "Census 2021 TS037 (England and Wales)", lambda: ratio(["ts037_bad_health","ts037_very_bad_health"], "ts037_total_all_usual_residents")),
 ("max_temp", "Average daily maximum temperature", "°C", 1, "Met Office HadUK-Grid, 2023-2025 average", lambda: wmean("climate_temp_max_c_avg")),
 ("wind", "Average wind speed", "m/s", 1, "Met Office HadUK-Grid, 2023-2025 average", lambda: wmean("climate_wind_ms_avg")),
 ("coast", "Distance to the coast", "km", 1, "ONS coastline, from each postcode", lambda: wmean("dist_coast_m") / 1000),
 ("woodland", "Woodland cover within 2 km", "%", 1, "OS Open Zoomstack woodland", lambda: wmean("share_woodland_2km") * 100),
 ("no2", "Nitrogen dioxide (NO2) in the air", "µg/m³", 1, "Defra background pollution maps, 2024", lambda: wmean("air_no2_ugm3")),
 ("aged_20s", "Residents aged 20 to 29", "%", 1, "Census 2021 TS007a (England and Wales)", lambda: ratio(["ts007a_aged_20_to_24_years","ts007a_aged_25_to_29_years"], "ts007a_total")),
 ("price_change_5y", "House price change over 5 years", "%", 1, "HM Land Registry Price Paid, homes sold within 1 km", lambda: wmean("hp_change_1000m_w0_vs_w5", min_cover=0.15) * 100),
 ("private_rent", "Homes rented privately", "%", 1, "Census 2021 TS054 (England and Wales)", lambda: ratio(["ts054_private_rented"], "ts054_total_all_households")),
 ("social_rent", "Homes rented from a council or housing association", "%", 1, "Census 2021 TS054 (England and Wales)", lambda: ratio(["ts054_social_rented"], "ts054_total_all_households")),
 ("new_build", "Homes built since 2009", "%", 1, "VOA council tax stock by build period", lambda: wmean("voa_built_2009_on_pct")),
 ("epc", "Typical home energy efficiency (EPC score)", "score", 0, "EPC register, median by LSOA", lambda: wmean("epc_lsoa_efficiency_median")),
 ("cycle", "Workers who cycle to work", "%", 1, "Census 2021 TS061 (England and Wales)", lambda: ratio(["ts061_bicycle"], "ts061_total_all_usual_residents_aged_16_years_and_over_in_employment_the_week_before_the_census")),
 ("train", "Workers who commute by train", "%", 1, "Census 2021 TS061 (England and Wales)", lambda: ratio(["ts061_train"], "ts061_total_all_usual_residents_aged_16_years_and_over_in_employment_the_week_before_the_census")),
 ("ev", "Electric cars among licensed cars", "%", 1, "DfT vehicle licensing, by LSOA", lambda: wmean("lsoa_bev_share_pct")),
 ("rail_dist", "Distance to the nearest railway station", "km", 1, "DfT NaPTAN, straight line", lambda: wmean("dist_rail_stations_m") / 1000),
 ("pubs", "Pubs and bars per 10,000 residents", "per 10,000", 1, "Food Standards Agency hygiene ratings and Census 2021 residents, within 5 km", lambda: wmean("pubs_per_10k_5km")),
 ("takeaways", "Takeaways per 10,000 residents", "per 10,000", 1, "Food Standards Agency hygiene ratings, within 5 km", lambda: wmean("takeaways_per_10000_residents_5km")),
 ("radon", "Radon potential class", "class 1-6", 1, "UKHSA / BGS radon potential", lambda: wmean("radon_class")),
 ("collisions", "Road collisions per 1,000 residents a year", "per 1,000", 2, "DfT STATS19, last 5 years, LSOA and its neighbours", lambda: wmean("collisions_per_1000_res_yr_nbhd_2step")),
 ("ksi", "Fatal or serious road collisions per 1,000 residents a year", "per 1,000", 2, "DfT STATS19, last 5 years, LSOA and its neighbours", lambda: wmean("collisions_ksi_per_1000_res_yr_nbhd_2step")),
 ("road_density", "Road length per km²", "km/km²", 1, "OS Open Roads, within 2 km", lambda: wmean("roads_km_per_km2_2km")),
 ("motorway", "Distance to the nearest motorway", "km", 1, "OS Open Roads, straight line", lambda: wmean("dist_motorway_m") / 1000),
 ("fires", "Fires attended per 1,000 people (30-minute drive)", "per 1,000", 2, "Home Office fire incidents (England), reachable within a 30-minute drive", lambda: wmean("fires_within_30min_drive_per_1000_people")),
 ("snow", "Days with snow lying", "days", 1, "Met Office HadUK-Grid, 2023-2025 average", lambda: wmean("climate_snow_lying_days_avg")),
 ("one_person", "One-person households", "%", 1, "Census 2021 TS003 (England and Wales)", lambda: ratio(["ts003_one_person_household"], "ts003_total")),
 ("density", "Population density", "people per km²", 0, "Census 2021 residents per hexagon", lambda: pd.Series(cells["pop"].values / area_km2, index=cells.index)),
 ("gigabit", "Premises that can get gigabit broadband", "%", 1, "Ofcom Connected Nations, postcode level", lambda: wmean("bb_gigabit_availability_premises")),
 ("pre_1919", "Homes built before 1919", "%", 1, "VOA council tax stock by build period (England and Wales)", lambda: wmean("voa_built_pre_1919_pct")),
 # added 10 Dec (Richard): keep new ones at the end, as made-set codes index this list
 ("trees", "Tree canopy outside woodland within 2 km", "%", 1, "Forest Research trees outside woodland map (England only)", lambda: wmean("share_trees_outside_woodland_2km") * 100),
 ("green_belt", "Residents living in the green belt", "%", 1, "planning.data.gov.uk green belt (England only)", lambda: wmean("in_green_belt") * 100),
 ("national_park", "Distance to the nearest national park", "km", 1, "ONS national park boundaries, straight line", lambda: wmean("dist_national_park_m") / 1000),
 ("solar", "Distance to the nearest solar farm", "km", 1, "DESNZ Renewable Energy Planning Database, built or consented, straight line", lambda: wmean("dist_solar_farms_m") / 1000),
 ("takeaway_hygiene", "Takeaways rated 3 or lower for food hygiene", "%", 1, "Food Standards Agency hygiene ratings, takeaways within 5 km", lambda: wmean("takeaway_low_pct")),
 ("mot_fail", "Cars failing their MOT", "%", 1, "DVSA anonymised MOT results 2025, by postcode area of the test", lambda: wmean("mot_fail_rate_pct")),
 ("car_age", "Average age of cars at their MOT", "years", 1, "DVSA anonymised MOT results 2025, by postcode area of the test", lambda: wmean("mot_avg_age_years")),
 ("road_noise", "Residents with road noise of 55 dB or more", "%", 1, "Defra strategic noise maps, round 3, 2017 (England only)", lambda: wmean("noise55")),
 ("dwelling_fires", "House fires a year per 10,000 people (30-minute drive)", "per 10,000", 1, "Home Office fire incidents (England), reachable within a 30-minute drive", lambda: wmean("dwelling_fires_10k")),
]

def fill_gaps(s, rings=2):
    """Fill a few missing cells (e.g. rural hexes with too few house sales) from neighbours."""
    s = s.copy()
    for k in range(1, rings + 1):
        miss = s.index[s.isna()]
        for c in miss:
            vals = [s.get(n) for n in h3.grid_ring(c, k) if n in s.index]
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            if len(vals) >= 2: s[c] = float(np.mean(vals))
    return s

NO_FILL = {"deprivation", "fires", "trees", "green_belt", "road_noise", "dwelling_fires"}   # England only: Wales stays blank rather than invented
# Everything can be a daily answer except these, which only appear as decoys
# (England only with no Welsh equivalent, or near-copies of population density).
DECOY_ONLY = {"deprivation", "road_density", "no_car", "no2", "epc"}  # last three: near-copies of density (Richard, 10 Dec; oil heating back as an answer at his request)
os.makedirs(os.path.join(out_dir, f"r{RES}"), exist_ok=True)
json.dump({"res": RES, "min_pop": MIN_POP, "cells": list(cells.index)},
          open(os.path.join(out_dir, f"r{RES}", "cells.json"), "w"), separators=(",", ":"))
index = []
for sid, name, unit, dec, source, fn in S:
    s = fn().astype("float64")
    raw_n = int(s.notna().sum())
    if sid not in NO_FILL: s = fill_gaps(s)
    vals = [None if (v is None or not math.isfinite(v)) else (round(v, dec) if dec > 0 else int(round(v, dec))) for v in s.values]
    have = [v for v in vals if v is not None]
    meta = {"id": sid, "name": name, "unit": unit, "source": source,
            "role": "decoy" if sid in DECOY_ONLY else "answer", "cells": len(have), "filled": len(have) - raw_n, "min": min(have), "max": max(have), "median": float(np.median(have))}
    json.dump({**meta, "values": vals}, open(os.path.join(out_dir, f"r{RES}", f"{sid}.json"), "w"), separators=(",", ":"))
    index.append(meta)
    print(f"{sid:15s} cells {len(have):6d} (filled {len(have) - raw_n:4d})  min {meta['min']:>10}  median {meta['median']:>10}  max {meta['max']:>10}")
json.dump({"res": RES, "stats": index}, open(os.path.join(out_dir, f"r{RES}", "stats.json"), "w"), indent=1)
