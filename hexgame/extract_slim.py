"""Write a slim postcode table for the H3 map game."""
import pyarrow.parquet as pq, pandas as pd, numpy as np, os
data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")   # GeoData data folder
base = os.path.join(data, "game_h3"); os.makedirs(base, exist_ok=True)                    # outputs (git-ignored)
lk_cols = ["postcode_ns","lat","long","live","usrtypind","ctry26cd","oa21cd","lsoa21cd","uprn_count",
  "ts001_total","ts007a_total","ts007a_aged_65_to_69_years","ts007a_aged_70_to_74_years","ts007a_aged_75_to_79_years",
  "ts007a_aged_80_to_84_years","ts007a_aged_85_years_and_over","ts007a_aged_20_to_24_years","ts007a_aged_25_to_29_years",
  "ts045_total_all_households","ts045_no_cars_or_vans_in_household",
  "ts046_total_all_households","ts046_mains_gas_only","ts046_oil_only",
  "ts054_total_all_households","ts054_owned_owns_outright","ts054_social_rented","ts054_private_rented",
  "ts061_total_all_usual_residents_aged_16_years_and_over_in_employment_the_week_before_the_census",
  "ts061_work_mainly_at_or_from_home","ts061_train","ts061_bicycle","ts061_underground_metro_light_rail_tram",
  "ts067_total_all_usual_residents_aged_16_years_and_over","ts067_level_4_qualifications_and_above","ts067_no_qualifications",
  "ts021_total_all_usual_residents","ts021_white_english_welsh_scottish_northern_irish_or_british",
  "ts037_total_all_usual_residents","ts037_bad_health","ts037_very_bad_health",
  "imd_index_of_multiple_deprivation_imd_score","voa_band_mean","voa_built_pre_1919_pct","voa_built_2009_on_pct",
  "epc_lsoa_efficiency_median","epc_lsoa_floor_area_median","income_net_annual","lsoa_bev_share_pct","lsoa_cars_per_household",
  "gas_num_meters","bb_gigabit_availability_premises","radon_class","rent_pcm","msoa_jobs_per_resident"]
ft_cols = ["postcode_ns","hp_price_1000m_w0","hp_change_1000m_w0_vs_w5","elevation_m","climate_rainfall_mm_avg",
  "climate_sunshine_hours_avg","climate_air_frost_days_avg","climate_temp_max_c_avg","climate_wind_ms_avg","air_no2_ugm3",
  "dist_rail_stations_m","dist_coast_m","share_woodland_2km","nearest_primary_ofsted_score","nearest_secondary_attainment8",
  "pubs_bars_within_5km","takeaways_per_10000_residents_5km","listed_buildings_within_5km"]
def read(path, want):
    have = set(pq.ParquetFile(path).schema_arrow.names)
    miss = [c for c in want if c not in have]
    if miss: print("missing in", os.path.basename(path), miss)
    return pd.read_parquet(path, columns=[c for c in want if c in have])
lk = read(os.path.join(data,"2_collate","postcode_lookup.parquet"), lk_cols)
print("lookup rows", len(lk))
if "live" in lk: lk = lk[lk["live"] == True]
if "usrtypind" in lk: lk = lk[lk["usrtypind"].astype(str).str.strip().isin(["0","0.0"])]
print("live small-user rows", len(lk))
ft = read(os.path.join(data,"3_features","postcode_features.parquet"), ft_cols)
df = lk.merge(ft, on="postcode_ns", how="left")
for c in df.columns:
    if df[c].dtype.kind == "f": df[c] = df[c].astype("float32")
df = df.drop(columns=[c for c in ["live","usrtypind","postcode_ns"] if c in df.columns])
out = os.path.join(base, "postcodes_slim.parquet")
df.to_parquet(out, index=False, compression="zstd")
print("wrote", out, len(df), "rows", round(os.path.getsize(out)/1e6,1), "MB")
print(df.dtypes.to_string())
