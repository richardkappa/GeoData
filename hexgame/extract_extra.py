"""Second slim extract for the H3 game: road, collision and extra Census columns."""
import pyarrow.parquet as pq, pandas as pd, os
data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")   # GeoData data folder
base = os.path.join(data, "game_h3"); os.makedirs(base, exist_ok=True)                    # outputs (git-ignored)
lk_cols = ["postcode_ns", "live", "usrtypind", "ts003_total", "ts003_one_person_household",
           "ts017_total_all_household_spaces", "ts017_0_people_in_household",
           "collisions_per_1000_res_yr_lsoa", "collisions_ksi_per_1000_res_yr_lsoa", "casualties_per_1000_res_yr_lsoa",
           "noise_road_lden_db"]
ft_cols = ["postcode_ns", "roads_km_per_km2_2km", "major_roads_km_per_km2_2km", "dist_motorway_m", "dist_a_road_m",
           "dist_motorway_junctions_m", "collisions_per_1000_residents_5km", "collisions_ksi_per_1000_res_yr_nbhd_2step",
           "collisions_per_1000_res_yr_nbhd_2step", "climate_snow_lying_days_avg", "dist_airports_m",
           "fires_within_30min_drive_per_1000_people", "dwelling_fires_within_30min_drive", "population_within_30min_drive"]
def read(path, want):
    have = set(pq.ParquetFile(path).schema_arrow.names)
    miss = [c for c in want if c not in have]
    if miss: print("missing in", os.path.basename(path), miss)
    return pd.read_parquet(path, columns=[c for c in want if c in have])
lk = read(os.path.join(data, "2_collate", "postcode_lookup.parquet"), lk_cols)
lk = lk[(lk["live"] == True) & lk["usrtypind"].astype(str).str.strip().isin(["0", "0.0"])]
ft = read(os.path.join(data, "3_features", "postcode_features.parquet"), ft_cols)
df = lk.merge(ft, on="postcode_ns", how="left").drop(columns=["live", "usrtypind", "postcode_ns"])
for c in df.columns:
    if df[c].dtype.kind == "f": df[c] = df[c].astype("float32")
out = os.path.join(base, "postcodes_extra.parquet")
df.to_parquet(out, index=False, compression="zstd")   # same row order as postcodes_slim.parquet
print("wrote", out, len(df), "rows", round(os.path.getsize(out) / 1e6, 1), "MB")
print(df.notna().mean().round(3).to_string())
