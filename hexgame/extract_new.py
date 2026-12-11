"""Third extract for the H3 game (10 Dec): green belt, national parks, trees, solar farms, plus
takeaway hygiene points and the MOT table. Writes to data/game_h3; same row order as postcodes_slim."""
import pyarrow.parquet as pq, pandas as pd, os
data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")   # GeoData data folder
base = os.path.join(data, "game_h3"); os.makedirs(base, exist_ok=True)                    # outputs (git-ignored)
lk_cols = ["postcode_ns", "live", "usrtypind", "in_green_belt", "in_national_park", "in_aonb", "postcode_area" ]
ft_cols = ["postcode_ns", "dist_national_park_m", "dist_green_belt_m", "dist_solar_farms_m", "dist_aonb_m",
           "share_trees_outside_woodland_2km", "share_ancient_woodland_2km"]
def read(path, want):
    have = set(pq.ParquetFile(path).schema_arrow.names)
    miss = [c for c in want if c not in have]
    if miss: print("missing in", os.path.basename(path), miss)
    return pd.read_parquet(path, columns=[c for c in want if c in have])
lk = read(os.path.join(data, "2_collate", "postcode_lookup.parquet"), lk_cols)
lk = lk[(lk["live"] == True) & lk["usrtypind"].astype(str).str.strip().isin(["0", "0.0"])]
ft = read(os.path.join(data, "3_features", "postcode_features.parquet"), ft_cols)
df = lk.merge(ft, on="postcode_ns", how="left").drop(columns=["live", "usrtypind"])
pc = df.pop("postcode_ns")
for c in df.columns:
    if df[c].dtype.kind == "f": df[c] = df[c].astype("float32")
    if df[c].dtype == bool or str(df[c].dtype) == "boolean": df[c] = df[c].astype("float32")
df["pc_outward"] = pc.astype(str).str[:-3]          # outward code, for MOT tables keyed by area/district
out = os.path.join(base, "postcodes_extra2.parquet")
df.to_parquet(out, index=False, compression="zstd")
print("wrote", out, len(df), "rows", round(os.path.getsize(out) / 1e6, 1), "MB")
print(df.notna().mean().round(3).to_string())

# takeaway hygiene points
f = os.path.join(data, "1_extract", "fsa", "food_hygiene.parquet")
sch = pq.ParquetFile(f).schema_arrow.names; print("FSA columns:", sch)
fsa = pd.read_parquet(f)
bt = [c for c in fsa.columns if c.lower().replace("_", "") == "businesstype"][0]
keep = [c for c in fsa.columns if any(k in c.lower() for k in ["lat", "lon", "rating", "local", "businesstype"])]
t = fsa.loc[fsa[bt] == "Takeaway/sandwich shop", keep]
t.to_csv(os.path.join(base, "takeaways_fsa.csv"), index=False)
print("takeaways", len(t), keep); print(t.head(3).to_string())

# MOT table: show its shape, and save it if it is already aggregated
m = os.path.join(data, "1_extract", "mot", "mot_cars_2025.parquet")
pf = pq.ParquetFile(m); print("MOT rows", pf.metadata.num_rows, "columns", pf.schema_arrow.names)
mot = pd.read_parquet(m)
print(mot.head(5).to_string())
if len(mot) < 200000: mot.to_csv(os.path.join(base, "mot_cars.csv"), index=False)
