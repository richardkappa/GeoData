"""Towns for the petrol pairs in "Higher or lower": the average E10 price within a 15-minute drive (the newest
Fuel Finder CSV), resident-weighted over each town's postcodes (column fuel_e10_mean_price_15min_drive from
03_features.py). Towns are OS Open Built Up Areas in England and Wales with MIN_RES residents or more.

    python build_petrol.py <GeoData data dir> <hexgame/data/petrol folder>

Writes towns.json: {"asof", "source", "cols", "towns": [[name, lat, lng, price, stations, residents], ...]}.
"""
import datetime as dt, glob, json, os, sys
import geopandas as gpd, numpy as np, pandas as pd

data_dir, out = sys.argv[1], sys.argv[2]
MIN_RES = 15000
raw = max(glob.glob(os.path.join(data_dir, "1_raw", "fuel_finder", "fuel_finder_*.csv")))   # named by date and time
when = dt.datetime.strptime(os.path.basename(raw)[12:-4], "%Y-%m-%d_%H%M")
ASOF = f"{when.day} {when:%B %Y}, {when.hour % 12 or 12}{f':{when.minute:02d}' if when.minute else ''} {'am' if when.hour < 12 else 'pm'}"

lk = pd.read_parquet(os.path.join(data_dir, "2_collate", "postcode_lookup.parquet"),
                     columns=["postcode_ns", "lat", "long", "live", "usrtypind", "ctry26cd", "oa21cd", "ts001_total", "lad26nm"])
lk = lk[(lk["live"] == True) & lk["usrtypind"].astype(str).str.strip().isin(["0", "0.0"])]
lk = lk[lk["ctry26cd"].astype(str).str[0].isin(["E", "W"])]
ft = pd.read_parquet(os.path.join(data_dir, "3_features", "postcode_features.parquet"),
                     columns=["postcode_ns", "fuel_e10_mean_price_15min_drive", "fuel_stations_within_15min_drive"])
df = lk.merge(ft, on="postcode_ns", how="left")
df["w"] = (df["ts001_total"].astype("float64") / df.groupby("oa21cd")["oa21cd"].transform("size")).fillna(0)
df = df[df["w"] > 0]

bua = gpd.read_parquet(os.path.join(data_dir, "1_extract", "os_open", "builtupareas__os_open_built_up_areas.parquet"))
bua = bua[["name1_text", "geometry"]].rename(columns={"name1_text": "name"}).dropna(subset=["name"]).reset_index(drop=True)
bua["bid"] = bua.index
pts = gpd.GeoDataFrame(df[["w", "fuel_e10_mean_price_15min_drive", "fuel_stations_within_15min_drive", "lad26nm", "lat", "long"]],
                       geometry=gpd.points_from_xy(df["long"], df["lat"]), crs=4326).to_crs(bua.crs)
j = gpd.sjoin(pts, bua[["bid", "name", "geometry"]], predicate="within", how="inner")

rows = []
for (bid, name), g in j.groupby(["bid", "name"]):
    res = g["w"].sum()
    if res < MIN_RES:
        continue
    ok = g["fuel_e10_mean_price_15min_drive"].notna()
    if g.loc[ok, "w"].sum() < 0.8 * res:
        continue
    price = float(np.average(g.loc[ok, "fuel_e10_mean_price_15min_drive"], weights=g.loc[ok, "w"]))
    st = float(np.average(g["fuel_stations_within_15min_drive"].fillna(0), weights=g["w"]))
    lat, lng = float(np.average(g["lat"], weights=g["w"])), float(np.average(g["long"], weights=g["w"]))
    lad = g.groupby("lad26nm")["w"].sum().idxmax()
    rows.append([name, lad, round(lat, 4), round(lng, 4), round(price, 1), round(st), int(round(res, -2))])
t = pd.DataFrame(rows, columns=["name", "lad", "lat", "lng", "price", "stations", "residents"])
# the same name twice (Newport, Richmond...): add the council
dup = t["name"].duplicated(keep=False)
t.loc[dup, "name"] = t.loc[dup, "name"] + " (" + t.loc[dup, "lad"] + ")"
t = t.sort_values("residents", ascending=False)
os.makedirs(out, exist_ok=True)
json.dump({"asof": ASOF,
           "source": "Fuel Finder (DESNZ, Open Government Licence): average E10 price at the petrol stations within a "
                     "15-minute drive, averaged over the town's residents. Towns: OS Open Built Up Areas",
           "dict": "fuel_e10_mean_price_15min_drive",
           "min": float(t["price"].min()), "max": float(t["price"].max()),
           "cols": ["name", "lat", "lng", "price", "stations", "residents"],
           "towns": t[["name", "lat", "lng", "price", "stations", "residents"]].values.tolist()},
          open(os.path.join(out, "towns.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"{len(t)} towns; price min {t['price'].min()} median {t['price'].median()} max {t['price'].max()}")
print("cheapest:", t.nsmallest(5, "price")[["name", "price"]].values.tolist())
print("dearest:", t.nlargest(5, "price")[["name", "price"]].values.tolist())
