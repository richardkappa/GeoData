"""MOT 2025 cars summarised per postcode area for the H3 game. Writes data/game_h3/mot_area.csv."""
import pandas as pd, os, sys
data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")   # GeoData data folder
base = os.path.join(data, "game_h3"); os.makedirs(base, exist_ok=True)                    # outputs (git-ignored)
m = pd.read_parquet(os.path.join(data, "1_extract", "mot", "mot_cars_2025.parquet"))
print("fuel values:", m.groupby("fuel", dropna=False)["tests"].sum().sort_values(ascending=False).to_dict())
ev = ["EL", "ELECTRIC"]      # both codes are battery-electric; HY, ED and "HYBRID ELECTRIC (CLEAN)" are hybrids
m["is_ev"] = m["fuel"].isin(ev) * m["tests"]
g = m.groupby("postcode_area").agg(tests=("tests", "sum"), fails=("fails", "sum"), ev_tests=("is_ev", "sum"),
                                   mileage_sum=("mileage_sum", "sum"), mileage_n=("mileage_n", "sum"))
ok = m["first_use_year"].notna() & (m["first_use_year"] >= 1950) & (m["first_use_year"] <= m["year"])
a = m[ok].assign(w=lambda d: (d["year"] - d["first_use_year"]) * d["tests"]).groupby("postcode_area")
g["avg_age_years"] = a["w"].sum() / a["tests"].sum()
g["fail_rate_pct"] = 100 * g["fails"] / g["tests"]
g["avg_mileage"] = g["mileage_sum"] / g["mileage_n"]
g["ev_share_pct"] = 100 * g["ev_tests"] / g["tests"]
g = g[["tests", "fails", "fail_rate_pct", "avg_age_years", "avg_mileage", "ev_share_pct"]].round(2).reset_index()
print("dropped age rows:", int((~ok).sum()), "of", len(m))
g.to_csv(os.path.join(base, "mot_area.csv"), index=False)
s = g.sort_values("fail_rate_pct")
print("areas:", len(g)); print(s.head(5).to_string(index=False)); print(s.tail(5).to_string(index=False))
