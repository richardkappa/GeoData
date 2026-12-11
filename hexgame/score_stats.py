"""Add a 'regional' score and a 'similar' list to stats.json: share of a stat's rank variance explained by
H3 res-3 parent areas (about 12,000 km2 each). High = strong regional pattern."""
import json, sys, numpy as np, pandas as pd, h3
d = sys.argv[1]
cells = json.load(open(f"{d}/cells.json"))["cells"]
meta = json.load(open(f"{d}/stats.json"))
par = pd.Series([h3.cell_to_parent(c, 3) for c in cells])
for m in meta["stats"]:
    x = pd.Series(json.load(open(f"{d}/{m['id']}.json"))["values"], dtype="float64").rank(pct=True)
    ok = x.notna(); x, p = x[ok], par[ok]
    g = x.groupby(p)
    m["regional"] = round(float((g.size() * (g.mean() - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum()), 2)
# Most similar-looking stats (by rank correlation across hexes): good decoys.
R = pd.DataFrame({m["id"]: pd.Series(json.load(open(f"{d}/{m['id']}.json"))["values"], dtype="float64").rank(pct=True)
                  for m in meta["stats"]})
C = R.corr().abs()
for m in meta["stats"]:
    m["similar"] = [k for k in C[m["id"]].drop(m["id"]).sort_values(ascending=False).index[:6]]
json.dump(meta, open(f"{d}/stats.json", "w"), indent=1, ensure_ascii=False)
print(sorted(((m["regional"], m["id"]) for m in meta["stats"]), reverse=True))
