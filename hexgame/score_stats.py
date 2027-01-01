"""Add a 'regional' score and a 'similar' list to stats.json: share of a stat's rank variance explained by
H3 res-3 parent areas (about 12,000 km2 each). High = strong regional pattern.

Also puts the stats in the order of stat_order.json. Made-set codes hold positions in that list, so its order must
never change: stats not in it go last, and are to be added at its end once live. A null is a removed stat's place;
index.html lists the same places in GONE.

A category (road numbering zone) has no order to rank: both scores use the share of variance its groups explain,
and it is left out of the other stats' similar lists."""
import json, os, sys, numpy as np, pandas as pd, h3
d = sys.argv[1]
cells = json.load(open(f"{d}/cells.json"))["cells"]
meta = json.load(open(f"{d}/stats.json"))
ORDER = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stat_order.json")))
have = [m["id"] for m in meta["stats"]]
missing, extra = [i for i in ORDER if i and i not in have], [i for i in have if i not in ORDER]
if missing:       # a gap would shift every later stat, and so the codes
    sys.exit(f"stats.json lacks {', '.join(missing)}: run every rebuild step in README.md first")
if extra:
    print("new stats, to add at the end of stat_order.json:", ", ".join(extra))
meta["stats"].sort(key=lambda m: ORDER.index(m["id"]) if m["id"] in ORDER else len(ORDER) + extra.index(m["id"]))
par = pd.Series([h3.cell_to_parent(c, 3) for c in cells])
for m in meta["stats"]:
    if m.get("category"):
        x = pd.get_dummies(pd.Series(json.load(open(f"{d}/{m['id']}.json"))["values"])).astype("float64")
        between = ((x.groupby(par).transform("mean") - x.mean()) ** 2).values.sum()
        m["regional"] = round(float(between / ((x - x.mean()) ** 2).values.sum()), 2)
        continue
    x = pd.Series(json.load(open(f"{d}/{m['id']}.json"))["values"], dtype="float64").rank(pct=True)
    ok = x.notna(); x, p = x[ok], par[ok]
    g = x.groupby(p)
    m["regional"] = round(float((g.size() * (g.mean() - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum()), 2)
# Most similar-looking stats (by rank correlation across hexes): good decoys.
R = pd.DataFrame({m["id"]: pd.Series(json.load(open(f"{d}/{m['id']}.json"))["values"], dtype="float64").rank(pct=True)
                  for m in meta["stats"] if not m.get("category")})
C = R.corr().abs()
for m in meta["stats"]:
    if m.get("category"):
        v = pd.Series(json.load(open(f"{d}/{m['id']}.json"))["values"])
        share = ((R.groupby(v).transform("mean") - R.mean()) ** 2).sum() / ((R - R.mean()) ** 2).sum()
        m["similar"] = list(share.sort_values(ascending=False).index[:6])
        continue
    m["similar"] = [k for k in C[m["id"]].drop(m["id"]).sort_values(ascending=False).index[:6]]
json.dump(meta, open(f"{d}/stats.json", "w"), indent=1, ensure_ascii=False)
print(sorted(((m["regional"], m["id"]) for m in meta["stats"]), reverse=True))
