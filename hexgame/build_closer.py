"""Build the data for the 'Closer to which?' hex game mode.

usage: python build_closer.py <1_extract dir> <out dir>   (writes <out>/pairs.json and <out>/<pair>.json)

Each pair file holds sample spots (postcodes): half where the first thing is nearer, half where the second is,
spread out by picking a random 5 km square first. Straight-line distances, British National Grid.
"""
import sys, json, re, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import closer_layers as layers

R, OUT = sys.argv[1], sys.argv[2]
N_EACH = 120          # spots per side
TO_LL = Transformer.from_crs(27700, 4326, always_xy=True)

FSA = ('FSA food hygiene ratings', 'fsa')
GLX = ('GEOLYTIX Retail Points', 'dist_tesco_m')
META = {  # key: (button label, short noun, source, dictionary anchor, has names)
    'pub': ('A pub', 'pub', *FSA),
    'church': ('A listed church', 'listed church', 'Historic England listed buildings', 'dist_listed_buildings_m'),
    'takeaway_low': ('A takeaway rated 0 to 2 for hygiene', 'takeaway rated 0-2', *FSA),
    'takeaway_5': ('A takeaway rated 5 for hygiene', 'takeaway rated 5', *FSA),
    'greggs': ('Greggs', 'Greggs', *FSA), 'mcdonalds': ("McDonald's", "McDonald's", *FSA), 'costa': ('Costa', 'Costa', *FSA),
    'starbucks': ('Starbucks', 'Starbucks', *FSA), 'kfc': ('KFC', 'KFC', *FSA), 'subway': ('Subway', 'Subway', *FSA),
    'tesco': ('Tesco', 'Tesco', *GLX), 'sainsburys': ("Sainsbury's", "Sainsbury's", *GLX), 'aldi': ('Aldi', 'Aldi', *GLX),
    'lidl': ('Lidl', 'Lidl', *GLX), 'waitrose': ('Waitrose', 'Waitrose', *GLX), 'booths': ('Booths', 'Booths', *GLX),
    'm_and_s': ('M&S food', 'M&S', *GLX), 'iceland': ('Iceland', 'Iceland', *GLX), 'morrisons': ('Morrisons', 'Morrisons', *GLX),
    'asda': ('Asda', 'Asda', *GLX), 'coop': ('Co-op', 'Co-op', *GLX),
    'station': ('A railway station', 'station', 'DfT NaPTAN', 'dist_rail_stations_m'),
    'wind_farm': ('A wind farm', 'wind farm', 'DESNZ Renewable Energy Planning Database', 'dist_wind_farms_m'),
    'solar_farm': ('A solar farm', 'solar farm', 'DESNZ Renewable Energy Planning Database', 'dist_solar_farms_m'),
    'golf': ('A golf course', 'golf course', 'Sport England Active Places', 'active_places'),
    'pool': ('A swimming pool', 'swimming pool', 'Sport England Active Places', 'walk_swimming_pools_m'),
    'primary': ('A primary school', 'primary school', 'DfE Get Information about Schools', 'dist_primary_schools_m'),
    'gp': ("A GP surgery", 'GP surgery', 'NHS ODS', 'dist_gp_practices_m'),
}
for c, nm in [('wheat', 'wheat'), ('barley', 'barley'), ('oilseed_rape', 'oilseed rape'), ('maize', 'maize'), ('potatoes', 'potatoes'),
              ('sugar_beet', 'sugar beet'), ('oats', 'oats'), ('field_beans', 'field beans')]:
    META['crop_' + c] = (f'A field of {nm}', f'field of {nm}', 'RPA Crop Map of England 2025', f'share_crop_{c}_2km')

# (first, second): chosen for surprising or regional answers; England-only where a layer is
PAIRS = [('pub', 'church'), ('takeaway_low', 'takeaway_5'), ('crop_wheat', 'crop_barley'), ('aldi', 'lidl'),
         ('booths', 'waitrose'), ('tesco', 'sainsburys'), ('m_and_s', 'iceland'), ('greggs', 'mcdonalds'),
         ('costa', 'starbucks'), ('kfc', 'mcdonalds'), ('station', 'mcdonalds'), ('wind_farm', 'solar_farm'),
         ('golf', 'pool'), ('church', 'primary'), ('crop_potatoes', 'crop_sugar_beet'), ('crop_oilseed_rape', 'crop_maize'),
         ('crop_wheat', 'golf'), ('takeaway_low', 'mcdonalds'), ('takeaway_low', 'church'), ('gp', 'pub'),
         ('morrisons', 'asda'), ('waitrose', 'm_and_s'), ('crop_oats', 'crop_potatoes'), ('station', 'golf'),
         ('subway', 'greggs'), ('coop', 'station'), ('crop_sugar_beet', 'wind_farm'), ('pub', 'primary')]
ENG_ONLY = lambda k: k.startswith('crop_') or k == 'church'

L = layers.build(R)
for k in ['greggs', 'mcdonalds', 'costa', 'starbucks', 'kfc', 'subway']:
    L[k]['name'] = ''   # franchise names ('X Ltd t/a McDonalds') say nothing more
L = {k: v[np.isfinite(v[['e', 'n']].values).all(1)].reset_index(drop=True) for k, v in L.items()}
pc = pd.read_parquet(f'{R}/os_open/codepoint_open.parquet', columns=['postcode', 'easting', 'northing', 'country_code', 'admin_district_code'])
pc = pc[pc.country_code.isin(['E92000001', 'W92000004']) & (pc.easting > 0)].reset_index(drop=True)
P = pc[['easting', 'northing']].values.astype(float)
lad = pd.read_parquet(f'{R}/ons_boundaries/lad.parquet', columns=['lad26cd', 'lad26nm']).set_index('lad26cd').lad26nm
nap = pd.read_parquet(f'{R}/naptan/naptan_stops.parquet', columns=['localityname', 'status', 'easting', 'northing'])
nap = nap[(nap.status == 'active') & nap.easting.notna() & nap.localityname.notna()].reset_index(drop=True)
ntree = cKDTree(nap[['easting', 'northing']].values)
eng = (pc.country_code == 'E92000001').values
sq = (pc.easting // 5000).astype(int) * 1000 + (pc.northing // 5000).astype(int)
near = {}
for k in {x for p in PAIRS for x in p}:
    near[k] = cKDTree(L[k][['e', 'n']].values).query(P)

def ll(e, n):
    lo, la = TO_LL.transform(e, n); return [round(float(lo), 5), round(float(la), 5)]

meta = {'layers': {}, 'pairs': []}
rng = np.random.default_rng(20261211)
for a, b in PAIRS:
    m = eng if (ENG_ONLY(a) or ENG_ONLY(b)) else np.ones(len(pc), bool)
    da, ia = near[a]; db, ib = near[b]
    share = float((da[m] < db[m]).mean())
    ok = m & (np.maximum(da, db) >= 1.25 * np.minimum(da, db)) & (np.abs(da - db) >= 150)
    spots = []
    for side in (da < db, da > db):
        cand = np.flatnonzero(ok & side)
        # spread out: a random 5 km square, then a random postcode in it
        sqs = pd.Series(cand).groupby(sq.values[cand]).apply(list)
        pick = rng.choice(len(sqs), size=min(N_EACH, len(sqs)), replace=False)
        spots += [int(rng.choice(sqs.iloc[j])) for j in pick]
    rng.shuffle(spots)
    rows = []
    for i in spots:
        e, n = P[i]
        loc = nap.localityname[ntree.query([e, n])[1]]
        dist = lad.get(pc.admin_district_code[i], '')
        pa, pb = L[a].iloc[ia[i]], L[b].iloc[ib[i]]
        rows.append([*ll(e, n), pc.postcode[i].split(' ')[0] if ' ' in pc.postcode[i] else pc.postcode[i][:-3].strip(), loc, dist,
                     int(round(da[i])), int(round(db[i])), *ll(pa.e, pa.n), pa['name'][:60], *ll(pb.e, pb.n), pb['name'][:60]])
    pid = f'{a}-{b}'
    json.dump({'id': pid, 'cols': ['lng', 'lat', 'district', 'place', 'area', 'da', 'db', 'alng', 'alat', 'aname', 'blng', 'blat', 'bname'],
               'spots': rows}, open(f'{OUT}/{pid}.json', 'w'), separators=(',', ':'), ensure_ascii=False)
    meta['pairs'].append({'id': pid, 'a': a, 'b': b, 'where': 'England' if m.sum() < len(pc) else 'England and Wales',
                          'share_a': round(share, 3), 'n': len(rows)})
    print(f'{pid:32s} {share:5.1%} {len(rows)}')
for k in {x for p in PAIRS for x in p}:
    lab, noun, src, d = META[k]
    meta['layers'][k] = {'label': lab, 'noun': noun, 'source': src, 'dict': d, 'count': len(L[k])}
json.dump(meta, open(f'{OUT}/pairs.json', 'w'), indent=0, ensure_ascii=False)
