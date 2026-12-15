"""Point layers for the 'Closer to which?' game, from GeoData step-1 extracts. Returns {key: DataFrame(e, n, name)}."""
import re, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
from pyproj import Transformer
TO_BNG = Transformer.from_crs(4326, 27700, always_xy=True)

def _xy(df):
    df = df.copy()
    m = df.easting.isna() & df.get('latitude', pd.Series(index=df.index, dtype=float)).notna()
    if m.any():
        e, n = TO_BNG.transform(df.loc[m, 'longitude'].values, df.loc[m, 'latitude'].values)
        df.loc[m, 'easting'], df.loc[m, 'northing'] = e, n
    return df[df.easting.notna() & df.northing.notna()]

def pts(df, name):
    return pd.DataFrame({'e': df.easting.astype(float).values, 'n': df.northing.astype(float).values,
                         'name': (df[name] if name else pd.Series([''] * len(df))).fillna('').astype(str).values})

def title(s):
    s = s.title()
    return re.sub(r"(\w)'S\b", r"\1's", s)

def crop_cells(path, crops, grid=250, min_hex=4, min_prob=0.5):
    t = pq.read_table(path, columns=['easting', 'northing', 'crop', 'prob'])
    crop = t['crop'].cast('string')
    out = {}
    for c in crops:
        m = pc.and_(pc.equal(crop, c), pc.greater_equal(t['prob'], min_prob))
        s = t.filter(m)
        e = (s['easting'].to_numpy() // grid).astype(np.int64); n = (s['northing'].to_numpy() // grid).astype(np.int64)
        k = pd.DataFrame({'e': e, 'n': n}).value_counts()
        k = k[k >= min_hex].reset_index()
        out[c] = pd.DataFrame({'e': k.e * grid + grid / 2, 'n': k.n * grid + grid / 2, 'name': ''})
    return out

def build(root):
    L = {}
    f = _xy(pd.read_parquet(f'{root}/fsa/food_hygiene.parquet', columns=['businessname', 'businesstype', 'rating_numeric', 'easting', 'northing', 'latitude', 'longitude']))
    bn = f.businessname.fillna('').str.lower()
    notpub = bn.str.contains(r"\bclub\b|legion|casino|nightclub|student|\bunion\b|bowl|cricket|rugby|football|golf|sailing|yacht|theatre|cinema|stadium|racecourse|village hall|community|institute|\bltd\b|limited|\bplc\b|hotel|services|catering|events|festival|mobile|\bbar\b")
    L['pub'] = pts(f[(f.businesstype == 'Pub/bar/nightclub') & ~notpub], 'businessname')
    tk = f[f.businesstype == 'Takeaway/sandwich shop']
    L['takeaway_low'] = pts(tk[tk.rating_numeric <= 2], 'businessname')
    L['takeaway_5'] = pts(tk[tk.rating_numeric == 5], 'businessname')
    L['takeaway_ok'] = pts(tk[tk.rating_numeric >= 3], 'businessname')
    L['greggs'] = pts(f[bn.str.contains(r'\bgreggs\b')], 'businessname')
    L['mcdonalds'] = pts(f[bn.str.contains(r"\bmcdonald'?s\b") & f.businesstype.isin(['Restaurant/Cafe/Canteen', 'Takeaway/sandwich shop'])], 'businessname')
    L['costa'] = pts(f[bn.str.contains(r'\bcosta coffee\b|^costa\b')], 'businessname')
    L['starbucks'] = pts(f[bn.str.contains(r'\bstarbucks\b')], 'businessname')
    L['kfc'] = pts(f[bn.str.contains(r'\bkfc\b')], 'businessname')
    L['subway'] = pts(f[bn.str.contains(r'^subway\b') & ~bn.str.contains('station')], 'businessname')
    g = pd.read_parquet(f'{root}/geolytix/retail_points.parquet')
    g['label'] = g.store_name.fillna(g.fascia)
    for k, r in [('tesco', 'Tesco'), ('sainsburys', 'Sainsburys'), ('aldi', 'Aldi'), ('lidl', 'Lidl'), ('waitrose', 'Waitrose'),
                 ('booths', 'Booths'), ('m_and_s', 'Marks and Spencer'), ('iceland', 'Iceland'), ('morrisons', 'Morrisons'), ('asda', 'Asda')]:
        L[k] = pts(g[g.retailer == r], 'label')
    L['coop'] = pts(g[g.retailer.str.contains('Co-op', na=False)], 'label')
    lb = pd.read_parquet(f'{root}/historic_england/listed_buildings.parquet', columns=['name', 'easting', 'northing'])
    n = lb.name.fillna('').str.upper()
    church = (n.str.match(r'^(THE )?(PARISH )?CHURCH\b') | n.str.contains(r'\bPARISH CHURCH\b') | n.str.match(r'^(ST|SAINT)\.? [A-Z\' ]+ CHURCH\b')) \
        & ~n.str.contains(r'CHURCHYARD|TOMB|MONUMENT|WALL|GATE|LYCH|MEMORIAL|CROSS|HALL|COTTAGE|HOUSE|FARM|ROAD|STREET|LANE|SCHOOL|ROOM|BARN|RUIN|REMAINS|SITE OF|FORMER|HEADSTONE|CHEST|SUNDIAL|RAILING|STEPS|PIERS|BOUNDARY|URN|SLAB|GRAVE|VAULT|MAUSOLEUM|STONE|COFFIN|DRINKING|PUMP|BRIDGE|K6|KIOSK|INN\b|ARMS\b')
    c = lb[church].copy(); c['name'] = c.name.map(title)
    L['church'] = pts(c, 'name')
    L['windmill'] = pts(lb[n.str.contains(r'\bWINDMILL\b') & ~n.str.contains('HOUSE|COTTAGE|FARM|INN|LANE|BARN')].assign(name=lambda d: d.name.map(title)), 'name')
    naptan = pd.read_parquet(f'{root}/naptan/naptan_stops.parquet', columns=['commonname', 'stoptype', 'status', 'easting', 'northing'])
    rs = naptan[(naptan.stoptype == 'RLY') & (naptan.status == 'active')]
    L['station'] = pts(rs.assign(commonname=rs.commonname.str.replace(r' Rail Station$', ' station', regex=True)), 'commonname')
    r = pd.read_parquet(f'{root}/repd/repd_sites.parquet')
    r = r[r.status_group == 'built']
    L['wind_farm'] = pts(r[r.tech == 'wind_onshore'], 'site_name')
    L['solar_farm'] = pts(r[r.tech == 'solar_farm'], 'site_name')
    gf = pd.read_parquet(f'{root}/active_places/golf.parquet'); gf = gf[gf.facstatus.astype(str).str.contains('Operational', na=False)]
    L['golf'] = pts(gf, None)
    sp = pd.read_parquet(f'{root}/active_places/swimming_pools.parquet'); sp = sp[sp.facstatus.astype(str).str.contains('Operational', na=False)]
    L['pool'] = pts(sp, None)
    sc = pd.read_parquet(f'{root}/schools/schools.parquet')
    L['primary'] = pts(sc[sc.phaseofeducation_name == 'Primary'], 'establishmentname')
    L['secondary'] = pts(sc[sc.phaseofeducation_name == 'Secondary'], 'establishmentname')
    gp = pd.read_parquet(f'{root}/nhs_ods/gp_practices.parquet'); gp = gp[gp.status_code.astype(str).str.lower().str.startswith('a')]
    L['gp'] = pts(gp.assign(name=gp.name.map(title)), 'name')
    L.update({'crop_' + k: v for k, v in crop_cells(f'{root}/crome/crome_hex.parquet',
              ['wheat', 'barley', 'oilseed_rape', 'maize', 'potatoes', 'sugar_beet', 'orchards_nursery', 'field_beans', 'peas', 'vegetables', 'oats']).items()})
    return L
