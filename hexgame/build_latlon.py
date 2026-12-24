"""Build data for the shared latitude/longitude cities game.

Usage: python build_latlon.py <natural-earth geojson dir> <out data.js>
Needs ne_10m_populated_places_simple.geojson (as pp.geojson) and
ne_50m_admin_0_countries.geojson from github.com/nvkelso/natural-earth-vector (public domain).
"""
import json, math, sys
from shapely.geometry import shape, mapping

src, out = sys.argv[1], sys.argv[2]
pp = [f['properties'] for f in json.load(open(f'{src}/pp.geojson'))['features']]

# Key world cities: (NE name, NE country, display name or None)
WORLD = """Dublin|Ireland;Cork|Ireland;Galway|Ireland;Amsterdam|Netherlands;Rotterdam|Netherlands;The Hague|Netherlands;
Brussels|Belgium;Antwerpen|Belgium|Antwerp;Luxembourg|Luxembourg;Cologne|Germany;Frankfurt|Germany;Hamburg|Germany;Berlin|Germany;
Munich|Germany;Bremen|Germany;Hanover|Germany;Dresden|Germany;Leipzig|Germany;Prague|Czechia;Kraków|Poland;Warsaw|Poland;
Gdańsk|Poland;Wrocław|Poland;Kyiv|Ukraine;Lviv|Ukraine;Kharkiv|Ukraine;Minsk|Belarus;Moscow|Russia;St. Petersburg|Russia|St Petersburg;
Kazan|Russia;Kaliningrad|Russia;København|Denmark|Copenhagen;Århus|Denmark|Aarhus;Oslo|Norway;Bergen|Norway;Stavanger|Norway;
Stockholm|Sweden;Göteborg|Sweden|Gothenburg;Malmö|Sweden;Helsinki|Finland;Tallinn|Estonia;Riga|Latvia;Vilnius|Lithuania;
Paris|France;Lille|France;Rouen|France;Le Havre|France;Caen|France;Rennes|France;Nantes|France;Brest|France;Bordeaux|France;
Toulouse|France;Lyon|France;Marseille|France;Madrid|Spain;Barcelona|Spain;Valencia|Spain;Seville|Spain;Málaga|Spain;Bilbao|Spain;
Zaragoza|Spain;Granada|Spain;Lisbon|Portugal;Porto|Portugal;Gibraltar|United Kingdom;Rome|Italy;Milan|Italy;Vienna|Austria;
Budapest|Hungary;Zürich|Switzerland|Zurich;Geneva|Switzerland;Reykjavík|Iceland|Reykjavik;
Novosibirsk|Russia;Omsk|Russia;Yekaterinburg|Russia;Irkutsk|Russia;Krasnoyarsk|Russia;Nur-Sultan|Kazakhstan|Astana;
Petropavlovsk Kamchatskiy|Russia|Petropavlovsk-Kamchatsky;Magadan|Russia;Ulan Ude|Russia|Ulan-Ude;Chita|Russia;Ulaanbaatar|Mongolia;
Harbin|China;Beijing|China;Vladivostok|Russia;Sapporo|Japan;Tokyo|Japan;Seoul|South Korea;Almaty|Kazakhstan;Tashkent|Uzbekistan;
Calgary|Canada;Edmonton|Canada;Saskatoon|Canada;Regina|Canada;Winnipeg|Canada;Vancouver|Canada;Seattle|United States of America;
Toronto|Canada;Montréal|Canada|Montreal;Québec|Canada|Quebec City;St. John's|Canada|St John's;Ottawa|Canada;
New York|United States of America;Boston|United States of America;Chicago|United States of America;Juneau|United States of America;
Anchorage|United States of America;Minneapolis|United States of America;Portland|United States of America;Halifax|Canada;
Accra|Ghana;Kumasi|Ghana;Tamale|Ghana;Lomé|Togo;Ouagadougou|Burkina Faso;Bamako|Mali;Timbuktu|Mali;Gao|Mali;Abidjan|Ivory Coast;
Yamoussoukro|Ivory Coast;Rabat|Morocco;Casablanca|Morocco;Marrakesh|Morocco;Fez|Morocco;Tangier|Morocco;Algiers|Algeria;Oran|Algeria;
Tunis|Tunisia;Lagos|Nigeria;Dakar|Senegal;Niamey|Niger;Freetown|Sierra Leone;Monrovia|Liberia;Nouakchott|Mauritania;Cotonou|Benin;
Las Palmas|Spain;Funchal|Portugal"""
COUNTRY = {'United States of America': 'USA', 'Ivory Coast': "Côte d'Ivoire"}
# Not in Natural Earth: (name, country, lat, lon)
MANUAL_WORLD = [('Goose Bay', 'Canada', 53.30, -60.42), ('Fort McMurray', 'Canada', 56.73, -111.38)]

def find(name, country):
    c = [p for p in pp if p['adm0name'] == country and name in (p['name'], p['nameascii'], p['namealt'])]
    if not c and country == 'United Kingdom':
        c = [p for p in pp if name in (p['name'], p['nameascii'])]
    return max(c, key=lambda p: p['pop_max']) if c else None

world, missing = [], []
for item in WORLD.replace('\n', '').split(';'):
    parts = item.split('|'); name, ctry = parts[0], parts[1]; disp = parts[2] if len(parts) > 2 else name
    p = find(name, ctry)
    if not p: missing.append(item); continue
    world.append(dict(n=disp, c=COUNTRY.get(ctry, ctry), la=round(p['latitude'], 3), lo=round(p['longitude'], 3)))
for n, c, la, lo in MANUAL_WORLD:
    world.append(dict(n=n, c=c, la=la, lo=lo))
if missing: print('MISSING', missing)

# UK places: Natural Earth GBR places plus town centres added by hand
uk = [dict(n=p['name'].replace('Stoke', 'Stoke-on-Trent').replace('Londonderry/Derry', 'Derry/Londonderry'),
           la=round(p['latitude'], 3), lo=round(p['longitude'], 3), p=int(p['pop_max'])) for p in pp if p['adm0_a3'] == 'GBR']
MANUAL_UK = """Milton Keynes 52.04 -0.76 230000;Northampton 52.24 -0.90 225000;Derby 52.92 -1.48 260000;Wolverhampton 52.59 -2.13 250000;
Swindon 51.56 -1.78 180000;Lincoln 53.23 -0.54 100000;Gloucester 51.86 -2.24 130000;Worcester 52.19 -2.22 100000;Preston 53.76 -2.70 140000;
Lancaster 54.05 -2.80 50000;Stirling 56.12 -3.94 37000;Bangor 53.23 -4.13 18000;Aberystwyth 52.41 -4.08 19000;Canterbury 51.28 1.08 55000;
Colchester 51.89 0.90 130000;Lowestoft 52.48 1.75 70000;Great Yarmouth 52.61 1.73 40000;Truro 50.26 -5.05 20000;Hereford 52.06 -2.72 60000;
Shrewsbury 52.71 -2.75 75000;Stornoway 58.21 -6.39 8000;Oban 56.41 -5.47 8000;Thurso 58.59 -3.52 7000;Kendal 54.33 -2.75 29000;
Whitby 54.49 -0.61 13000;Barrow-in-Furness 54.11 -3.23 56000;Holyhead 53.31 -4.63 11000;Fishguard 51.99 -4.98 5000;Weymouth 50.61 -2.46 53000;
Hastings 50.85 0.57 90000;Margate 51.39 1.38 60000;Newry 54.18 -6.34 27000;Enniskillen 54.34 -7.64 14000;Portree 57.41 -6.19 2500;
Elgin 57.65 -3.32 24000;Peterhead 57.51 -1.78 19000;Fraserburgh 57.69 -2.00 13000;Lowther Hills 0 0 0"""
for item in MANUAL_UK.replace('\n', '').split(';'):
    *nm, la, lo, pop = item.split()
    if int(pop): uk.append(dict(n=' '.join(nm), la=float(la), lo=float(lo), p=int(pop)))
uk.sort(key=lambda u: -u['p'])

UK_LAT, UK_LON, TOL = (49.86, 60.86), (-8.2, 1.77), 0.2
rounds = []
for wi, w in enumerate(world):
    if w['c'] == 'United Kingdom': continue
    for ax in ('la', 'lo'):
        lo_, hi_ = UK_LAT if ax == 'la' else UK_LON
        if not lo_ - TOL <= w[ax] <= hi_ + TOL: continue
        cand = [(abs(u[ax] - w[ax]), ui) for ui, u in enumerate(uk) if abs(u[ax] - w[ax]) <= TOL]
        # bigger places first, but keep the three best
        cand.sort(key=lambda t: (-uk[t[1]]['p'] * (1.5 - t[0] / TOL)))
        if cand: rounds.append([wi, ax, [ui for _, ui in cand[:3]]])

# Countries, simplified and quantised to 0.01 degrees
cs = json.load(open(f'{src}/ne_50m_admin_0_countries.geojson'))['features']
countries = []
for f in cs:
    g = shape(f['geometry']).simplify(0.04, preserve_topology=True)
    m = mapping(g); polys = m['coordinates'] if m['type'] == 'MultiPolygon' else [m['coordinates']]
    q = []
    for poly in polys:
        rings = []
        for r in poly:
            pts = []
            for x, y in r:
                pt = [round(x * 100), round(y * 100)]
                if not pts or pts[-1] != pt: pts.append(pt)
            if len(pts) >= 4: rings.append(pts)
        if rings: q.append(rings)
    countries.append([f['properties']['NAME'], q])

data = dict(world=world, uk=uk, rounds=rounds, countries=countries)
s = json.dumps(data, separators=(',', ':'), ensure_ascii=False)
open(out, 'w', encoding='utf-8').write('window.LATLON=' + s + ';\n')
print(len(world), 'world', len(uk), 'uk', len(rounds), 'rounds', sum(r[1] == 'lo' for r in rounds), 'lon', len(s) // 1024, 'KB')
for r in rounds: print(world[r[0]]['n'], r[1], [uk[i]['n'] for i in r[2]])
