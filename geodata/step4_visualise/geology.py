"""Geology map: the BGS 1:625,000 bedrock and superficial deposits on one page, with selectable layers.

Colour the map by rock type, by age, or show the superficial deposits; tick types on or off in the legend; add
fault lines; click anywhere for the named rock unit, its description and age. Polygons are merged by unit and
simplified as a coverage (no gaps or overlaps between neighbours), then written as one data file per layer.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from . import PAGE_CSS, tile_js

log = logging.getLogger(__name__)

ROCK = {   # colours loosely after BGS map conventions
    "Chalk": "#b9dc8f", "Limestone": "#5b9bd5", "Clay": "#a87b51", "Sand and gravel": "#f2e394",
    "Sandstone": "#eb9a55", "Mudstone and siltstone": "#d8a49b", "Slate and slaty mudstone": "#66778a",
    "Greywacke": "#9caa76", "Coal Measures": "#4a4a4a", "Schist and psammite": "#cda0dc", "Gneiss": "#8a5ca6",
    "Granite and other intrusions": "#e0505f", "Volcanic rocks": "#2f9c8c", "Other": "#cfcfcf"}
SUPER = {
    "Till (boulder clay)": "#d9c7a0", "Peat": "#5c3b29", "Alluvium": "#8fbde3", "River terrace deposits": "#bcd48f",
    "Glacial sand and gravel": "#f0cc5c", "Blown sand": "#fff0a0", "Marine and tidal deposits": "#62adb2",
    "Lake deposits": "#4b78bd", "Clay-with-flints": "#b5763f", "Other deposits": "#bdbdbd", "Not mapped": "#eeeeee"}
AGE = {   # International Chronostratigraphic Chart colours, youngest first
    "Neogene": "#ffe619", "Palaeogene": "#fd9a52", "Cretaceous": "#7fc64e", "Jurassic": "#34b2c9",
    "Triassic": "#812b92", "Permian": "#f04028", "Carboniferous": "#67a599", "Devonian": "#cb8c37",
    "Silurian": "#b3e1b6", "Ordovician": "#009270", "Cambrian": "#7fa056", "Neoproterozoic": "#feb342",
    "Mesoproterozoic": "#fdb462", "Palaeoproterozoic": "#f74370", "Archaean": "#f0047f", "Unknown": "#cfcfcf"}
AGE_MA = {"Neogene": "23-2.6", "Palaeogene": "66-23", "Cretaceous": "145-66", "Jurassic": "201-145",
          "Triassic": "252-201", "Permian": "299-252", "Carboniferous": "359-299", "Devonian": "419-359",
          "Silurian": "444-419", "Ordovician": "485-444", "Cambrian": "539-485", "Neoproterozoic": "1,000-539",
          "Mesoproterozoic": "1,600-1,000", "Palaeoproterozoic": "2,500-1,600", "Archaean": "4,000-2,500"}

TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Geology</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>__CSS__
html,body{height:100%} body{display:flex;flex-direction:column}
#bar{display:flex;gap:18px;align-items:center;padding:10px 26px;background:#fff;border-bottom:1px solid #ddd;flex-wrap:wrap;font-size:14px}
#bar select{font-size:14px;padding:4px} #map{flex:1}
.legend{background:#fff;padding:8px 10px;border-radius:6px;box-shadow:0 1px 4px #0003;font-size:12px;max-height:60vh;overflow:auto;min-width:200px}
.legend label{display:flex;align-items:center;gap:6px;margin:2px 0;cursor:pointer;white-space:nowrap}
.legend i{display:inline-block;width:14px;height:14px;border-radius:3px;border:1px solid #0002;flex:none}
.legend .lt{display:flex;gap:8px;margin:4px 0 6px;font-size:11.5px} .legend .lt a{cursor:pointer}
.legend .pc{color:#777;margin-left:auto;padding-left:8px}
.leaflet-popup-content{font-size:13px;line-height:1.45}
@media (max-width:760px){#bar{padding:8px 12px;gap:10px}.legend{max-height:40vh;min-width:0}
 .legend label{white-space:normal;line-height:1.25} .legend .pc,.legend .ma,.legend .lt span{display:none}}
</style></head><body>
<header><h1>Geology</h1><p>The rocks under Great Britain (and part of Northern Ireland) from the British Geological Survey's 1:625,000 map, grouped into simple
types. Choose a layer, tick types on and off in the key, and click the map for the rock's name and age. A regional
picture: boundaries can be a kilometre or more out, so don't use it for one street.</p></header>
<div id="bar"><label>Layer <select id="lay">
<option value="rock">Bedrock: rock type</option><option value="age">Bedrock: age</option>
<option value="sup">Superficial deposits (on top of the bedrock)</option></select></label>
<label><input type="checkbox" id="flt"> fault lines</label>
<label>opacity <input type="range" id="op" min="0.2" max="1" step="0.05" value="0.75" style="vertical-align:middle;width:90px"></label>
<label><input type="checkbox" id="bg" checked> background map</label><span id="note"></span></div>
<div id="map"></div>
<script>
const M = __META__;
window.GEO = {};
const map = L.map('map', {preferCanvas: true}).setView([54.6, -3.2], 6);
__TILES__
let tiles = null; map.eachLayer(l => { if (l instanceof L.TileLayer) tiles = l; });
const lay = document.getElementById('lay'), op = document.getElementById('op');
const off = {rock: new Set(), age: new Set(), sup: new Set(['Not mapped'])};   // 'not mapped' would look like data
let layer = null, faults = null;
const legend = L.control({position: 'bottomright'});
legend.onAdd = () => { const d = L.DomUtil.create('div', 'legend'); d.id = 'legend';
  L.DomEvent.disableClickPropagation(d); L.DomEvent.disableScrollPropagation(d); return d; };
legend.addTo(map);
// on phones a tap on the key folds it away (phone layout): not when the tap is on one of its rows
window.addEventListener('click', e => { if (e.target.closest('#legend label, #legend .lt')) e.stopPropagation(); }, true);
const fileOf = k => k === 'sup' ? 'superficial' : 'bedrock';
const keyOf = (k, p) => k === 'rock' ? p.c : k === 'age' ? p.a : p.c;
function style(f) {
  const k = lay.value, v = keyOf(k, f.properties), hide = off[k].has(v);
  return {fillColor: M.colours[k][v] || '#ccc', fillOpacity: hide ? 0 : +op.value, weight: 0, stroke: false};
}
const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
function popup(p) {
  if (lay.value === 'sup') return '<b>' + esc(p.u) + '</b><br>' + esc(p.c) + (p.r ? '<br>Material: ' + esc(p.r) : '');
  return '<b>' + esc(p.u) + '</b><br>Type: ' + esc(p.c) + '<br>' + esc(p.r) + '<br>Age: ' + esc(p.p) +
    (p.m ? ' (from about ' + Number(p.m).toLocaleString('en-GB') + ' million years ago)' : '');
}
function draw() {
  const k = lay.value, D = window.GEO[fileOf(k)]; if (!D) return;
  if (layer) map.removeLayer(layer);
  layer = L.geoJSON(D, {style, onEachFeature: (f, l) => l.on('click', e => {
    if (!off[k].has(keyOf(k, f.properties))) L.popup().setLatLng(e.latlng).setContent(popup(f.properties)).openOn(map); })}).addTo(map);
  if (faults) faults.bringToFront();
  drawLegend();
}
function drawLegend() {
  const k = lay.value, sh = M.share[k];
  const rows = Object.keys(M.colours[k]).filter(c => sh[c] !== undefined).map(c =>
    '<label><input type="checkbox" data-c="' + esc(c) + '"' + (off[k].has(c) ? '' : ' checked') + '><i style="background:' +
    M.colours[k][c] + '"></i>' + esc(c) + (k === 'age' && M.age_ma[c] ? ' <span class="ma" style="color:#777">' + M.age_ma[c] + ' Ma</span>' : '') +
    '<span class="pc">' + sh[c] + '%</span></label>').join('');
  const title = {rock: 'Rock type', age: 'Age of the bedrock', sup: 'Superficial deposits'}[k];
  document.getElementById('legend').innerHTML = '<b>' + title + '</b><div class="lt"><a id="all">show all</a><a id="none">hide all</a>' +
    '<span style="color:#777">% of mapped area</span></div>' + rows;
  document.querySelectorAll('#legend input').forEach(cb => cb.onchange = () => {
    cb.checked ? off[k].delete(cb.dataset.c) : off[k].add(cb.dataset.c); restyle(); });
  document.getElementById('all').onclick = () => { off[k].clear(); restyle(); drawLegend(); };
  document.getElementById('none').onclick = () => { Object.keys(M.colours[k]).forEach(c => off[k].add(c)); restyle(); drawLegend(); };
}
function restyle() { if (layer) layer.setStyle(style); setHash(); }
function setHash() {
  const h = 'layer=' + lay.value + (document.getElementById('flt').checked ? '&faults=1' : '') +
    (off[lay.value].size ? '&off=' + [...off[lay.value]].map(encodeURIComponent).join(',') : '');
  history.replaceState(null, '', '#' + h);
}
function load(name, then) {
  if (window.GEO[name]) return then();
  document.getElementById('note').textContent = 'loading...';
  const s = document.createElement('script'); s.src = 'geology_data/' + name + '.js';
  s.onload = () => { document.getElementById('note').textContent = ''; then(); };
  s.onerror = () => alert('Could not load geology_data/' + name + '.js - run 04_visualise.py'); document.body.appendChild(s);
}
lay.onchange = () => { load(fileOf(lay.value), draw); setHash(); };
op.oninput = restyle;
document.getElementById('flt').onchange = e => {
  if (!e.target.checked) { if (faults) map.removeLayer(faults); setHash(); return; }
  load('faults', () => { faults = faults || L.geoJSON(window.GEO.faults, {style: {color: '#222', weight: 1, opacity: 0.7}, interactive: false});
    faults.addTo(map); setHash(); });
};
document.getElementById('bg').onchange = e => { if (tiles) e.target.checked ? tiles.addTo(map) : map.removeLayer(tiles); };
const H = Object.fromEntries(location.hash.slice(1).split('&').filter(Boolean).map(kv => kv.split('=')));
if (H.layer && off[H.layer]) lay.value = H.layer;
if (H.off) H.off.split(',').forEach(c => off[lay.value].add(decodeURIComponent(c)));
if (H.faults) { document.getElementById('flt').checked = true; document.getElementById('flt').onchange({target: {checked: true}}); }
load(fileOf(lay.value), draw);
</script></body></html>"""


def _features(gdf, props: dict, tol: float, dec: int = 3) -> dict:
    """GeoJSON (WGS84) of polygons merged by the property columns and simplified as a coverage."""
    import shapely
    keys = list(props.values())
    g = gdf.dissolve(by=keys, as_index=False)
    geoms = g.geometry.values
    try:   # keeps shared edges shared, so no slivers open between neighbours
        geoms = shapely.coverage_simplify(shapely.make_valid(geoms), tol)
    except Exception as e:   # noqa: BLE001 - older GEOS: plain simplify
        log.info("geology: coverage simplify unavailable (%s) - simplifying polygons one by one", e)
        geoms = shapely.simplify(geoms, tol, preserve_topology=True)
    g = g.set_geometry(geoms)
    g = g[~(g.geometry.is_empty | g.geometry.isna())].to_crs(4326)
    g["geometry"] = shapely.set_precision(g.geometry.values, 10 ** -dec)
    g = g[~g.geometry.is_empty]
    out = json.loads(g[keys + ["geometry"]].rename(columns={v: k for k, v in props.items()}).to_json(drop_id=True))
    for f in out["features"]:
        f["properties"] = {k: v for k, v in f["properties"].items() if v is not None and v == v}
    return out


def _shares(gdf, col) -> dict:
    a = gdf.area.groupby(gdf[col]).sum()
    return {k: round(float(v) * 100 / float(a.sum()), 1) for k, v in a.items()}


def build_geology(data_dir: Path, out_dir: Path, cfg: dict) -> Path | None:
    import geopandas as gpd
    src = data_dir / "1_extract" / "bgs_geology"
    if not (src / "bedrock.parquet").exists():
        log.warning("geology: bgs_geology missing - run 01_extract.py --only bgs_geology")
        return None
    tol = float(cfg.get("simplify_m", 150))
    gd = out_dir / "geology_data"
    gd.mkdir(parents=True, exist_ok=True)
    b = gpd.read_parquet(src / "bedrock.parquet")
    s = gpd.read_parquet(src / "superficial.parquet")
    share = {"rock": _shares(b, "geol_class"), "age": _shares(b, "age_group"), "sup": _shares(s, "superficial_class")}
    data = {
        "bedrock": _features(b, {"c": "geol_class", "u": "unit", "r": "rock", "p": "period", "a": "age_group", "m": "age_ma"}, tol),
        "superficial": _features(s, {"c": "superficial_class", "u": "deposit", "r": "material"}, tol),
    }
    f = gpd.read_parquet(src / "faults.parquet")
    import shapely
    f = f.set_geometry(shapely.simplify(f.geometry.values, tol)).to_crs(4326)
    f["geometry"] = shapely.set_precision(f.geometry.values, 1e-3)
    data["faults"] = json.loads(f[["geometry"]].to_json(drop_id=True))
    for name, d in data.items():
        (gd / f"{name}.js").write_text(f"window.GEO[{json.dumps(name)}]=" + json.dumps(d, separators=(",", ":"),
                                       ensure_ascii=False) + ";", encoding="utf-8")
    meta = {"colours": {"rock": ROCK, "age": AGE, "sup": SUPER}, "share": share, "age_ma": AGE_MA}
    attr = 'Geology: Contains British Geological Survey materials &copy; UKRI (OGL)'
    page = (TEMPLATE.replace("__CSS__", PAGE_CSS).replace("__TILES__", tile_js("light", attr))
            .replace("__META__", json.dumps(meta, ensure_ascii=False)))
    out = out_dir / "geology.html"
    out.write_text(page, encoding="utf-8")
    size = {p.stem: round(p.stat().st_size / 1e6, 1) for p in gd.glob("*.js")}
    log.info("wrote   %s (data files, MB: %s)", out.name, size)
    return out
