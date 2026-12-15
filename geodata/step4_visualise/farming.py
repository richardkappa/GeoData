"""Farming map: what is grown where in England (CROME) and farm statistics by county for the whole UK.

Two kinds of layer on one page:
* Crop map layers (England): the Crop Map of England summed to 1 km squares and drawn as images in the web map's
  projection (one PNG per layer, so the page stays light). Click a square for its land use; the numbers come from
  small data files, one per 50 km square, loaded when clicked.
* Farm survey layers (UK): the June farm surveys, coloured by eighths (quantiles) like the choropleth page. Wales is
  2019, the other nations 2025. They are shown by ceremonial county (OS Boundary-Line; Northern Ireland: the six
  counties): council figures are split between counties by area and summed.
Layers are ticked on and off in a side panel and stack in the order ticked, each with its own opacity.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from . import PAGE_CSS, SCALE_JS, tile_js

log = logging.getLogger(__name__)

# land use classes for the "main land use" layer: the crops listed in the config, then these
OTHER_CLASSES = {
    "other_crops": ("Other crops", "#c2a5cf"),
    "grassland": ("Grass (permanent and leys)", "#cfe6a8"),
    "woodland": ("Trees, scrub and orchards", "#3e7d48"),
    "other": ("Other (bare, built, water, heath, fallow)", "#d9d9d9"),
}
CROP_COLOURS = {"wheat": "#c8961e", "barley": "#f3de8a", "oats": "#a67c52", "oilseed_rape": "#ffe11a",
                "maize": "#e8762b", "field_beans": "#6b8e23", "peas": "#9fd36b", "potatoes": "#8c5a9e",
                "sugar_beet": "#d6457a", "linseed": "#5b8fd9", "rye": "#7a5230", "triticale": "#b5a642",
                "vegetables": "#e05a47", "clover_lucerne": "#48b39b"}
PAL = ["#440154", "#46327e", "#365c8d", "#277f8e", "#1fa187", "#4ac16d", "#a0da39", "#fde725"]   # as SCALE_JS
CROP_BREAKS = [1, 2, 5, 10, 20, 30, 50]          # % of the square: 8 classes, 0 = not drawn
BROAD_BREAKS = [10, 20, 30, 40, 50, 60, 75]      # grassland / arable / farmed (% of the square)

TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Farming</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/proj4js/2.11.0/proj4.js"></script>
<style>__CSS__
html,body{height:100%} body{display:flex;flex-direction:column}
#main{flex:1;display:flex;min-height:0} #map{flex:1}
#side{width:290px;overflow:auto;background:#fff;border-left:1px solid #ddd;padding:10px 14px;font-size:13px}
.sideh{font-size:11px;font-weight:700;color:#2e7d4f;text-transform:uppercase;letter-spacing:.05em}
#side h3.sideh{margin:14px 0 4px} #side .hint{font-size:12px;color:#666;margin:2px 0 6px}
#side label{display:block;margin:3px 0;cursor:pointer;line-height:1.3}
#side .lop{display:none;margin:0 0 6px 22px;font-size:11.5px;color:#666} #side .lop.on{display:flex;align-items:center;gap:6px}
#side .lop input{width:110px;min-width:0;flex:0 1 auto}
.allnone{float:right} .allnone button{font-size:11px;padding:1px 7px;margin-left:4px;cursor:pointer;border:1px solid #bbb;border-radius:3px;background:#f4f4f4}
#note{font-size:12px;color:#666}
.legend{background:#fff;padding:8px 10px;border-radius:6px;box-shadow:0 1px 4px #0003;font-size:12px;max-height:60vh;overflow:auto;min-width:190px;max-width:300px;line-height:1.5}
.legend i{display:inline-block;width:14px;height:14px;border-radius:3px;border:1px solid #0002;margin-right:6px;vertical-align:-2px}
.legend .pc{color:#777;float:right;padding-left:10px} .legend .lg+.lg{border-top:1px solid #ddd;margin-top:6px;padding-top:6px}
.legend .lg:empty{display:none}
.leaflet-image-layer{image-rendering:pixelated}
.leaflet-popup-content{font-size:13px;line-height:1.45} .leaflet-popup-content table{border-collapse:collapse}
.leaflet-popup-content td{padding:0 6px 0 0} .leaflet-popup-content td+td{text-align:right}
.leaflet-popup-content hr{border:0;border-top:1px solid #ddd;margin:6px 0}
@media (max-width:760px){.legend{max-height:40vh;min-width:0} #layers h3,#layers .hint{column-span:all} #side .lop{margin-left:4px;break-inside:avoid}}
</style></head><body>
<header><h1>Farming</h1><p>What is grown where, and where the animals are. The crop map layers cover <b>England only</b>:
the Rural Payments Agency's Crop Map of England (__YEAR__), made from satellite images, summed to 1 km squares. The farm
survey layers cover the <b>whole UK</b> by ceremonial county (Northern Ireland: its six counties), estimated from council figures: June 2025 surveys for England, Scotland and Northern Ireland, and
2019 for Wales (the latest Welsh figures below national level). Tick layers on and off in the panel (the last one
ticked goes on top, each with its own opacity) and click the map for the numbers.</p></header>
<div id="main"><div id="map"></div><div id="side"><b class="sideh">Map layers</b>
<span class="allnone"><button type="button" id="none">Clear all</button></span>
<div id="layers"></div>
<h3 class="sideh">Background map</h3><label><input type="checkbox" id="bg" checked> show the background map</label>
<div id="note"></div></div></div>
<script>
__SCALE__
const M = __META__;
window.FARM = {}; window.FT = {};
proj4.defs('EPSG:27700', '+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.9996012717 +x_0=400000 +y_0=-100000 +ellps=airy ' +
  '+towgs84=446.448,-125.157,542.06,0.15,0.247,0.842,-20.489 +units=m +no_defs');
const map = L.map('map', {preferCanvas: true}).setView([54.4, -3.0], 6);
__TILES__
let tiles = null; map.eachLayer(l => { if (l instanceof L.TileLayer) tiles = l; });
const on = [];                 // ticked layers, bottom to top
const objs = {}, scales = {}, opac = {};
let hit = null;                // council under the last click
const legend = L.control({position: 'bottomright'});
legend.onAdd = () => { const d = L.DomUtil.create('div', 'legend'); d.id = 'legend';
  L.DomEvent.disableClickPropagation(d); L.DomEvent.disableScrollPropagation(d); return d; };
legend.addTo(map);
const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const num = (v, d) => v === null || v === undefined ? '–' : Number(v).toLocaleString('en-GB', {maximumFractionDigits: d === undefined ? 1 : d});
function load(src, test, then) {
  if (test()) return then();
  const n = document.getElementById('note'); n.textContent = 'loading...';
  const s = document.createElement('script'); s.src = src;
  s.onload = () => { n.textContent = ''; then(); };
  s.onerror = () => { n.textContent = 'could not load ' + src; };
  document.body.appendChild(s);
}
// the panel: one tick box per layer, grouped; an opacity slider shows under each ticked layer
let h = '';
M.groups.forEach(g => {
  h += '<h3 class="sideh">' + esc(g.label) + '</h3>' + (g.hint ? '<div class="hint">' + esc(g.hint) + '</div>' : '');
  g.keys.forEach(k => { opac[k] = M.layers[k].kind === 'crop' ? 0.85 : 0.75;
    h += '<label><input type="checkbox" data-k="' + k + '"> ' + esc(M.layers[k].label) + '</label>' +
      '<div class="lop" data-k="' + k + '">opacity <input type="range" min="0.1" max="1" step="0.05" value="' + opac[k] + '" data-k="' + k + '"></div>'; });
});
document.getElementById('layers').innerHTML = h;
document.querySelectorAll('#layers input[type=checkbox]').forEach(cb => cb.onchange = () => cb.checked ? add(cb.dataset.k) : remove(cb.dataset.k));
document.querySelectorAll('#layers input[type=range]').forEach(r => r.oninput = () => { opac[r.dataset.k] = +r.value; restyle(r.dataset.k); });
document.getElementById('none').onclick = () => [...on].forEach(remove);
// each layer has its own pane, so the stacking follows the order layers were ticked
function pane(k) {
  const n = 'p_' + k;
  if (!map.getPane(n)) { const p = map.createPane(n); if (M.layers[k].kind === 'crop') p.style.pointerEvents = 'none'; }
  return n;
}
function restack() { on.forEach((k, i) => map.getPane('p_' + k).style.zIndex = 401 + i); }
function councilStyle(k) {
  const key = M.layers[k].key;
  return f => { const c = scales[k].col(f.properties[key]);
    return {fillColor: c || '#000', fillOpacity: c ? opac[k] : 0, color: '#555', weight: 0.4, opacity: Math.min(1, opac[k] + 0.2)}; };
}
function restyle(k) {
  if (!objs[k]) return;
  if (M.layers[k].kind === 'crop') objs[k].setOpacity(opac[k]); else objs[k].setStyle(councilStyle(k));
}
function add(k) {
  if (!M.layers[k] || on.includes(k)) return;
  on.push(k); const l = M.layers[k], p = pane(k); restack();
  if (l.kind === 'crop') {
    objs[k] = L.imageOverlay('farming_data/' + l.png, M.bounds, {opacity: opac[k], interactive: false, pane: p}).addTo(map);
    changed();
  } else {
    changed();
    load('farming_data/areas.js', () => window.FARM.areas, () => {
      if (!on.includes(k) || objs[k]) return;
      const D = window.FARM.areas;
      scales[k] = makeScale(D.features.map(f => f.properties[l.key]), {});
      objs[k] = L.geoJSON(D, {pane: p, renderer: L.canvas({pane: p}), style: councilStyle(k),
        onEachFeature: (f, ly) => ly.on('click', () => { hit = f.properties; })}).addTo(map);
      changed();
    });
  }
}
function remove(k) {
  const i = on.indexOf(k); if (i < 0) return;
  on.splice(i, 1); if (objs[k]) map.removeLayer(objs[k]); delete objs[k]; restack(); changed();
}
function changed() {
  document.querySelectorAll('#layers input[type=checkbox]').forEach(cb => cb.checked = on.includes(cb.dataset.k));
  document.querySelectorAll('#layers .lop').forEach(d => d.classList.toggle('on', on.includes(d.dataset.k)));
  // key: the top layer first
  document.getElementById('legend').innerHTML = on.length ? [...on].reverse().map(k => {
    const l = M.layers[k];
    if (l.kind === 'crop') return '<div class="lg"><b>' + esc(l.label) + '</b><br>' + l.rows.map(r =>
      '<i style="background:' + r[0] + '"></i>' + esc(r[1]) + (r[2] !== undefined ? '<span class="pc">' + r[2] + '%</span>' : '')).join('<br>') +
      (l.legend_note ? '<br><span style="color:#777">' + esc(l.legend_note) + '</span>' : '') + '</div>';
    return scales[k] ? '<div class="lg">' + legendHtml(esc(l.label), scales[k],
      '<br><span style="color:#777">Ceremonial counties, estimated from council figures split by area.' +
      '<br>blank: suppressed (fewer than 5 farms) or not published' +
      (l.note ? '<br>' + esc(l.note) : '') + '</span>') + '</div>' : '';
  }).join('') : '<span style="color:#777">No layers: tick some in the panel</span>';
  history.replaceState(null, '', '#layers=' + on.join(','));
}
function councilHtml(p) {
  const act = on.filter(k => M.layers[k].kind === 'survey');
  const county = p.area_kind === 'county';
  return '<b>' + esc(p.name) + '</b> (' + (county ? 'county, ' : '') + esc(p.nation) + ', June ' + esc(p.year) + ')<br>' +
    act.map(k => '<b>' + esc(M.layers[k].label) + ': ' + num(p[M.layers[k].key], 2) + '</b>').join('<br>') +
    '<table>' + M.popup_rows.map(([k, lab, d]) => '<tr><td>' + esc(lab) + '</td><td>' + num(p[k], d) + '</td></tr>').join('') + '</table>' +
    (county ? '<span style="color:#777">Estimated from councils, split by area: ' + esc(p.parts) + '</span>' : '');
}
function cropHtml(c, ix, iy) {
  let h = '<b>1 km square ' + ix + ', ' + iy + '</b><br>';
  if (!c) return h + 'Not on the crop map (outside England, or the sea)';
  return h + 'Main land use: <b>' + esc(M.classes[c[0]][0]) + '</b><table>' +
    M.cell_cols.map((lab, i) => c[i + 1] ? '<tr><td>' + esc(lab) + '</td><td>' + c[i + 1] + '%</td></tr>' : '').join('') + '</table>' +
    '<span style="color:#777">% of the square\\'s land, Crop Map of England ' + M.year + '</span>';
}
// one popup for everything under the click: the 1 km square (crop layers) and the council (survey layers)
map.on('click', e => setTimeout(() => {
  const p = hit; hit = null;
  const council = p && on.some(k => M.layers[k].kind === 'survey') ? councilHtml(p) : '';
  if (!on.some(k => M.layers[k].kind === 'crop')) {
    if (council) L.popup().setLatLng(e.latlng).setContent(council).openOn(map);
    return;
  }
  const [x, y] = proj4('EPSG:4326', 'EPSG:27700', [e.latlng.lng, e.latlng.lat]);
  const ix = Math.floor(x / 1000), iy = Math.floor(y / 1000), t = Math.floor(x / M.tile_m) + '_' + Math.floor(y / M.tile_m);
  load('farming_data/t/' + t + '.js', () => t in window.FT, () => {
    const c = (window.FT[t] || {})[ix + '_' + iy];
    const crop = c || !council ? cropHtml(c, ix, iy) : '';
    L.popup().setLatLng(e.latlng).setContent([crop, council].filter(Boolean).join('<hr>')).openOn(map);
  });
}, 0));
document.getElementById('bg').onchange = e => { if (tiles) e.target.checked ? tiles.addTo(map) : map.removeLayer(tiles); };
// #layers=main,cattle (bottom to top); old links use #layer=key
const H = Object.fromEntries(location.hash.slice(1).split('&').filter(Boolean).map(kv => kv.split('=')));
const start = (H.layers !== undefined ? H.layers : H.layer || 'main').split(',').filter(k => M.layers[k]);
start.forEach(add);
if (!start.length) changed();
</script></body></html>"""


def _mercator_grid(bounds_ll, px_m):
    """Pixel centres (lon, lat) of an image covering bounds_ll = (w, s, e, n) in Web Mercator at px_m metres."""
    R = 6378137.0
    w, s, e, n = bounds_ll
    x0, x1 = np.radians(w) * R, np.radians(e) * R
    y0, y1 = R * np.log(np.tan(np.pi / 4 + np.radians(s) / 2)), R * np.log(np.tan(np.pi / 4 + np.radians(n) / 2))
    nx, ny = int(np.ceil((x1 - x0) / px_m)), int(np.ceil((y1 - y0) / px_m))
    x1, y1 = x0 + nx * px_m, y0 + ny * px_m
    xs = x0 + (np.arange(nx) + 0.5) * px_m
    ys = y1 - (np.arange(ny) + 0.5) * px_m              # row 0 = north
    lon = np.degrees(xs / R)
    lat = np.degrees(2 * np.arctan(np.exp(ys / R)) - np.pi / 2)
    lat_n = np.degrees(2 * np.arctan(np.exp(y1 / R)) - np.pi / 2)
    lat_s = np.degrees(2 * np.arctan(np.exp(y0 / R)) - np.pi / 2)
    return lon, lat, [[lat_s, w], [lat_n, np.degrees(x1 / R)]]


def _png(idx: np.ndarray, colours: list[str], path: Path):
    """Palette PNG: index 0 transparent, 1.. = colours."""
    from PIL import Image
    im = Image.fromarray(idx.astype("uint8"), mode="P")
    pal = [0, 0, 0]
    for c in colours:
        pal += [int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]
    im.putpalette(pal + [0] * (768 - len(pal)))
    im.save(path, optimize=True, transparency=0)


def _bins(v: np.ndarray, breaks) -> np.ndarray:
    """1.. len(breaks)+1 by breaks; 0 where v is missing or 0."""
    k = np.searchsorted(np.asarray(breaks, dtype="f8"), v, side="left") + 1
    return np.where(np.isfinite(v) & (v > 0), k, 0)


def _range_rows(breaks, colours, unit="%"):
    edges = [0] + list(breaks)
    rows = [[colours[i], f"{edges[i]:g} to {edges[i + 1]:g}{unit}" if i else f"under {edges[1]:g}{unit}"]
            for i in range(len(breaks))]
    rows.append([colours[len(breaks)], f"{breaks[-1]:g}{unit} or more"])
    return rows


def _counties(data_dir: Path):
    """Ceremonial counties (county, code, geometry), from counties.py; None if the boundary files are missing."""
    from .counties import CODE, NAME, ceremonial_counties
    g = ceremonial_counties(data_dir)
    return None if g is None else g.rename(columns={CODE: "code", NAME: "county"})


def _by_county(ew, counties, rates: list[str], counts: list[str]):
    """Survey figures re-aggregated from councils to counties.

    Each council's totals are split between the counties it overlaps by area, then summed. A rate uses only councils
    that publish both its parts, and is left blank when those cover under half the county's land. A count is left
    blank when councils with it suppressed cover over 5% of the county, rather than showing a big undercount.
    """
    import geopandas as gpd
    import pandas as pd
    from ..step1_extract.farming import RATES
    parts = gpd.overlay(ew[["lad26cd", "name", "nation", "year", "land_ha", *counts, "grassland_ha", "crops_ha",
                            "cereals_ha", "geometry"]].rename(columns={"name": "council"}), counties, how="intersection",
                        keep_geom_type=True)
    parts["a"] = parts.area
    parts["share"] = parts["a"] / parts.groupby("lad26cd")["a"].transform("sum")   # share of the council in this county
    qty = sorted({c for r in rates for c in RATES[r][:2]} | set(counts))
    rows = []
    for (county, code), p in parts.groupby(["county", "code"]):
        land = (p["land_ha"] * p["share"]).sum()
        big = p.assign(pc=p["a"] / p["a"].sum() * 100).query("pc >= 1").sort_values("pc", ascending=False)
        yrs = sorted(big.dropna(subset=["nation"]).groupby("nation")["year"].first().items())   # slivers under 1% ignored
        r = {"lad26cd": code, "name": county, "area_kind": "county", "nation": " and ".join(n for n, _ in yrs),
             "year": str(yrs[0][1]) if len(yrs) == 1 else " / ".join(f"{y} ({n})" for n, y in yrs),
             "parts": ", ".join(f"{c} {pc:.0f}%" for c, pc in zip(big["council"], big["pc"]))}
        for c in counts:
            gap = p.loc[p[c].isna(), "a"].sum() / p["a"].sum()
            r[c] = float((p[c] * p["share"]).sum()) if gap <= 0.05 else None
        for k in rates:
            num, den, scale, _ = RATES[k]
            ok = p[num].notna() & p[den].notna()
            d = (p.loc[ok, den] * p.loc[ok, "share"]).sum()
            covered = (p.loc[ok, "land_ha"] * p.loc[ok, "share"]).sum()
            r[k] = float((p.loc[ok, num] * p.loc[ok, "share"]).sum() / d * scale) if d > 0 and covered >= land / 2 else None
        r["geometry"] = counties.loc[counties["code"] == code, "geometry"].union_all()
        rows.append(r)
    log.info("farming: survey figures for %d counties from %d council pieces", len(rows), len(parts))
    return pd.DataFrame(rows)


def build_farming(data_dir: Path, out_dir: Path, cfg: dict) -> Path | None:
    import pandas as pd
    import pyproj
    from ..step1_extract.farming import LABELS
    src = data_dir / "1_extract" / "crome" / "crome_1km.parquet"
    survey = data_dir / "1_extract" / "june_survey" / "farm_la.parquet"
    if not src.exists() and not survey.exists():
        log.warning("farming: crome and june_survey missing - run 01_extract.py --only crome june_survey")
        return None
    fd = out_dir / "farming_data"
    (fd / "t").mkdir(parents=True, exist_ok=True)
    for old in (fd / "t").glob("*.js"):
        old.unlink()
    crops = list(cfg.get("crops") or [])
    year = cfg.get("year", 2025)
    layers, panel, meta = {}, [], {"year": year, "tile_m": int(cfg.get("tile_m", 50000))}

    if src.exists():
        km = pd.read_parquet(src)
        # main land use of each square: the top crops, other crops, grass, trees, other
        groups = {c: [f"pct_{c}"] for c in crops}
        rest = [c for c in km.columns if c.startswith("pct_") and c[4:] not in crops]
        woods = ["pct_woodland", "pct_orchards_nursery"]
        grass = ["pct_grass", "pct_temporary_grass"]
        crop_cols = {f"pct_{g}" for g in ("wheat", "barley", "oats", "oilseed_rape", "maize", "field_beans", "peas",
                                          "potatoes", "sugar_beet", "linseed", "rye", "triticale", "vegetables",
                                          "clover_lucerne", "other_crops")}
        groups["other_crops"] = [c for c in rest if c in crop_cols]
        groups["grassland"] = grass
        groups["woodland"] = woods
        groups["other"] = [c for c in rest if c not in crop_cols and c not in grass + woods]
        names = list(groups)
        share = np.column_stack([km[cols].sum(axis=1).to_numpy("f8") for cols in groups.values()])
        # main use = the largest single use (grass counted as one); "other" is a mix, so it wins only on its own parts
        part_cls, part_cols = [], []
        for i, (g, cols) in enumerate(groups.items()):
            for sub in ([[c] for c in cols] if g == "other" else [cols]):
                part_cls.append(i)
                part_cols.append(km[sub].sum(axis=1).to_numpy("f8"))
        km["_class"] = np.array(part_cls)[np.column_stack(part_cols).argmax(axis=1)]
        classes = [(LABELS.get(c, c), CROP_COLOURS.get(c, "#999")) for c in crops] + list(OTHER_CLASSES.values())
        area = pd.Series(share.sum(axis=0), index=names)
        pct_of = (np.bincount(km["_class"], minlength=len(names)) / len(km) * 100).round(1)
        meta["classes"] = classes
        # lookup arrays on the 1 km grid
        ix, iy = (km["easting"] // 1000).astype(int).to_numpy(), (km["northing"] // 1000).astype(int).to_numpy()
        NX, NY = 700, 1300
        def grid(vals, fill=np.nan):
            g = np.full((NY, NX), fill, dtype="f8")
            g[iy, ix] = vals
            return g
        # pixel centres -> British grid square
        lon, lat, bounds = _mercator_grid(tuple(cfg.get("bounds", [-6.5, 49.85, 1.85, 55.85])), float(cfg.get("raster_m", 600)))
        meta["bounds"] = bounds
        LON, LAT = np.meshgrid(lon, lat)
        tr = pyproj.Transformer.from_crs(4326, 27700, always_xy=True)
        E, N = tr.transform(LON.ravel(), LAT.ravel())
        gi, gj = np.floor(np.asarray(N) / 1000).astype(int), np.floor(np.asarray(E) / 1000).astype(int)
        ok = (gi >= 0) & (gi < NY) & (gj >= 0) & (gj < NX)
        gi, gj = np.where(ok, gi, 0), np.where(ok, gj, 0)
        shape = LON.shape
        sample = lambda g: np.where(ok, g[gi, gj], np.nan).reshape(shape)

        cls_img = sample(grid(km["_class"].to_numpy("f8")))
        _png(np.where(np.isfinite(cls_img), cls_img + 1, 0), [c for _, c in classes], fd / "main.png")
        layers["main"] = {"kind": "crop", "label": "Main land use of each 1 km square", "png": "main.png",
                          "rows": [[c, lab, float(pct_of[i])] for i, (lab, c) in enumerate(classes)],
                          "legend_note": "% = share of England's 1 km squares"}
        crop_keys = ["main"]
        share_layers = [(f"pct_{c}", f"{LABELS.get(c, c)}: % of land", CROP_BREAKS) for c in crops] + [
            ("arable_pct", "All arable land (crops, cover crops, fallow): % of land", BROAD_BREAKS),
            ("grassland_pct", "Grass (permanent and leys): % of land", BROAD_BREAKS)]
        for col, lab, br in share_layers:
            key = col.replace("pct_", "") if col.startswith("pct_") else col.replace("_pct", "")
            img = sample(grid(km[col].to_numpy("f8")))
            cols = PAL[:len(br) + 1] if len(br) + 1 <= len(PAL) else PAL
            _png(_bins(img, br), cols, fd / f"{key}.png")
            layers[key] = {"kind": "crop", "label": lab, "png": f"{key}.png",
                           "rows": _range_rows(br, cols), "legend_note": "% of each 1 km square's land; blank = none"}
            crop_keys.append(key)
        panel.append({"label": f"Crop map, England only ({year})", "keys": crop_keys,
                       "hint": "1 km squares. Each crop uses the same colours, so turn its opacity down to compare two."})
        # popup data: one file per 50 km square
        cell_cols = [f"pct_{c}" for c in crops] + ["grassland_pct", "arable_pct", "pct_woodland"]
        meta["cell_cols"] = [LABELS.get(c, c) for c in crops] + ["Grass", "All arable", "Trees, scrub and hedges"]
        T = meta["tile_m"]
        km["_tile"] = (km["easting"] // T).astype(int).astype(str) + "_" + (km["northing"] // T).astype(int).astype(str)
        vals = np.rint(km[cell_cols].to_numpy("f8")).astype(int)
        km["_k"] = (km["easting"] // 1000).astype(int).astype(str) + "_" + (km["northing"] // 1000).astype(int).astype(str)
        for t, idx in km.groupby("_tile").indices.items():
            d = {k: [int(c)] + v.tolist() for k, c, v in zip(km["_k"].values[idx], km["_class"].values[idx], vals[idx])}
            (fd / "t" / f"{t}.js").write_text(f"window.FT[{json.dumps(t)}]=" + json.dumps(d, separators=(",", ":")) + ";",
                                              encoding="utf-8")
        log.info("farming: %d 1 km squares, %d popup tiles; main land use: %s", len(km), km["_tile"].nunique(),
                 ", ".join(f"{n} {p}%" for n, p in zip(names, pct_of)))

    if survey.exists():
        import geopandas as gpd
        import shapely
        s = pd.read_parquet(survey)
        lad = gpd.read_parquet(data_dir / "1_extract" / "ons_boundaries" / "lad.parquet", columns=["lad26cd", "geometry"])
        rates = cfg.get("survey") or {}
        counts = [("holdings", "Farm holdings", 0), ("farmed_ha", "Farmed land (ha)", 0), ("cattle", "Cattle", 0),
                  ("sheep", "Sheep", 0), ("pigs", "Pigs", 0), ("poultry", "Poultry", 0)]
        g = lad.merge(s, on="lad26cd", how="left")
        g["year"] = g["year"].astype("Int64").astype(str)
        counties = _counties(data_dir)
        if counties is not None:
            g = gpd.GeoDataFrame(_by_county(g, counties, list(rates), [c for c, _, _ in counts]), geometry="geometry", crs=27700)
        else:
            log.warning("farming: county boundaries missing - survey layers stay by council")
            g["area_kind"] = "council"
        tol = float(cfg.get("simplify_m", 300))
        try:
            g["geometry"] = shapely.coverage_simplify(shapely.make_valid(g.geometry.values), tol)
        except Exception:  # noqa: BLE001 - older GEOS (or areas that are not a clean coverage)
            g["geometry"] = g.geometry.simplify(tol, preserve_topology=True)
        g = g.to_crs(4326)
        g["geometry"] = shapely.set_precision(g.geometry.values, 1e-3)
        g["name"] = g["name"].fillna("")
        keep = ["lad26cd", "name", "nation", "year", "area_kind", "parts"] + [c for c, _, _ in counts] + list(rates)
        if "parts" not in g:
            g["parts"] = None
        for c in keep[6:]:
            g[c] = g[c].astype("float64").round(2)
        gj = json.loads(g[keep + ["geometry"]].to_json(drop_id=True))
        for f in gj["features"]:
            f["properties"] = {k: v for k, v in f["properties"].items() if v is not None and v == v}
        (fd / "councils.js").unlink(missing_ok=True)
        (fd / "areas.js").write_text("window.FARM.areas=" + json.dumps(gj, separators=(",", ":"), ensure_ascii=False) + ";",
                                     encoding="utf-8")
        meta["popup_rows"] = [[c, lab, d] for c, lab, d in counts] + [[k, v["label"], 1] for k, v in rates.items()]
        for k, v in rates.items():
            layers[k] = {"kind": "survey", "key": k, "label": v["label"], "note": v.get("cover", "")}
        panel.append({"label": "Farm surveys, whole UK (Wales 2019)", "keys": list(rates),
                       "hint": "By ceremonial county: council figures split by area. Each county is filled in, "
                               "so a survey layer covers what is under it."})
    meta["layers"], meta["groups"] = layers, panel
    attr = ("Crop Map of England &copy; Rural Payments Agency; June surveys: Defra, Scottish Government, DAERA, "
            "Welsh Government; counties: OS, OSNI (OGL)")
    page = (TEMPLATE.replace("__CSS__", PAGE_CSS).replace("__TILES__", tile_js("light", attr)).replace("__SCALE__", SCALE_JS)
            .replace("__YEAR__", str(year))
            .replace("__META__", json.dumps(meta, ensure_ascii=False)))
    out = out_dir / "farming.html"
    out.write_text(page, encoding="utf-8")
    size = sum(p.stat().st_size for p in fd.rglob("*") if p.is_file()) / 1e6
    log.info("wrote   %s (%d layers, data %.1f MB)", out.name, len(layers), size)
    return out
