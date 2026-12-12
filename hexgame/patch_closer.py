"""Add the 'Closer to which?' game to the hexgame index.html. usage: python patch_closer.py <in.html> <out.html>
Anchored text edits, so it can be re-applied to a newer live page; fails loudly if an anchor is missing."""
import sys, re
src = open(sys.argv[1], encoding='utf-8').read()
s = src
if 'hexnear-v1' in s: sys.exit('already patched')

def rep(old, new, count=1):
    global s
    n = s.count(old)
    if n != count: sys.exit(f'anchor found {n} times, wanted {count}: {old[:80]!r}')
    s = s.replace(old, new)

# ---- CSS ----
rep('</style>', '''  #hlq small { display:block; font-size:12px; margin-top:3px; }
  #hlq small a, #osm a { color:var(--muted); }
  #osm { position:fixed; right:6px; z-index:3; font-size:11px; color:var(--muted); background:rgba(17,20,24,.75); padding:1px 6px; border-radius:4px; top:calc(var(--bars, 90px) + 50px); }
</style>''')
# ---- HTML: the game on the landing screen, and the map credit ----
s, n = re.subn(r'(<button class="htype" id="twarp">[^\n]*</button>\n)',
               r'\1        <button class="htype" id="tnear">Closer to which?<span>A spot on the map and two kinds of place, such as a pub and a church: which is nearer?</span></button>\n', s)
assert n == 1, 'twarp button'
s = re.sub(r'>(Four|Five|Six) games on the maps', '>Five games on the maps', s)
rep('<div id="tip"></div>', '<div id="tip"></div>\n<div id="osm" hidden>Map © <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors</div>')

# ---- JS: codes ----
rep("function newWarp(chal) { return (chal ? 'V' : 'W') + newCode(); }", """function newWarp(chal) { return (chal ? 'V' : 'W') + newCode(); }
// a closer-to-which code is 'N' plus six characters (ten spots) or 'K' plus six (challenge)
const isNear = code => code.length === 7 && (code[0] === 'N' || code[0] === 'K'), NEAR_ROUNDS = 10;
function newNear(chal) { return (chal ? 'K' : 'N') + newCode(); }""")
rep("  if (isWarp(code)) return {", "  if (isNear(code)) return { code, rounds: [], i: 0, n: 0, near: true, chal: code[0] === 'K' };   // filled in by prepNear\n  if (isWarp(code)) return {")

NEAR = r"""
// ---- closer to which? a spot (a postcode) and two kinds of place: which is nearer, as the crow flies ----
// data/closer/ (built by build_closer.py): pairs.json lists the pairs; each pair's file holds its spots, half of
// them nearer the first kind of place and half nearer the second, as
// [lng, lat, postcode district, place, council area, metres to a, metres to b, a lng, a lat, a name, b lng, b lat, b name]
let NEAR = null, nearView = false;
const nearSpots = {};
async function loadNear() { if (!NEAR) NEAR = await fetch('data/closer/pairs.json').then(r => r.json()); return NEAR; }
const nearMeta = id => NEAR.pairs.find(p => p.id === id);
async function prepNear(g) {
  await loadNear();
  const rng = mulberry32(hashStr('hexnear-v1:' + g.code));
  // ten different pairs; a challenge goes through every pair twice
  const order = g.chal ? [...shuffle(rng, NEAR.pairs), ...shuffle(rng, NEAR.pairs)] : shuffle(rng, NEAR.pairs).slice(0, NEAR_ROUNDS);
  g.rounds = order.map(p => ({ pair: p.id, k: Math.floor(rng() * p.n), flip: rng() < 0.5, answer: null, pick: null }));
  g.n = g.rounds.length;
}
async function prepNearRound(r) {
  if (r.spot) return;
  if (!nearSpots[r.pair]) nearSpots[r.pair] = (await fetch('data/closer/' + r.pair + '.json').then(x => x.json())).spots;
  r.spot = nearSpots[r.pair][r.k];
  r.answer = r.spot[5] < r.spot[6] ? 'a' : 'b';
}
const lcLabel = l => /^An? /.test(l) ? l[0].toLowerCase() + l.slice(1) : l;
const km = d => d < 1000 ? Math.round(d / 10) * 10 + ' m' : (d / 1000).toLocaleString('en-GB', { maximumFractionDigits: d < 10000 ? 1 : 0 }) + ' km';
const placeName = s => s[3] + (s[4] && s[4] !== s[3] ? ', ' + s[4] : '') + ' (' + s[2] + ')';
// the view: fit the points above the answer tray, no closer in than maxZoom
function nearFit(pts, pad, maxZoom) {
  const lo = [Math.min(...pts.map(p => p[0])) - pad * 1.6, Math.min(...pts.map(p => p[1])) - pad],
        hi = [Math.max(...pts.map(p => p[0])) + pad * 1.6, Math.max(...pts.map(p => p[1])) + pad];
  const tray = $('tray').offsetHeight || 260;
  const vp = new deck.WebMercatorViewport({ width: innerWidth, height: innerHeight });
  const v = vp.fitBounds([lo, hi], { padding: { top: barsH() + 90, bottom: Math.min(tray + 20, innerHeight * 0.6), left: 40, right: 40 } });
  return { longitude: v.longitude, latitude: v.latitude, zoom: Math.min(v.zoom, maxZoom), pitch: 0, bearing: 0, minZoom: 5, maxZoom,
           transitionDuration: 900, transitionInterpolator: new deck.FlyToInterpolator() };
}
function showNear(r) {
  const s = r.spot;
  current = { id: 'near', near: true, r };
  $('osm').hidden = false; nearView = true;
  // before answering the map stays at town scale (closer in, it would show the answer);
  // afterwards it fits the spot and both places
  deckgl.setProps({ initialViewState: answered ? nearFit([[s[0], s[1]], [s[7], s[8]], [s[10], s[11]]], 0.004, 16)
                                               : nearFit([[s[0], s[1]]], 0.05, 11.5) });
  render();
}
function renderNear() {
  const r = current.r, s = r.spot, p = nearMeta(r.pair), L = NEAR.layers;
  const layers = [new deck.TileLayer({
    id: 'osm', data: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png', minZoom: 0, maxZoom: 19, tileSize: 256,
    renderSubLayers: props => {
      const { west, south, east, north } = props.tile.bbox;
      return new deck.BitmapLayer(props, { data: null, image: props.data, bounds: [west, south, east, north], desaturate: 0.4, tintColor: [175, 182, 195] });
    } })];
  const spot = [{ pos: [s[0], s[1]] }];
  if (answered) {
    const items = ['a', 'b'].map((k, j) => ({ k, pos: j ? [s[10], s[11]] : [s[7], s[8]], d: s[5 + j], near: r.answer === k,
                                               text: L[p[k]].noun + ' · ' + km(s[5 + j]) }));
    layers.push(new deck.LineLayer({ id: 'nearlines', data: items, getSourcePosition: () => spot[0].pos, getTargetPosition: d => d.pos,
      getColor: d => d.near ? [47, 165, 101] : [232, 235, 239], getWidth: 2.5, widthUnits: 'pixels' }));
    layers.push(new deck.ScatterplotLayer({ id: 'nearitems', data: items, getPosition: d => d.pos, getRadius: 1, radiusMinPixels: 7,
      stroked: true, getLineColor: [17, 20, 24], lineWidthMinPixels: 2, getFillColor: d => d.near ? [47, 165, 101] : [232, 235, 239] }));
    layers.push(new deck.TextLayer({ id: 'nearlab', data: items, getPosition: d => d.pos, getText: d => d.text, characterSet: 'auto',
      getSize: 13, getColor: [255, 255, 255], fontFamily: 'system-ui, sans-serif', fontWeight: 600, getPixelOffset: [0, -20],
      background: true, getBackgroundColor: d => d.near ? [47, 165, 101, 235] : [17, 20, 24, 230], backgroundPadding: [6, 3] }));
  }
  layers.push(new deck.ScatterplotLayer({ id: 'spot', data: spot, getPosition: d => d.pos, getRadius: 1, radiusMinPixels: 9, stroked: true,
    getFillColor: [255, 200, 70], getLineColor: [17, 20, 24], lineWidthMinPixels: 3 }));
  deckgl.setProps({ layers });
}
async function startNearRound() {
  const r = game.rounds[game.i];
  await prepNearRound(r);
  const p = nearMeta(r.pair), L = NEAR.layers;
  answered = false; $('tip').style.display = 'none';
  $('reveal').style.display = 'none'; $('next').style.display = 'none';
  $('ramp').hidden = $('ends').hidden = true;
  $('hlq').innerHTML = 'Which is nearer the yellow spot?<b></b>';
  $('hlq').querySelector('b').textContent = placeName(r.spot);
  const box = $('choices'); box.innerHTML = '';
  for (const k of r.flip ? ['b', 'a'] : ['a', 'b']) {
    const b = document.createElement('button'); b.textContent = L[p[k]].label; b.dataset.id = k;
    b.onclick = () => nearChoose(k); box.appendChild(b);
  }
  drawDots();
  showNear(r);
}
function nearChoose(k) {
  if (answered) return;
  const r = game.rounds[game.i], s = r.spot, p = nearMeta(r.pair), L = NEAR.layers;
  r.pick = k; answered = true; save();
  for (const b of $('choices').children) {
    b.disabled = true;
    if (b.dataset.id === r.answer) b.classList.add('good'); else if (b.dataset.id === k) b.classList.add('bad');
  }
  const rv = $('reveal'); rv.innerHTML = '';
  const line = document.createElement('div');
  line.innerHTML = k === r.answer ? '<b>Right.</b> ' : '<b>Not quite.</b> ';
  ['a', 'b'].forEach((x, j) => {
    const plain = t => t.toLowerCase().replace(/[^a-z]/g, '').replace(/(plc|ltd|limited|restaurants?|uk)$/, '');
    const nm = plain(s[9 + 3 * j]) === plain(L[p[x]].noun) ? '' : s[9 + 3 * j], b = document.createElement('b');
    b.textContent = km(s[5 + j]);
    line.append(`The nearest ${L[p[x]].noun}${nm ? ', ' + nm + ',' : ''} is `, b, j ? ' away.' : ' away. ');
  });
  const fact = document.createElement('div'), pct = Math.round(p.share_a * 100);
  fact.textContent = `Across ${p.where}, ${pct}% of postcodes are nearer ${lcLabel(L[p.a].label)} than ${lcLabel(L[p.b].label)}.`;
  const src = document.createElement('div'), seen = new Set();
  src.append('Straight-line distances. Sources: ');
  [p.a, p.b].map(x => L[x]).filter(m => !seen.has(m.source) && seen.add(m.source)).forEach((m, j) => {
    const a = document.createElement('a'); a.textContent = m.source; a.target = '_blank'; a.rel = 'noopener';
    a.href = '../variables.html#' + encodeURIComponent(m.dict);
    src.append(j ? ', ' : '', a);
  });
  src.append(' (in the data dictionary).');
  rv.append(line, fact, src); rv.style.display = 'block';
  $('next').textContent = over() ? 'See your score' : 'Next spot';
  $('next').style.display = 'block';
  drawDots();
  showNear(r);
}

// ---- map ----"""
rep('\n// ---- map ----', NEAR)
# render: the closer-to-which map has its own layers
rep('function render() {\n', 'function render() {\n  if (current.near) return renderNear();\n')
rep("if (!info.object || !answered || current.id === 'cty')", "if (!info.object || !answered || current.id === 'cty' || current.near)")
rep("`${game.hl ? 'Pair' : 'Map'} ${game.i + 1} of ${game.n}`", "`${game.near ? 'Spot' : game.hl ? 'Pair' : 'Map'} ${game.i + 1} of ${game.n}`")
# showMode
rep("const hl = !!(g && g.hl), ct = !!(g && g.cty), wp = !!(g && g.warp);", "const hl = !!(g && g.hl), ct = !!(g && g.cty), wp = !!(g && g.warp), nr = !!(g && g.near);")
rep("document.querySelector('h1').textContent = wp ?", "document.querySelector('h1').textContent = nr ? 'Closer to which?' : wp ?")
rep("$('hlq').hidden = !(hl || ct || wp);", "$('hlq').hidden = !(hl || ct || wp || nr);\n  if (!nr) { $('osm').hidden = true; if (nearView) { nearView = false; deckgl.setProps({ initialViewState: homeView() }); } }\n ")
# rounds
rep("  if (game.cty) return startCtyRound();\n", "  if (game.near) return startNearRound();\n  if (game.cty) return startCtyRound();\n")
# finish
rep("const what = game.cty ? 'counties in the same order' : game.hl ? 'pairs' : 'maps';", "const what = game.cty ? 'counties in the same order' : game.near ? 'spots' : game.hl ? 'pairs' : 'maps';")
rep("$('make2').hidden = game.chal || game.hl || game.cty || game.warp;", "$('make2').hidden = game.chal || game.hl || game.cty || game.warp || game.near;")
rep("    if (game.cty) {\n      b.textContent = names[+r.answer];", """    if (game.near) {
      const L = NEAR.layers, p = nearMeta(r.pair), s = r.spot;
      b.textContent = s[3];
      li.append(b, `: ${lcLabel(L[p[r.answer]].label)} (${km(Math.min(s[5], s[6]))}) over ${lcLabel(L[p[r.answer === 'a' ? 'b' : 'a']].label)} (${km(Math.max(s[5], s[6]))})`);
    } else if (game.cty) {
      b.textContent = names[+r.answer];""")
rep("const title = game.warp ?", "const title = game.near ? 'Closer to which?' : game.warp ?")
rep(": game.hl ? `Higher or lower: ${score}/${game.n}` :", ": game.hl ? `Higher or lower: ${score}/${game.n}` : game.near ? `Closer to which? ${score}/${game.n}` :")
# begin
rep("  if (game.warp) await prepWarp(game);\n", "  if (game.warp) await prepWarp(game);\n  if (game.near) await prepNear(game);\n")
rep(": game.hl ? p === 'a' || p === 'b' :", ": game.hl || game.near ? p === 'a' || p === 'b' :")
rep("  if (game.hl) for (let k = 0; k < game.rounds.length && game.rounds[k].pick != null; k++) await prepRound(game, k);\n",
    "  if (game.hl) for (let k = 0; k < game.rounds.length && game.rounds[k].pick != null; k++) await prepRound(game, k);\n"
    "  if (game.near) for (let k = 0; k < game.rounds.length && game.rounds[k].pick != null; k++) await prepNearRound(game.rounds[k]);\n")
rep("    else if (game.warp) { answered = true;", "    else if (game.near) { answered = true; showNear(last); }\n    else if (game.warp) { answered = true;")
# landing
rep("const hl = type === 'hl', cl = type === 'clue', wp = type === 'warp';", "const hl = type === 'hl', cl = type === 'clue', wp = type === 'warp', nr = type === 'near';")
rep("$('hoptstitle').textContent = wp ?", "$('hoptstitle').textContent = nr ? 'Closer to which?' : wp ?")
rep("$('hoptsnote').textContent = wp\n", "$('hoptsnote').textContent = nr\n    ? 'A yellow spot on the map, somewhere people live, and two kinds of place: a pub or a church, Aldi or Lidl, a field of wheat or of barley. Which is nearer the spot, as the crow flies? Ten spots a game, or in challenge mode, keep going until you get one wrong.'\n    : wp\n")
rep("$('hmake').hidden = hl || cl || wp;", "$('hmake').hidden = hl || cl || wp || nr;")
rep("if (game) homeType = game.warp ?", "if (game) homeType = game.near ? 'near' : game.warp ?")
rep("$('again').onclick = () => begin(game.warp ?", "$('again').onclick = () => begin(game.near ? newNear(game.chal) : game.warp ?")
rep("$('hrandom').onclick = () => begin(homeType === 'warp'", "$('hrandom').onclick = () => begin(homeType === 'near' ? newNear(false) : homeType === 'warp'")
rep("$('hchal').onclick = () => begin(homeType === 'warp'", "$('hchal').onclick = () => begin(homeType === 'near' ? newNear(true) : homeType === 'warp'")
rep("  $('twarp').onclick = () => showTypes('warp');\n", "  $('twarp').onclick = () => showTypes('warp');\n  $('tnear').onclick = () => showTypes('near');\n")
open(sys.argv[2], 'w', encoding='utf-8').write(s)
print('patched', len(src), '->', len(s))
