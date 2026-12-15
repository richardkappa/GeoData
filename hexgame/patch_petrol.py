"""Add the 'Where is petrol cheaper?' game to the hexgame index.html. usage: python patch_petrol.py <in.html> <out.html>
Two towns (data/petrol/towns.json from build_petrol.py): which has cheaper E10 petrol within a 15-minute drive?
Codes: 'P' + 6 (ten pairs), 'G' + 6 (challenge). Anchored text edits, so it can be re-applied to a newer live page;
fails loudly if an anchor is missing."""
import sys, re
s = open(sys.argv[1], encoding='utf-8').read()
if 'hexpetrol-v1' in s: sys.exit('already patched')

def rep(old, new, count=1):
    global s
    n = s.count(old)
    if n != count: sys.exit(f'anchor found {n} times, wanted {count}: {old[:80]!r}')
    s = s.replace(old, new)

# ---- HTML: the game on the landing screen ----
s, n = re.subn(r'(<button class="htype" id="tnear">[^\n]*</button>\n)',
               r'\1        <button class="htype" id="tpetrol">Where is petrol cheaper?<span>Two towns: which has cheaper E10 petrol within a 15-minute drive?</span></button>\n', s)
assert n == 1, 'tnear button'
s, n = re.subn(r'>(Five|Six|Seven) games on the maps', '>Seven games on the maps', s)
assert n == 1, 'games count'

# ---- JS: codes and the game object ----
rep("function newNear(chal) { return (chal ? 'K' : 'N') + newCode(); }", """function newNear(chal) { return (chal ? 'K' : 'N') + newCode(); }
// a where-is-petrol-cheaper code is 'P' plus six characters (ten pairs of towns) or 'G' plus six (challenge)
const isPetrol = code => code.length === 7 && (code[0] === 'P' || code[0] === 'G'), PETROL_ROUNDS = 10, PETROL_CHAL = 60;
function newPetrol(chal) { return (chal ? 'G' : 'P') + newCode(); }""")
rep("  if (isNear(code)) return { code, rounds: [], i: 0, n: 0, near: true, chal: code[0] === 'K' };   // filled in by prepNear\n",
    "  if (isNear(code)) return { code, rounds: [], i: 0, n: 0, near: true, chal: code[0] === 'K' };   // filled in by prepNear\n"
    "  if (isPetrol(code)) return { code, rounds: [], i: 0, n: 0, petrol: true, chal: code[0] === 'G' };   // filled in by prepPetrol\n")

# ---- JS: the game ----
rep("// ---- map ----\n", r"""// ---- where is petrol cheaper? two towns and the average E10 price at the petrol stations within a 15-minute
// drive (data/petrol/towns.json, built by build_petrol.py from the Fuel Finder CSV): towns as
// [name, lat, lng, pence a litre, stations within 15 minutes, residents]. The map is the same average per hexagon.
let PETROL = null;
async function loadPetrol() { if (!PETROL) PETROL = await fetch('data/petrol/towns.json').then(r => r.json()); return PETROL; }
const kmLL = (a, b) => { const r = Math.PI / 180, x = Math.sin((b[1] - a[1]) * r / 2) ** 2 + Math.cos(a[1] * r) * Math.cos(b[1] * r) * Math.sin((b[2] - a[2]) * r / 2) ** 2; return 12742 * Math.asin(Math.sqrt(x)); };
const pence = v => (+v).toFixed(1) + 'p';
async function prepPetrol(g) {
  await loadPetrol();
  const T = PETROL.towns, rng = mulberry32(hashStr('hexpetrol-v1:' + g.code)), n = g.chal ? PETROL_CHAL : PETROL_ROUNDS, used = new Set();
  g.rounds = [];
  // towns at least 25 km apart whose prices differ by a penny or more, each town once a game
  for (let tries = 0; g.rounds.length < n && tries < 50000; tries++) {
    const a = Math.floor(rng() * T.length), b = Math.floor(rng() * T.length);
    if (a === b || used.has(a) || used.has(b) || Math.abs(T[a][3] - T[b][3]) < 1 || kmLL(T[a], T[b]) < 25) continue;
    used.add(a); used.add(b);
    g.rounds.push({ a, b, answer: T[a][3] < T[b][3] ? 'a' : 'b', pick: null });
  }
  g.n = g.rounds.length;
}
async function showPetrol(r) {
  const s = await getJSON('e10_price.json'), rank = ranks(s.values);
  current = { ...s, petrol: true, r, rows: cells.map((h, i) => ({ h, i, v: s.values[i], t: rank[i] })) };
  render();
}
function renderPetrol() {
  const r = current.r, T = PETROL.towns, key = [current.id, answered, game && game.code + game.i];
  const layers = [new deck.H3HexagonLayer({
    id: 'hex', data: current.rows, getHexagon: d => d.h, extruded: is3d && answered, highPrecision: true, coverage: 0.92, pickable: true,
    getElevation: elev, getFillColor: d => !answered ? HIDE : d.t == null ? NODATA : rampColour(d.t),
    material: { ambient: 0.55, diffuse: 0.6, shininess: 20 },
    updateTriggers: { getElevation: key, getFillColor: key } })];
  const pts = ['a', 'b'].map(k => { const t = T[r[k]];
    return { pos: [t[2], t[1], answered && is3d ? 24000 : 1500], cheap: answered && r.answer === k,
             text: k.toUpperCase() + ' · ' + t[0] + (answered ? ' · ' + pence(t[3]) : '') }; });
  layers.push(new deck.ScatterplotLayer({ id: 'towns', data: pts, getPosition: d => d.pos, getRadius: 1, radiusMinPixels: 7, stroked: true,
    getFillColor: d => d.cheap ? [47, 165, 101] : [255, 200, 70], getLineColor: [17, 20, 24], lineWidthMinPixels: 2,
    parameters: { depthCompare: 'always', depthWriteEnabled: false }, updateTriggers: { getFillColor: key, getPosition: key } }));
  layers.push(new deck.TextLayer({ id: 'townlab', data: pts, getPosition: d => d.pos, getText: d => d.text, characterSet: 'auto',
    getSize: 14, getColor: [255, 255, 255], fontFamily: 'system-ui, sans-serif', fontWeight: 600, getPixelOffset: [0, -22],
    background: true, getBackgroundColor: d => d.cheap ? [47, 165, 101, 235] : [17, 20, 24, 230], backgroundPadding: [6, 3],
    parameters: { depthCompare: 'always', depthWriteEnabled: false }, updateTriggers: { getText: key, getBackgroundColor: key, getPosition: key } }));
  deckgl.setProps({ layers });
}
async function startPetrolRound() {
  const r = game.rounds[game.i], T = PETROL.towns;
  answered = false; $('tip').style.display = 'none';
  $('reveal').style.display = 'none'; $('next').style.display = 'none';
  $('ramp').hidden = $('ends').hidden = true;
  $('hlq').innerHTML = 'Where is E10 petrol cheaper?<b></b>';
  $('hlq').querySelector('b').textContent = 'Average price at the petrol stations within a 15-minute drive';
  const box = $('choices'); box.innerHTML = '';
  for (const k of ['a', 'b']) {
    const b = document.createElement('button'); b.textContent = k.toUpperCase() + ' · ' + T[r[k]][0]; b.dataset.id = k;
    b.onclick = () => petrolChoose(k); box.appendChild(b);
  }
  drawDots();
  await showPetrol(r);
}
function petrolChoose(k) {
  if (answered) return;
  const r = game.rounds[game.i], T = PETROL.towns, A = T[r.a], B = T[r.b];
  r.pick = k; answered = true; save();
  for (const b of $('choices').children) {
    b.disabled = true;
    if (b.dataset.id === r.answer) b.classList.add('good'); else if (b.dataset.id === k) b.classList.add('bad');
  }
  $('ramp').hidden = $('ends').hidden = false;
  const rv = $('reveal'); rv.innerHTML = '';
  const line = document.createElement('div');
  line.innerHTML = (k === r.answer ? '<b>Right.</b> ' : '<b>Not quite.</b> ') + '<span></span> <b></b>, <span></span> <b></b> a litre: <b></b> apart.';
  const sp = line.querySelectorAll('span'), bs = line.querySelectorAll('b');
  sp[0].textContent = A[0]; bs[1].textContent = pence(A[3]); sp[1].textContent = B[0]; bs[2].textContent = pence(B[3]);
  bs[3].textContent = pence(Math.abs(A[3] - B[3]));
  const fact = document.createElement('div');
  fact.textContent = `${A[0]} has about ${A[4]} petrol stations within a 15-minute drive, ${B[0]} about ${B[4]}. ` +
    `Across ${T.length} towns of England and Wales, the cheapest average is ${pence(PETROL.min)} and the dearest ${pence(PETROL.max)}.`;
  const src = document.createElement('div');
  src.append(PETROL.source + ', as at ' + PETROL.asof + '. ');
  const dl = document.createElement('a'); dl.textContent = 'Source data in the data dictionary';
  dl.href = '../variables.html#' + encodeURIComponent(PETROL.dict); dl.target = '_blank'; dl.rel = 'noopener';
  src.append(dl, '. The map shows the same average for each hexagon, lowest (cheapest) darkest. Tap a hexagon to see its value.');
  rv.append(line, fact, src); rv.style.display = 'block';
  $('next').textContent = over() ? 'See your score' : 'Next pair';
  $('next').style.display = 'block';
  drawDots();
  showPetrol(r);
}

// ---- map ----
""")
rep("  if (current.near) return renderNear();\n", "  if (current.near) return renderNear();\n  if (current.petrol) return renderPetrol();\n")
rep("${game.near ? 'Spot' : game.hl ? 'Pair' : 'Map'}", "${game.near ? 'Spot' : game.hl || game.petrol ? 'Pair' : 'Map'}")
rep("const hl = !!(g && g.hl), ct = !!(g && g.cty), wp = !!(g && g.warp), nr = !!(g && g.near);",
    "const hl = !!(g && g.hl), ct = !!(g && g.cty), wp = !!(g && g.warp), nr = !!(g && g.near), pt = !!(g && g.petrol);")
rep("document.querySelector('h1').textContent = nr ? 'Closer to which?' :",
    "document.querySelector('h1').textContent = pt ? 'Where is petrol cheaper?' : nr ? 'Closer to which?' :")
rep("$('hlq').hidden = !(hl || ct || wp || nr);", "$('hlq').hidden = !(hl || ct || wp || nr || pt);")
rep("  if (game.near) return startNearRound();\n", "  if (game.near) return startNearRound();\n  if (game.petrol) return startPetrolRound();\n")
# ---- end screen and sharing ----
rep("game.near ? 'spots' : game.hl ? 'pairs' : 'maps';", "game.near ? 'spots' : game.hl || game.petrol ? 'pairs' : 'maps';")
rep("$('make2').hidden = game.chal || game.hl || game.cty || game.warp || game.near;",
    "$('make2').hidden = game.chal || game.hl || game.cty || game.warp || game.near || game.petrol;")
rep("    if (game.near) {\n      const L = NEAR.layers, p = nearMeta(r.pair), s = r.spot;",
    "    if (game.petrol) {\n      const T = PETROL.towns, w = T[r[r.answer]], l = T[r[r.answer === 'a' ? 'b' : 'a']];\n"
    "      b.textContent = w[0];\n      li.append(b, ` (${pence(w[3])}) cheaper than ${l[0]} (${pence(l[3])})`);\n"
    "    } else if (game.near) {\n      const L = NEAR.layers, p = nearMeta(r.pair), s = r.spot;")
rep("  const title = game.near ? 'Closer to which?' :", "  const title = game.petrol ? 'Where is petrol cheaper?' : game.near ? 'Closer to which?' :")
rep("    : game.hl ? `Higher or lower: ${score}/${game.n}` :", "    : game.petrol ? `Where is petrol cheaper? ${score}/${game.n}` : game.hl ? `Higher or lower: ${score}/${game.n}` :")
# ---- starting, restoring and the landing screen ----
rep("  if (game.near) await prepNear(game);\n", "  if (game.near) await prepNear(game);\n  if (game.petrol) await prepPetrol(game);\n")
rep(": game.hl || game.near ? p === 'a' || p === 'b' : byId[p];", ": game.hl || game.near || game.petrol ? p === 'a' || p === 'b' : byId[p];")
rep("    else if (game.near) { answered = true; showNear(last); }\n",
    "    else if (game.near) { answered = true; showNear(last); }\n    else if (game.petrol) { answered = true; await showPetrol(last); }\n")
rep("const hl = type === 'hl', cl = type === 'clue', wp = type === 'warp', nr = type === 'near';",
    "const hl = type === 'hl', cl = type === 'clue', wp = type === 'warp', nr = type === 'near', pt = type === 'petrol';")
rep("$('hoptstitle').textContent = nr ? 'Closer to which?' :", "$('hoptstitle').textContent = pt ? 'Where is petrol cheaper?' : nr ? 'Closer to which?' :")
rep("  $('hoptsnote').textContent = nr\n",
    "  $('hoptsnote').textContent = pt\n"
    "    ? 'Two towns light up. Which has cheaper E10 petrol, on average, at the petrol stations within a 15-minute drive? Prices from the government\\'s Fuel Finder data on one day. Ten pairs a game, or in challenge mode, keep going until you get one wrong.'\n"
    "    : nr\n")
rep("$('hmake').hidden = hl || cl || wp || nr;", "$('hmake').hidden = hl || cl || wp || nr || pt;")
rep("homeType = game.near ? 'near' :", "homeType = game.petrol ? 'petrol' : game.near ? 'near' :")
rep("$('again').onclick = () => begin(game.near ? newNear(game.chal) :", "$('again').onclick = () => begin(game.petrol ? newPetrol(game.chal) : game.near ? newNear(game.chal) :")
rep("  $('tnear').onclick = () => showTypes('near');\n", "  $('tnear').onclick = () => showTypes('near');\n  $('tpetrol').onclick = () => showTypes('petrol');\n")
rep("$('hrandom').onclick = () => begin(homeType === 'near' ? newNear(false) :", "$('hrandom').onclick = () => begin(homeType === 'petrol' ? newPetrol(false) : homeType === 'near' ? newNear(false) :")
rep("$('hchal').onclick = () => begin(homeType === 'near' ? newNear(true) :", "$('hchal').onclick = () => begin(homeType === 'petrol' ? newPetrol(true) : homeType === 'near' ? newNear(true) :")
open(sys.argv[2], 'w', encoding='utf-8').write(s)
print('patched', sys.argv[2])
