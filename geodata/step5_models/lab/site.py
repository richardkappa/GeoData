"""Static results website for a lab run: site/index.html plus one page per stage, works offline from disk.

Charts use Plotly's JS bundle copied into site/assets (no CDN); data is embedded in each page.
"""
from __future__ import annotations

import html
import json
import shutil
import sys
from pathlib import Path

from .common import Run, clean

PAGES = [  # file, nav label, stage results needed
    ("index.html", "Overview", None),
    ("splits.html", "1. Train / test splits", "splits"),
    ("capacity.html", "2. Machine capacity", "capacity"),
    ("features.html", "3. Feature engineering", "features"),
    ("correlation.html", "4. Correlation", "correlation"),
    ("selection.html", "5. Feature selection", "selection"),
    ("tuning.html", "6. Tuning", "tuning"),
    ("lgbm.html", "6b. LightGBM + Optuna", "lgbm"),
    ("test.html", "7. Final test", "test"),
    ("time.html", "7b. Time variables", "time"),
    ("ave.html", "8. AvE and ALE", "ave"),
    ("pdp.html", "9. PDP and ICE", "pdp"),
    ("shap.html", "9b. SHAP", "shap"),
    ("extra.html", "10. Extra data", "extra"),
]

CSS = """
:root{--bg:#f7f7f5;--surface:#ffffff;--text:#191919;--muted:#666666;--line:#e3e3e0;--accent:#257de0;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;
--neg:#257de0;--mid:#efefef;--pos:#ec4647;--good:#008a17;--bad:#c62828}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#121212;--surface:#191919;--text:#efefef;
--muted:#9c9c9c;--line:#333;--accent:#338ced;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;
--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;--neg:#338ced;--mid:#383838;--pos:#eb6263;--good:#0aac23;--bad:#ef5350}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
nav{position:fixed;top:0;left:0;bottom:0;width:230px;background:var(--surface);border-right:1px solid var(--line);
padding:18px 10px;overflow-y:auto}nav h1{font-size:16px;margin:0 8px 14px}nav a{display:block;padding:6px 10px;
border-radius:6px;color:var(--text);text-decoration:none;font-size:14px}nav a:hover{background:var(--bg)}
nav a.on{background:var(--accent);color:#fff}main{margin-left:230px;padding:26px 32px 60px;max-width:1240px}
h2{font-size:24px;margin:0 0 6px}h3{font-size:17px;margin:28px 0 6px}.lead{color:var(--muted);margin:0 0 18px;max-width:880px}
.note{color:var(--muted);font-size:14px;max-width:880px;margin:4px 0 10px}.card{background:var(--surface);
border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}.chart{width:100%;height:420px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:14px 0}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.tile .v{font-size:26px;font-weight:650}.tile .k{color:var(--muted);font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{padding:5px 8px;border-bottom:1px solid var(--line);
text-align:left;vertical-align:top}th{cursor:pointer;user-select:none;white-space:nowrap;color:var(--muted);font-weight:600}
th:hover{color:var(--text)}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.tw{overflow-x:auto;max-height:520px;overflow-y:auto}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}.pill{display:inline-block;padding:1px 8px;border-radius:10px;
font-size:12px;border:1px solid var(--line)}.ok{color:var(--good)}.flag{color:var(--bad)}select{font:inherit;padding:4px 6px;
background:var(--surface);color:var(--text);border:1px solid var(--line);border-radius:6px}
code{font-size:13px;background:var(--bg);padding:1px 4px;border-radius:4px}
@media (max-width:860px){nav{position:static;width:auto;border-right:0;border-bottom:1px solid var(--line)}
nav a{display:inline-block}main{margin:0;padding:16px}.grid2{grid-template-columns:1fr}}
"""

JS = r"""
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const S = i => css('--s' + (i % 8 + 1));
const pct = (v, d=1) => v == null ? '–' : v.toFixed(d) + '%';
const fmt = v => v == null ? '–' : (typeof v === 'number' ? (Math.abs(v) >= 1000 ? v.toLocaleString(undefined,{maximumFractionDigits:0})
  : Math.abs(v) >= 10 ? v.toFixed(1) : v.toPrecision(3)) : v);
function chart(id, traces, layout = {}, h) {
  const el = document.getElementById(id); if (!el) return;
  if (typeof Plotly === 'undefined') { el.innerHTML = '<p class="note">Plotly JS not found: charts unavailable.</p>'; return; }
  if (h) el.style.height = h + 'px';
  const ax = {gridcolor: css('--line'), zerolinecolor: css('--line'), linecolor: css('--line'), color: css('--muted'), automargin: true};
  const L = Object.assign({paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: {color: css('--text'), size: 12},
    margin: {l: 60, r: 20, t: 40, b: 50}, hovermode: 'closest', legend: {orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom'}}, layout);
  for (const k of Object.keys(L)) if (/^[xy]axis\d*$/.test(k)) L[k] = Object.assign({}, ax, L[k]);
  if (!L.xaxis) L.xaxis = ax; if (!L.yaxis) L.yaxis = ax;
  Plotly.newPlot(el, traces, L, {displaylogo: false, responsive: true});
}
function table(id, cols, rows) {
  // cols: [{k, t, f (formatter), n (numeric)}]
  const el = document.getElementById(id); if (!el) return;
  let sortK = null, asc = true;
  function draw() {
    let r = rows.slice();
    if (sortK) r.sort((a, b) => { const x = a[sortK], y = b[sortK];
      if (x == null) return 1; if (y == null) return -1; return (x > y ? 1 : x < y ? -1 : 0) * (asc ? 1 : -1); });
    el.innerHTML = '<div class="tw"><table><thead><tr>' + cols.map(c => `<th class="${c.n ? 'n' : ''}" data-k="${c.k}">${c.t}${sortK === c.k ? (asc ? ' ▲' : ' ▼') : ''}</th>`).join('') +
      '</tr></thead><tbody>' + r.map(x => '<tr>' + cols.map(c => `<td class="${c.n ? 'n' : ''}">${c.f ? c.f(x[c.k], x) : (x[c.k] ?? '–')}</td>`).join('') + '</tr>').join('') + '</tbody></table></div>';
    el.querySelectorAll('th').forEach(th => th.onclick = () => { const k = th.dataset.k; asc = sortK === k ? !asc : true; sortK = k; draw(); });
  }
  draw();
}
const E = {k: 'median_abs_pct_error', t: 'Median abs error', n: 1, f: v => pct(v, 2)};
const W10 = {k: 'within_10pct', t: 'Within 10%', n: 1, f: v => pct(v)};
const W20 = {k: 'within_20pct', t: 'Within 20%', n: 1, f: v => pct(v)};
const N = {k: 'n', t: 'Sales', n: 1, f: v => fmt(v)};
const ML = m => /^\d+$/.test(String(m)) && +m > 20000 ? `${Math.floor(m / 12)}-${String(m % 12 + 1).padStart(2, '0')}` : m;
"""


def _page(file, title, lead, body, data, script, plotly_ok) -> str:
    nav = "".join(f'<a href="{f}" class="{"on" if f == file else ""}">{html.escape(t)}</a>' for f, t, _ in PAGES)
    pl = '<script src="assets/plotly.min.js"></script>' if plotly_ok else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)} · Model lab</title>
<style>{CSS}</style>{pl}</head><body><nav><h1>House price model lab</h1>{nav}</nav><main>
<h2>{html.escape(title)}</h2><p class="lead">{lead}</p>{body}</main>
<script>{JS}</script><script>const D = {json.dumps(clean(data))};</script><script>{script}</script></body></html>"""


def find_plotly() -> Path | None:
    try:
        import plotly  # noqa
        p = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        if p.exists():
            return p
    except ImportError:
        pass
    home = Path.home()
    for c in [home / "anaconda3" / "Lib" / "site-packages", home / "miniconda3" / "Lib" / "site-packages",
              *(home / "anaconda3" / "lib").glob("python3*/site-packages"), *(Path(sys.prefix) / "lib").glob("python3*/site-packages")]:
        p = c / "plotly" / "package_data" / "plotly.min.js"
        if p.exists():
            return p
    return None


def build(run: Run):
    out = run.root / "site"
    (out / "assets").mkdir(parents=True, exist_ok=True)
    src = find_plotly()
    if src and not (out / "assets" / "plotly.min.js").exists():
        shutil.copy(src, out / "assets" / "plotly.min.js")
    ok = (out / "assets" / "plotly.min.js").exists()
    R = {st: run.load(st) for _, _, st in PAGES if st and run.done(st)}
    if "test" in R and "lgbm" in R:
        R["test"] = dict(R["test"], rows=R["test"]["rows"] + R["lgbm"]["test_rows"])
    for file, label, st in PAGES:
        if st and st not in R:
            body, data, script, lead = '<p class="note">This stage has not run yet.</p>', {}, "", ""
        else:
            lead, body, data, script = BUILDERS[file](R, run)
        (out / file).write_text(_page(file, label, lead, body, data, script, ok), encoding="utf-8")


# ============================================================================ pages
def p_index(R, run):
    t = R.get("test")
    tiles, rec = "", []
    data = {"test": t["rows"] if t else [], "R": {}}
    if t:
        allr = {r["model"]: r for r in t["rows"] if r["by"] == "all"}
        b, c, base = allr["best model"], allr["champion (current settings)"], allr["baseline"]
        nr = allr.get("best model without repeat sales")
        tiles += f"""<div class="tile"><div class="k">Best model, test months</div><div class="v">{b['median_abs_pct_error']:.1f}%</div>
<div class="k">median abs error ({t['test_months'][0]} to {t['test_months'][1]})</div></div>
<div class="tile"><div class="k">Current champion settings</div><div class="v">{c['median_abs_pct_error']:.1f}%</div><div class="k">same months, retrained the same way</div></div>
<div class="tile"><div class="k">Baseline (local reference only)</div><div class="v">{base['median_abs_pct_error']:.1f}%</div><div class="k">no model</div></div>
<div class="tile"><div class="k">Best model within 10%</div><div class="v">{b['within_10pct']:.0f}%</div><div class="k">champion {c['within_10pct']:.0f}%</div></div>"""
        rec.append(f"The best lab model cuts the test error from {c['median_abs_pct_error']:.2f}% (champion settings) to "
                   f"{b['median_abs_pct_error']:.2f}%, and the baseline is {base['median_abs_pct_error']:.2f}%.")
        lg = allr.get("LightGBM (Optuna)")
        if lg:
            lg2 = allr.get("LightGBM without repeat sales")
            rec.append(f"LightGBM tuned with Optuna: {lg['median_abs_pct_error']:.2f}% on the test months"
                       + (f" ({lg2['median_abs_pct_error']:.2f}% without repeat sales)" if lg2 else "")
                       + f", against {b['median_abs_pct_error']:.2f}% for the tuned scikit-learn model.")
        if nr:
            rec.append(f"Without the repeat-sales features (which the postcode-level map cannot use, because it has no "
                       f"particular property) it scores {nr['median_abs_pct_error']:.2f}%. That is the fair figure for the map.")
    cap = R.get("capacity")
    if cap:
        m = cap["machine"]
        tiles += f"""<div class="tile"><div class="k">This PC</div><div class="v">{m['ram_gb']:.0f} GB</div>
<div class="k">{m['cpu_cores']} cores / {m['cpu_threads']} threads, {m['disk_free_gb']:.0f} GB disk free</div></div>"""
        en, be = cap["enough"], cap["best"]
        top_rows = max(c['rows'] for c in cap['cells'] if c['status'] == 'ok')
        peak = max(c.get('peak_gb', 0) for c in cap['cells'])
        slow = max(c.get('fit_s', 0) for c in cap['cells']) / 60
        if en['rows'] >= top_rows:
            rec.append(f"Capacity: every run fitted, up to all {top_rows:,} training rows, peaking at {peak:.1f} GB of {m['ram_gb']:.0f} GB. "
                       f"Error was still falling at the full data and with the biggest trees ({be['leaves']} leaves), so on this PC the limit "
                       f"is fit time ({slow:.0f} min for the largest grid run), not memory.")
        else:
            rec.append(f"Capacity: every run fitted (peak {peak:.1f} GB). More rows stop helping at about {en['rows']:,} "
                       f"({be['leaves']} leaves).")
    sel, tun = R.get("selection"), R.get("tuning")
    if sel and tun:
        p = tun["best"]["params"]
        rec.append(f"Features: {len(tun['features'])} chosen from {sel['n_candidates']} candidates. Settings: "
                   + ", ".join(f"{k} {round(v, 3) if isinstance(v, float) else v}" for k, v in p.items()) + ".")
    tm = R.get("time")
    if tm:
        tt = {r["setting"]: r for r in tm["results"] if r["horizon"] == "test months"}
        rec.append("Time variables on the test months: " + ", ".join(f"{k} {v['median_abs_pct_error']:.2f}%" for k, v in tt.items())
                   + f". The configured setting is <code>{tm['configured']}</code>.")
    ex = R.get("extra")
    if ex:
        rec.append("Best extra data to add next: " + "; ".join(i["name"] for i in ex["ideas"][:3]) + ".")
    body = f'<div class="tiles">{tiles}</div><div class="card"><h3 style="margin-top:0">Summary and recommendation</h3><ul>' + \
        "".join(f"<li>{r}</li>" for r in rec) + "</ul></div>"
    body += '<h3>Test error by model</h3><p class="note">Median absolute % error on the three test months, which no stage used for any choice.</p><div id="c1" class="chart" style="height:320px"></div>'
    body += '<h3>Pages</h3><ul>' + "".join(f'<li><a href="{f}">{t}</a></li>' for f, t, s in PAGES[1:]) + "</ul>"
    script = """const a = D.test.filter(r => r.by === 'all');
chart('c1', [{type:'bar', orientation:'h', y:a.map(r=>r.model), x:a.map(r=>r.median_abs_pct_error), marker:{color:a.map((r,i)=>r.model==='best model'?S(0):r.model.startsWith('LightGBM')?S(2):css('--muted'))},
 text:a.map(r=>pct(r.median_abs_pct_error,2)), textposition:'outside', hovertemplate:'%{y}: %{x:.2f}%<extra></extra>'}],
 {xaxis:{title:'median abs error (%)', rangemode:'tozero'}, margin:{l:230,r:40,t:10,b:40}});"""
    lead = ("A workflow around the step 5 house price model: splits, how much this PC can take, new features, "
            "correlation, selection, tuning, a final test, and plots of what the model learned. Research only: the "
            "champion in 5_models/ is not changed.")
    return lead, body, data, script


def p_splits(R, run):
    s = R["splits"]
    lead = ("Train on earlier months, choose on the validation months, and score once on the test months. "
            "Random and district splits are shown for comparison: they mix future sales into training.")
    body = """<div id="c1" class="chart" style="height:300px"></div><p class="note">Sales per month in each part of the time split.
2020 is not shown: it only feeds the local reference.</p><h3>Error estimated by each kind of split</h3>
<p class="note">Same model (champion settings, same number of training rows). {verdict}</p><div id="t1"></div><div id="c2" class="chart" style="height:280px"></div>"""
    e = {r["split"].split()[0].rstrip(":"): r["median_abs_pct_error"] for r in s["rows"]}
    verdict = (f"Random split {e['random']:.2f}% v time split {e['time']:.2f}% ({e['random'] - e['time']:+.2f} points); "
               f"district split {e['spatial']:.2f}% ({e['spatial'] - e['time']:+.2f}). ")
    verdict += ("Here the random split is barely more optimistic than the time split, because the local reference already uses "
                "only earlier sales and the target is the gap from it, so little of the future leaks in. "
                if abs(e['random'] - e['time']) < 0.2 else
                "The random split is optimistic: held-out sales have neighbours from the same month in training. ")
    verdict += ("Holding out whole districts is harder: the model must generalise to unseen areas (the local reference still carries "
                "their price level). The time split is the honest one for predicting next month's sales.")
    body = body.replace("{verdict}", verdict)
    script = """const b = D.by_month; const ks = ['train','valid','test'];
chart('c1', ks.filter(k=>b[k]).map((k,i)=>({type:'bar', name:k, x:b.month, y:b[k], marker:{color:S(i)}})), {barmode:'stack', yaxis:{title:'sales'}});
table('t1', [{k:'split',t:'Split'}, N, E, W10, W20, {k:'fit_s',t:'Fit (s)',n:1,f:v=>fmt(v)}], D.rows);
chart('c2', [{type:'bar', orientation:'h', y:D.rows.map(r=>r.split), x:D.rows.map(r=>r.median_abs_pct_error), marker:{color:S(0)},
 text:D.rows.map(r=>pct(r.median_abs_pct_error,2)), textposition:'outside'}], {margin:{l:300,r:40,t:10,b:40}, xaxis:{title:'median abs error (%)'}});"""
    m = s["months"]
    body = f"""<div class="tiles">{''.join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v[2]:,}</div><div class="k">{v[0]} to {v[1]}</div></div>' for k, v in m.items())}</div>""" + body
    return lead, body, s, script


def p_capacity(R, run):
    c = R["capacity"]
    m = c["machine"]
    lead = (f"How many training rows and how complex a model this PC ({m['ram_gb']:.0f} GB RAM, {m['cpu_cores']} cores, "
            f"{m['cpu_threads']} threads) can take. Each run is HistGradientBoosting with a fixed number of trees, in its own "
            f"process, stopped if memory passes {c['memory_limit_pct']}%.")
    en, be = c["enough"], c["best"]
    body = f"""<div class="tiles"><div class="tile"><div class="k">Best validation error</div><div class="v">{be['valid_err']:.2f}%</div>
<div class="k">{be['rows']:,} rows, {be['leaves']} leaves</div></div><div class="tile"><div class="k">More rows stop helping at</div>
<div class="v">{en['rows']:,}</div><div class="k">within 0.1 points of the best</div></div><div class="tile"><div class="k">Largest run</div>
<div class="v">{max(x.get('peak_gb', 0) for x in c['cells']):.1f} GB</div><div class="k">peak memory of one fit</div></div>
<div class="tile"><div class="k">Slowest fit</div><div class="v">{max(x.get('fit_s', 0) for x in c['cells']) / 60:.0f} min</div><div class="k">{run.cfg['capacity']['max_iter']:,} trees</div></div></div>
<h3>Learning curve</h3><p class="note">Validation error against training rows, one line per tree size (leaf nodes). Click a "(train)" legend entry to add the error on the training rows themselves: the gap between the two is overfitting.</p>
<div id="c1" class="chart"></div><div class="grid2"><div><h3>Fit time</h3><div id="c2" class="chart" style="height:320px"></div></div>
<div><h3>Peak memory</h3><div id="c3" class="chart" style="height:320px"></div></div></div>
<h3>Error by number of trees</h3><p class="note">Pick a run to see how the validation error changes as trees are added.</p><select id="pick"></select><div id="c4" class="chart" style="height:340px"></div>
<h3>All runs</h3><div id="t1"></div>"""
    script = """const ok = D.cells.filter(c=>c.status==='ok'); const L = [...new Set(D.cells.map(c=>c.leaves))];
const line = (k, dash) => L.map((l,i)=>{const r=ok.filter(c=>c.leaves===l).sort((a,b)=>a.rows-b.rows);
 return {x:r.map(c=>c.rows), y:r.map(c=>c[k]), name:l+' leaves'+(dash?' (train)':''), mode:'lines+markers', line:{color:S(i),width:2,dash:dash?'dot':'solid'}, marker:{size:8}, visible:dash?'legendonly':true};});
chart('c1', [...line('valid_err'), ...line('train_err', true)], {xaxis:{type:'log', title:'training rows'}, yaxis:{title:'median abs error (%)'}});
chart('c2', line('fit_s'), {xaxis:{type:'log', title:'training rows'}, yaxis:{title:'seconds'}});
chart('c3', line('peak_gb').concat([{x:[ok[0].rows, Math.max(...ok.map(c=>c.rows))], y:[D.machine.ram_gb*D.memory_limit_pct/100, D.machine.ram_gb*D.memory_limit_pct/100], mode:'lines', name:'memory limit', line:{color:css('--muted'),dash:'dash'}}]),
 {xaxis:{type:'log', title:'training rows'}, yaxis:{title:'GB'}});
const sel = document.getElementById('pick'); ok.forEach((c,i)=>{const o=document.createElement('option'); o.value=i; o.text=`${c.rows.toLocaleString()} rows, ${c.leaves} leaves`; sel.appendChild(o);});
const drawIt = () => { const c = ok[sel.value]; const it = Object.keys(c.curve).map(Number).sort((a,b)=>a-b);
 chart('c4', [{x:it, y:it.map(i=>c.curve[i]), mode:'lines+markers', line:{color:S(0),width:2}, marker:{size:8}, name:'validation'}], {xaxis:{title:'trees'}, yaxis:{title:'median abs error (%)'}}); };
sel.onchange = drawIt; sel.value = ok.indexOf(ok.reduce((a,b)=>a.valid_err<b.valid_err?a:b)); drawIt();
table('t1', [{k:'rows',t:'Rows',n:1,f:v=>fmt(v)}, {k:'leaves',t:'Leaves',n:1}, {k:'status',t:'Status'}, {k:'valid_err',t:'Valid error',n:1,f:v=>pct(v,2)},
 {k:'train_err',t:'Train error',n:1,f:v=>pct(v,2)}, {k:'fit_s',t:'Fit (s)',n:1,f:v=>fmt(v)}, {k:'predict_s_per_100k',t:'Predict s / 100k',n:1,f:v=>fmt(v)},
 {k:'peak_gb',t:'Peak GB',n:1,f:v=>v==null?'–':v.toFixed(2)}, {k:'note',t:'Note'}], D.cells);"""
    return lead, body, c, script


def p_features(R, run):
    f = R["features"]
    lead = ("New candidate features, added group by group to the champion's set (HistGradientBoosting, champion settings, "
            "same training rows), scored on the validation months. Every sale-based feature uses only earlier months.")
    groups = "".join(f"<li><b>{g}</b> ({len(v)}): " + ", ".join(f"<code>{c}</code>" for c in v[:14]) + (" …" if len(v) > 14 else "") + "</li>"
                     for g, v in f["groups"].items())
    body = f"""<div id="c1" class="chart" style="height:360px"></div><div id="t1"></div>
<h3>Feature groups</h3><ul class="note">{groups}</ul><p class="note">Time variables (time_*) are switched by <code>time_features</code> in config/5_model_lab.yaml
(this run: <code>{f['time_setting']}</code>); see page 7b. Trees are unaffected by log or capped versions of a column (same order), so those are only used inside the ridge model.</p>
<h3>Definitions of the engineered features</h3><div id="t2"></div>
<h3>Leakage checks</h3><p class="note">Recomputed from the raw sales for a sample, plus a scan of every feature's rank correlation with the
gap in training and validation months. A flag means the correlation is strong (|rho| &gt; 0.5) or shifts between periods by more than 0.15: worth a look, not proof of a leak.</p>
<div id="t3"></div><div id="t4"></div>"""
    notes = [{"feature": k, "definition": v} for k, v in f["notes"].items()]
    script = """const r = D.rows.filter(x=>x.kind!=='ridge');
chart('c1', [{type:'bar', x:r.map(x=>x.step), y:r.map(x=>x.median_abs_pct_error), marker:{color:r.map(x=>x.kind==='cumulative'?S(0):S(2))},
 text:r.map(x=>pct(x.median_abs_pct_error,2)), textposition:'outside', hovertemplate:'%{x}: %{y:.2f}%<extra></extra>'}],
 {yaxis:{title:'validation median abs error (%)', range:[Math.min(...r.map(x=>x.median_abs_pct_error))-0.5, Math.max(...r.map(x=>x.median_abs_pct_error))+0.3]}, margin:{l:60,r:20,t:10,b:150}});
table('t1', [{k:'step',t:'Features'}, {k:'kind',t:'Kind'}, {k:'n_features',t:'Columns',n:1}, E, W10, W20, {k:'fit_s',t:'Fit (s)',n:1,f:v=>fmt(v)}], D.rows);
table('t2', [{k:'feature',t:'Feature',f:v=>'<code>'+v+'</code>'}, {k:'definition',t:'Definition'}], D.notes_rows);
table('t3', [{k:'check',t:'Check'}, {k:'sample',t:'Sample',n:1}, {k:'max_abs_diff',t:'Max diff',n:1,f:v=>v==null?'–':v.toExponential(1)}, {k:'passed',t:'Result',f:v=>v?'<span class="ok">passed</span>':'<span class="flag">failed</span>'}], D.checks);
table('t4', [{k:'feature',t:'Feature'}, {k:'group',t:'Group'}, {k:'rho_train',t:'rho train',n:1,f:v=>v==null?'–':v.toFixed(3)}, {k:'rho_valid',t:'rho valid',n:1,f:v=>v==null?'–':v.toFixed(3)},
 {k:'missing_pct',t:'Missing',n:1,f:v=>pct(v)}, {k:'flag',t:'Flag',f:v=>v?'<span class="flag">check</span>':''}], D.leak_corr);"""
    return lead, body, dict(f, notes_rows=notes), script


def p_correlation(R, run):
    c = R["correlation"]
    lead = (f"Correlations between the candidate features on {c['rows']:,} training sales (missing values filled with the "
            "median). Features are ordered by hierarchical clustering so related ones sit together.")
    body = """<label>Matrix: <select id="m"><option value="spearman">Spearman (rank)</option><option value="pearson">Pearson</option></select></label>
<div id="c1" class="chart" style="height:900px"></div><h3>Clusters of highly correlated features</h3><p class="note">Groups whose members all link at |Spearman| ≥ 0.9.
Trees cope with these, but they split importance between members and slow fitting; the ridge model's coefficients become unstable.</p><div id="cl" class="note"></div>
<h3>Correlation with the target and VIF</h3><p class="note">Target = gap between the log price and the local reference. VIF (variance inflation factor) is for the ridge model, after its log transforms:
above 10 means a column is mostly explained by the others.</p><div id="c2" class="chart" style="height:460px"></div><div id="t1"></div>
<h3>Most correlated pairs</h3><div id="t2"></div>"""
    script = """function hm(){const k=document.getElementById('m').value;
chart('c1', [{type:'heatmap', z:D[k], x:D.order, y:D.order, zmin:-1, zmax:1, colorscale:[[0,css('--neg')],[0.5,css('--mid')],[1,css('--pos')]],
 hovertemplate:'%{y}<br>%{x}<br>rho %{z:.3f}<extra></extra>'}], {margin:{l:260,r:20,t:10,b:240}, xaxis:{tickfont:{size:9}}, yaxis:{tickfont:{size:9}, autorange:'reversed'}});}
document.getElementById('m').onchange=hm; hm();
document.getElementById('cl').innerHTML = '<ol>' + D.clusters.map(c=>'<li>'+c.map(x=>'<code>'+x+'</code>').join(', ')+'</li>').join('') + '</ol>';
const t = D.target.slice().sort((a,b)=>Math.abs(b.spearman)-Math.abs(a.spearman)).slice(0,30);
chart('c2', [{type:'bar', orientation:'h', y:t.map(x=>x.feature), x:t.map(x=>x.spearman), marker:{color:t.map(x=>x.spearman>0?css('--pos'):css('--neg'))}, hovertemplate:'%{y}: %{x:.3f}<extra></extra>'}],
 {margin:{l:260,r:20,t:10,b:40}, yaxis:{autorange:'reversed', tickfont:{size:10}}, xaxis:{title:'Spearman correlation with the gap (top 30)'}});
table('t1', [{k:'feature',t:'Feature'}, {k:'spearman',t:'Spearman v target',n:1,f:v=>v.toFixed(3)}, {k:'pearson',t:'Pearson v target',n:1,f:v=>v.toFixed(3)},
 {k:'vif',t:'VIF',n:1,f:v=>v>1000?'>1000':v.toFixed(1)}], D.target);
table('t2', [{k:'a',t:'Feature A'}, {k:'b',t:'Feature B'}, {k:'spearman',t:'Spearman',n:1,f:v=>v.toFixed(3)}, {k:'pearson',t:'Pearson',n:1,f:v=>v.toFixed(3)}], D.pairs.slice(0,150));"""
    return lead, body, c, script


def p_selection(R, run):
    s = R["selection"]
    lead = ("Permutation importance on the validation months (how much the error grows when a column is shuffled), then "
            "near duplicates removed and the error measured for the top k features.")
    body = f"""<div class="tiles"><div class="tile"><div class="k">Candidates</div><div class="v">{s['n_candidates']}</div><div class="k">all features: {s['all_features_err']:.2f}%</div></div>
<div class="tile"><div class="k">Near duplicates removed</div><div class="v">{len(s['dropped'])}</div><div class="k">|Spearman| above {run.cfg.get('near_duplicate_rho', 0.95)}</div></div>
<div class="tile"><div class="k">Chosen</div><div class="v">{s['chosen_k']}</div><div class="k">smallest set within 0.05 points of the best</div></div></div>
<h3>Error v number of features</h3><div id="c1" class="chart" style="height:340px"></div>
<h3>Permutation importance (top 40)</h3><p class="note">Increase in mean absolute error of the gap when the column is shuffled; bars show ±1 sd over 3 repeats. SHAP values for the LightGBM model are on page 9b.</p>
<div id="c2" class="chart" style="height:780px"></div><h3>Chosen features</h3><p class="note">{', '.join(f'<code>{c}</code>' for c in s['chosen'])}</p>
<h3>Removed as near duplicates</h3><div id="t1"></div><h3>All importances</h3><div id="t2"></div>"""
    script = """chart('c1', [{x:D.sweep.map(r=>r.k), y:D.sweep.map(r=>r.median_abs_pct_error), mode:'lines+markers', line:{color:S(0),width:2}, marker:{size:8}, name:'validation',
 hovertemplate:'top %{x}: %{y:.2f}%<extra></extra>'}, {x:[D.chosen_k], y:[D.sweep.find(r=>r.k===D.chosen_k).median_abs_pct_error], mode:'markers', marker:{size:14, color:S(1)}, name:'chosen'}],
 {xaxis:{title:'number of features (most important first)'}, yaxis:{title:'median abs error (%)'}});
const im = D.importance.slice(0,40);
chart('c2', [{type:'bar', orientation:'h', y:im.map(r=>r.feature), x:im.map(r=>r.importance), error_x:{type:'data', array:im.map(r=>r.std), color:css('--muted')}, marker:{color:S(0)}}],
 {margin:{l:260,r:20,t:10,b:40}, yaxis:{autorange:'reversed', tickfont:{size:10}}, xaxis:{title:'increase in MAE of the log gap'}});
table('t1', [{k:'f',t:'Removed'}, {k:'why',t:'Why'}], Object.entries(D.dropped).map(([f,why])=>({f,why})));
table('t2', [{k:'feature',t:'Feature'}, {k:'importance',t:'Importance',n:1,f:v=>v.toExponential(2)}, {k:'std',t:'sd',n:1,f:v=>v.toExponential(1)}], D.importance);"""
    return lead, body, s, script


def p_tuning(R, run):
    t = R["tuning"]
    lead = (f"Random search over HistGradientBoosting settings on the chosen features ({len(t['features'])}), "
            f"{len(t['trials'])} trials scored on the validation months, then the best settings refitted on more rows. "
            "LightGBM tuned with Optuna is on page 6b.")
    b = t["best"]
    body = f"""<div class="tiles"><div class="tile"><div class="k">Best trial</div><div class="v">{b['median_abs_pct_error']:.2f}%</div><div class="k">trial {b['trial']} ({b['n_iter']} trees)</div></div>
<div class="tile"><div class="k">Trial 0 (champion settings)</div><div class="v">{t['trials'][0]['median_abs_pct_error']:.2f}%</div><div class="k">same features</div></div>
<div class="tile"><div class="k">Training rows used</div><div class="v">{t['best_rows']:,}</div><div class="k">for the final model</div></div>
<div class="tile"><div class="k">Ridge, best alpha</div><div class="v">{t['ridge_best']['median_abs_pct_error']:.2f}%</div><div class="k">alpha {t['ridge_best']['alpha']}</div></div></div>
<h3>Trials</h3><p class="note">Each dot is one trial; the line is the best so far.</p><div id="c1" class="chart" style="height:340px"></div>
<h3>Error against each setting</h3><select id="p"></select><div id="c2" class="chart" style="height:340px"></div>
<div class="grid2"><div><h3>More rows with the best settings</h3><div id="c3" class="chart" style="height:300px"></div></div>
<div><h3>Ridge alpha</h3><div id="c4" class="chart" style="height:300px"></div></div></div><h3>All trials</h3><div id="t1"></div>"""
    script = """const T = D.trials; let best=1e9; const bs = T.map(t=>best=Math.min(best,t.median_abs_pct_error));
chart('c1', [{x:T.map(t=>t.trial), y:T.map(t=>t.median_abs_pct_error), mode:'markers', marker:{size:9,color:T.map(t=>t.params.loss==='absolute_error'?S(1):S(0))}, name:'trial',
 text:T.map(t=>JSON.stringify(t.params)), hovertemplate:'trial %{x}: %{y:.2f}%<br>%{text}<extra></extra>'}, {x:T.map(t=>t.trial), y:bs, mode:'lines', line:{color:css('--muted'),width:2}, name:'best so far'}],
 {xaxis:{title:'trial'}, yaxis:{title:'validation median abs error (%)'}});
const keys = Object.keys(T[T.length-1].params); const ps = document.getElementById('p');
keys.forEach(k=>{const o=document.createElement('option'); o.text=k; ps.appendChild(o);});
const drawP = () => {const k=ps.value; chart('c2', [{x:T.map(t=>t.params[k]), y:T.map(t=>t.median_abs_pct_error), mode:'markers', marker:{size:9,color:S(0)}, hovertemplate:k+' %{x}: %{y:.2f}%<extra></extra>'}],
 {xaxis:{title:k, type:['learning_rate','l2_regularization'].includes(k)?'log':'-'}, yaxis:{title:'median abs error (%)'}});}; ps.onchange=drawP; drawP();
chart('c3', [{x:D.scale.map(s=>s.rows), y:D.scale.map(s=>s.median_abs_pct_error), mode:'lines+markers', line:{color:S(0),width:2}, marker:{size:8}}], {xaxis:{type:'log',title:'training rows'}, yaxis:{title:'median abs error (%)'}});
chart('c4', [{x:D.ridge.map(s=>s.alpha), y:D.ridge.map(s=>s.median_abs_pct_error), mode:'lines+markers', line:{color:S(2),width:2}, marker:{size:8}}], {xaxis:{type:'log',title:'alpha'}, yaxis:{title:'median abs error (%)'}});
table('t1', [{k:'trial',t:'Trial',n:1}, E, W10, {k:'n_iter',t:'Trees',n:1}, {k:'fit_s',t:'Fit (s)',n:1,f:v=>fmt(v)}, ...keys.map(k=>({k:k,t:k,n:1,f:(v,r)=>{const x=r.params[k]; return typeof x==='number'?fmt(x):x;}}))], T);"""
    return lead, body, t, script


def p_test(R, run):
    t = R["test"]
    lead = (f"The only stage that looks at the test months ({t['test_months'][0]} to {t['test_months'][1]}). All models are "
            f"trained on every month before them. 'Champion (current settings)' retrains the current step 5 model the same way.")
    body = """<div id="t0"></div><h3>By region</h3><div id="c1" class="chart" style="height:420px"></div>
<h3>By property type</h3><div id="c2" class="chart" style="height:320px"></div><h3>By month</h3><div id="c3" class="chart" style="height:300px"></div>
<h3>All breakdowns</h3><label>Model: <select id="mm"></select></label><div id="t1"></div>"""
    script = """const all = D.rows.filter(r=>r.by==='all'); const models = all.map(r=>r.model);
table('t0', [{k:'model',t:'Model'}, N, E, W10, W20, {k:'rmse_log',t:'RMSE (log)',n:1,f:v=>v.toFixed(4)}], all);
const RN = {E12000001:'North East',E12000002:'North West',E12000003:'Yorkshire and the Humber',E12000004:'East Midlands',E12000005:'West Midlands',
 E12000006:'East of England',E12000007:'London',E12000008:'South East',E12000009:'South West',W92000004:'Wales'}; const TN={D:'Detached',S:'Semi',T:'Terraced',F:'Flat'};
const by = (b, id, nm) => chart(id, models.map((m,i)=>{const r=D.rows.filter(x=>x.model===m && x.by===b && x.n>=30); return {type:'bar', name:m, x:r.map(x=>nm?(nm[x.group]||x.group):ML(x.group)), y:r.map(x=>x.median_abs_pct_error), marker:{color:S(i)},
 hovertemplate:m+'<br>%{x}: %{y:.2f}%<extra></extra>'};}), {barmode:'group', yaxis:{title:'median abs error (%)'}});
by('region','c1',RN); by('property_type','c2',TN); by('month','c3');
// groups with fewer than 30 sales (e.g. postcodes with no region) are left out of the charts but kept in the table
const mm = document.getElementById('mm'); models.forEach(m=>{const o=document.createElement('option'); o.text=m; mm.appendChild(o);});
const dt = () => table('t1', [{k:'by',t:'By'}, {k:'group',t:'Group',f:v=>RN[v]||TN[v]||ML(v)}, N, E, W10, W20, {k:'bias_pct',t:'Bias',n:1,f:v=>v==null?'–':(v>0?'+':'')+v.toFixed(1)+'%'}],
 D.rows.filter(r=>r.model===mm.value)); mm.value='best model'; mm.onchange=dt; dt();"""
    return lead, body, t, script


def p_time(R, run):
    t = R["time"]
    lead = ("Three settings for time variables, switched by <code>time_features</code> in config/5_model_lab.yaml "
            f"(configured: <code>{t['configured']}</code>). Each is trained on the months before the evaluation window "
            f"with the tuned settings and the chosen non-time features, on {run.cfg.get('time_rows', run.cfg.get('study_rows')):,} "
            "training rows (so errors are a little higher than the final test, which used all rows).")
    var_rows = [{"group": g, "feature": c, "definition": t["notes"].get(c, "")} for g, cols in t["variables"].items() for c in cols]
    set_rows = [{"setting": k, "includes": v} for k, v in t["settings"].items()]
    tt = {(r["horizon"], r["setting"]): r for r in t["results"]}
    def e(h, st):
        return tt[(h, st)]["median_abs_pct_error"]
    summ = (f"On the test months the three settings score {e('test months', 'none'):.2f}%, {e('test months', 'seasonal'):.2f}% "
            f"and {e('test months', 'all'):.2f}% (none, seasonal, all); over the 9 month horizon {e('9 month horizon', 'none'):.2f}%, "
            f"{e('9 month horizon', 'seasonal'):.2f}% and {e('9 month horizon', 'all'):.2f}%. ")
    spread = max(r["median_abs_pct_error"] for r in t["results"] if r["horizon"] == "test months") -         min(r["median_abs_pct_error"] for r in t["results"] if r["horizon"] == "test months")
    summ += ("The differences are within noise: the gap from the local reference already absorbs inflation, because the reference "
             "is rebuilt from the latest 12 months for every sale. Keeping <code>seasonal</code> (or <code>none</code>) is the safer choice."
             if spread < 0.15 else "")
    body = f"""<div class="card note">{summ}</div><div id="t0"></div><h3>Results</h3><div id="t1"></div>
<h3>Drift month by month</h3><p class="note">Median absolute error and bias (mean prediction against actual) in each month after training ends.
The 9 month horizon stops training 6 months earlier, to show how each setting ages.</p>
<div class="grid2"><div id="c1" class="chart" style="height:340px"></div><div id="c2" class="chart" style="height:340px"></div></div>
<div class="card note"><b>Trees cannot extrapolate a time index.</b> A tree model splits on values seen in training, so every month after the
training period is treated like the last training month: <code>time_index</code> adds nothing once you predict beyond it, and can hurt if the last
months were unusual. Market momentum carries the recent trend forward in a form trees can use, because its values in new months stay within the range already seen.</div>
<h3>Time variables</h3><div id="t2"></div>"""
    script = """table('t0', [{k:'setting',t:'Setting'}, {k:'includes',t:'Includes'}], D.set_rows);
table('t1', [{k:'horizon',t:'Window'}, {k:'setting',t:'Setting'}, {k:'train_to',t:'Trained to'}, {k:'n_features',t:'Columns',n:1}, N, E, W10, W20], D.results);
const st = ['none','seasonal','all'];
const tr = (k) => D.results.flatMap(r=>{const i=st.indexOf(r.setting); return [{x:r.by_month.map(m=>m.month), y:r.by_month.map(m=>m[k]), name:r.setting+' ('+r.horizon+')', mode:'lines+markers',
 line:{color:S(i), width:2, dash:r.horizon==='test months'?'solid':'dot'}, marker:{size:8}}];});
chart('c1', tr('median_abs_pct_error'), {yaxis:{title:'median abs error (%)'}, legend:{orientation:'h', x:0, y:1.02, yanchor:'bottom'}});
chart('c2', tr('bias_pct'), {yaxis:{title:'bias (%)', zeroline:true}, legend:{orientation:'h', x:0, y:1.02, yanchor:'bottom'}});
table('t2', [{k:'group',t:'Group'}, {k:'feature',t:'Variable',f:v=>'<code>'+v+'</code>'}, {k:'definition',t:'Definition'}], D.var_rows);"""
    return lead, body, dict(t, var_rows=var_rows, set_rows=set_rows), script


def p_ave(R, run):
    a = R["ave"]
    lead = ("Actual v expected on the test months, for the best model: sales are grouped by a feature and the mean actual "
            "value is compared with the mean prediction. Lines close together = no systematic error for that group.")
    body = """<label>Feature: <select id="f"></select></label> <label>Show: <select id="v"><option value="gap">gap from the local reference (log)</option>
<option value="price">price (£)</option></select></label><div id="c1" class="chart" style="height:440px"></div>
<h3>Accumulated local effects (ALE)</h3><p class="note">How the prediction changes across a feature, measured within narrow bins so that correlated
features do not distort it (unlike a PDP). Centred on zero; the y axis is the change in the log gap (0.1 ≈ 10% price).</p>
<label>Feature: <select id="g"></select></label><div id="c2" class="chart" style="height:380px"></div>"""
    script = """const fs = document.getElementById('f'), vs = document.getElementById('v');
D.features.forEach((x,i)=>{const o=document.createElement('option'); o.value=i; o.text=x.feature; fs.appendChild(o);});
const draw = () => {const x = D.features[fs.value], p = vs.value==='price'; const a = p?x.actual_price:x.actual_gap, e = p?x.pred_price:x.pred_gap;
 chart('c1', [{type:'bar', x:x.label, y:x.n, name:'sales', yaxis:'y2', marker:{color:css('--line')}, hovertemplate:'%{x}: %{y:,} sales<extra></extra>'},
  {x:x.label, y:a, name:'actual', mode:'lines+markers', line:{color:S(0),width:2}, marker:{size:8}},
  {x:x.label, y:e, name:'expected (model)', mode:'lines+markers', line:{color:S(1),width:2}, marker:{size:8}}],
  {yaxis:{title:p?'mean price (£)':'mean log gap', overlaying:'y2'}, yaxis2:{side:'right', showgrid:false, title:'sales', rangemode:'tozero'}, xaxis:{title:x.feature, type:'category'}});};
fs.onchange = vs.onchange = draw; draw();
const gs = document.getElementById('g'); D.ale.forEach((x,i)=>{const o=document.createElement('option'); o.value=i; o.text=x.feature; gs.appendChild(o);});
const drawA = () => {const x = D.ale[gs.value];
 chart('c2', [{x:x.x, y:x.ale, mode:'lines+markers', line:{color:S(0),width:2}, marker:{size:6}, name:'ALE'}], {xaxis:{title:x.feature}, yaxis:{title:'effect on log gap'}});};
gs.onchange = drawA; drawA();"""
    return lead, body, a, script


def p_pdp(R, run):
    p = R["pdp"]
    lead = (f"Partial dependence (PDP: the average prediction as one feature is moved, others kept) and centred ICE lines "
            f"(the same for single sales, each starting at 0) for the top features, on {p['sample']:,} test sales.")
    body = """<label>Feature: <select id="f"></select></label><div id="c1" class="chart" style="height:440px"></div>
<p class="note">Thin lines: individual sales (centred ICE). Thick line: the average (PDP, also centred). Lines that fan out show the feature
interacts with others. Ticks on the x axis mark deciles of the feature. Y axis: change in the log gap.</p>
<h3>Interaction strength</h3><p class="note">Friedman's H² for pairs of the top 5 features: the share of their joint effect that is not the sum of the two separate effects.</p>
<div id="t1"></div><h3 id="tw">Two-way PDP</h3><div id="c2" class="chart" style="height:480px"></div>"""
    script = """const fs = document.getElementById('f'); D.one_way.forEach((x,i)=>{const o=document.createElement('option'); o.value=i; o.text=x.feature; fs.appendChild(o);});
const draw = () => {const x = D.one_way[fs.value]; const tr = x.ice_centred.map((y,i)=>({x:x.grid, y:y, mode:'lines', line:{color:S(0), width:1}, opacity:0.18, hoverinfo:'skip', showlegend:i===0, name:'ICE (one sale)'}));
 const lo = Math.min(...x.ice_centred.flat());
 tr.push({x:x.grid, y:x.pdp_centred, mode:'lines', line:{color:S(1), width:4}, name:'PDP (average)'});
 tr.push({x:x.deciles, y:x.deciles.map(()=>lo), mode:'markers', marker:{symbol:'line-ns-open', size:14, color:css('--muted')}, name:'deciles', hoverinfo:'x'});
 chart('c1', tr, {xaxis:{title:x.feature + (x.sales_with_value_pct<99 ? ` (only the ${x.sales_with_value_pct.toFixed(0)}% of sales that have a value)` : '')}, yaxis:{title:'change in log gap'}});};
fs.onchange = draw; draw();
table('t1', [{k:'a',t:'Feature A'}, {k:'b',t:'Feature B'}, {k:'h2',t:'H²',n:1,f:v=>v==null?'–':v.toFixed(3)}], D.h);
document.getElementById('tw').textContent = 'Two-way PDP: ' + D.two_way.a + ' × ' + D.two_way.b;
chart('c2', [{type:'contour', x:D.two_way.x, y:D.two_way.y, z:D.two_way.z[0].map((_,j)=>D.two_way.z.map(r=>r[j])), colorscale:[[0,css('--neg')],[0.5,css('--mid')],[1,css('--pos')]],
 colorbar:{title:'log gap'}, hovertemplate:D.two_way.a+' %{x}<br>'+D.two_way.b+' %{y}<br>prediction %{z:.3f}<extra></extra>'}], {xaxis:{title:D.two_way.a}, yaxis:{title:D.two_way.b}});"""
    return lead, body, p, script


def p_extra(R, run):
    e = R["extra"]
    lead = ("Datasets that could make the model better, ranked by expected benefit for the effort. Research only: nothing "
            "here was downloaded. 'In sources.yaml' means the GeoData pipeline already pulls that source (perhaps not these columns).")
    body = '<div id="t1"></div>'
    script = """table('t1', [{k:'rank',t:'#',n:1}, {k:'name',t:'Dataset'}, {k:'adds',t:'What it adds'}, {k:'benefit',t:'Benefit'}, {k:'why',t:'Why'}, {k:'effort',t:'Effort'},
 {k:'licence',t:'Licence'}, {k:'access',t:'Access'}, {k:'in_sources_yaml',t:'In sources.yaml',f:v=>v?'yes':'no'}, {k:'url',t:'Link',f:v=>v?`<a href="${v}">link</a>`:''}], D.ideas);"""
    return lead, body, e, script


def p_lgbm(R, run):
    g = R["lgbm"]
    lead = (f"LightGBM tuned with Optuna (TPE sampler) on the same {len(g['features'])} chosen features and "
            f"{run.cfg.get('study_rows'):,} training rows, with early stopping on the validation months choosing the "
            "number of trees. The best settings are then refitted on more rows, and finally on every month before the test months.")
    t = {r["model"]: r for r in g["test_rows"] if r["by"] == "all"}
    lg = t.get("LightGBM (Optuna)", {})
    body = f"""<div class="tiles"><div class="tile"><div class="k">Best trial (validation)</div><div class="v">{g['best']['value']:.2f}%</div>
<div class="k">trial {g['best']['trial']} of {len(g['trials'])}</div></div><div class="tile"><div class="k">Test months</div>
<div class="v">{lg.get('median_abs_pct_error', 0):.2f}%</div><div class="k">{g['train_rows']:,} rows, {g['rounds']:,} trees</div></div>
<div class="tile"><div class="k">Final fit</div><div class="v">{g['fit_s'] / 60:.0f} min</div><div class="k">on this PC</div></div></div>
<h3>Trials</h3><div id="c1" class="chart" style="height:340px"></div><h3>Error against each setting</h3><select id="p"></select>
<div id="c2" class="chart" style="height:340px"></div><h3>More rows with the best settings</h3><div id="c3" class="chart" style="height:300px"></div>
<h3>Test months</h3><div id="t0"></div><h3>All trials</h3><div id="t1"></div>"""
    script = """const T = D.trials; let best=1e9; const bs = T.map(t=>best=Math.min(best,t.median_abs_pct_error));
chart('c1', [{x:T.map(t=>t.trial), y:T.map(t=>t.median_abs_pct_error), mode:'markers', marker:{size:9,color:S(2)}, name:'trial', text:T.map(t=>JSON.stringify(t.params)),
 hovertemplate:'trial %{x}: %{y:.2f}%<br>%{text}<extra></extra>'}, {x:T.map(t=>t.trial), y:bs, mode:'lines', line:{color:css('--muted'),width:2}, name:'best so far'}],
 {xaxis:{title:'trial'}, yaxis:{title:'validation median abs error (%)'}});
const keys = Object.keys(D.best.params); const ps = document.getElementById('p'); keys.forEach(k=>{const o=document.createElement('option'); o.text=k; ps.appendChild(o);});
const drawP = () => {const k=ps.value; chart('c2', [{x:T.map(t=>t.params[k]), y:T.map(t=>t.median_abs_pct_error), mode:'markers', marker:{size:9,color:S(2)}, hovertemplate:k+' %{x}: %{y:.2f}%<extra></extra>'}],
 {xaxis:{title:k, type:['learning_rate','lambda_l2','num_leaves','min_child_samples'].includes(k)?'log':'-'}, yaxis:{title:'median abs error (%)'}});}; ps.onchange=drawP; drawP();
chart('c3', [{x:D.scale.map(s=>s.rows), y:D.scale.map(s=>s.median_abs_pct_error), mode:'lines+markers', line:{color:S(2),width:2}, marker:{size:8}}], {xaxis:{type:'log',title:'training rows'}, yaxis:{title:'median abs error (%)'}});
table('t0', [{k:'model',t:'Model'}, N, E, W10, W20], D.test_rows.filter(r=>r.by==='all'));
table('t1', [{k:'trial',t:'Trial',n:1}, E, W10, {k:'n_iter',t:'Trees',n:1}, {k:'fit_s',t:'Fit (s)',n:1,f:v=>fmt(v)}, ...keys.map(k=>({k:k,t:k,n:1,f:(v,r)=>{const x=r.params[k]; return typeof x==='number'?fmt(x):x;}}))], T);"""
    return lead, body, g, script


def p_shap(R, run):
    h = R["shap"]
    lead = (f"SHAP values for the LightGBM model on {h['sample']:,} test sales: how much each feature pushed each "
            "sale's prediction up or down from the average (in log gap; 0.1 is about 10% of the price).")
    body = """<h3>Mean |SHAP| (top 30)</h3><div id="c1" class="chart" style="height:640px"></div>
<h3>Beeswarm (top 15)</h3><p class="note">One dot per sale. Position: effect on the prediction. Colour: the feature's value, from low (blue) to high (red); grey = missing.</p>
<div id="c2" class="chart" style="height:640px"></div><h3>Dependence</h3><label>Feature: <select id="f"></select></label><div id="c3" class="chart" style="height:400px"></div>"""
    script = """const im = D.importance.slice(0,30);
chart('c1', [{type:'bar', orientation:'h', y:im.map(r=>r.feature), x:im.map(r=>r.mean_abs_shap), marker:{color:S(2)}, hovertemplate:'%{y}: %{x:.4f}<extra></extra>'}],
 {margin:{l:260,r:20,t:10,b:40}, yaxis:{autorange:'reversed', tickfont:{size:10}}, xaxis:{title:'mean |SHAP| (log gap)'}});
const B = D.beeswarm; const tr = B.map((b,i)=>({type:'scatter', mode:'markers', x:b.shap, y:b.shap.map(()=>i + (Math.random()-0.5)*0.6), showlegend:false,
 marker:{size:4, color:b.value_pct.map(v=>v==null?0.5:v), colorscale:[[0,css('--neg')],[0.5,css('--mid')],[1,css('--pos')]], opacity:0.7, showscale:i===0, colorbar:{title:'value (pct)'}},
 hovertemplate:b.feature+': %{x:.3f}<extra></extra>'}));
chart('c2', tr, {yaxis:{tickvals:B.map((_,i)=>i), ticktext:B.map(b=>b.feature), autorange:'reversed', tickfont:{size:10}}, xaxis:{title:'SHAP value (effect on log gap)'}, margin:{l:260,r:20,t:10,b:40}});
const fs = document.getElementById('f'); D.dependence.forEach((x,i)=>{const o=document.createElement('option'); o.value=i; o.text=x.feature; fs.appendChild(o);});
const drawD = () => {const d = D.dependence[fs.value]; chart('c3', [{x:d.x, y:d.shap, mode:'markers', marker:{size:5, color:S(2), opacity:0.5}, hovertemplate:'%{x}: %{y:.3f}<extra></extra>'}],
 {xaxis:{title:d.feature}, yaxis:{title:'SHAP value'}});}; fs.onchange=drawD; drawD();"""
    return lead, body, h, script


BUILDERS = {"index.html": p_index, "splits.html": p_splits, "capacity.html": p_capacity, "features.html": p_features,
            "correlation.html": p_correlation, "selection.html": p_selection, "tuning.html": p_tuning, "test.html": p_test,
            "time.html": p_time, "ave.html": p_ave, "pdp.html": p_pdp, "extra.html": p_extra,
            "lgbm.html": p_lgbm, "shap.html": p_shap}
