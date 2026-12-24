"""Add a minimise/restore button for the answer tray on phones. Re-runnable."""
import sys
CSS = """  /* phones: hide the answer tray to see the map (Richard 21 Dec) */
  #traytog { display:none; }
  @media (max-width:760px) {
    #tray { transition:transform .25s ease; }
    #traytog { display:block; position:fixed; right:12px; z-index:3; bottom:calc(var(--trayh, 0px) - 4px);
      min-height:34px; padding:4px 12px; font-size:13px; font-weight:600; border-radius:999px;
      background:rgba(27,31,37,.94); color:var(--ink); border:1px solid var(--line); }
    body.traymin #tray { transform:translateY(100%); pointer-events:none; }
    body.traymin #traytog { bottom:calc(12px + env(safe-area-inset-bottom)); background:var(--blue); border-color:var(--blue); color:#fff; }
  }
  @media (prefers-reduced-motion:reduce) { #tray { transition:none; } }
"""
BTN = '<button id="traytog" type="button" aria-controls="tray" aria-expanded="true">Hide ▾</button>\n'
JS = """<script>
{ // phones: minimise the answer tray to look at the map
  const tray = document.getElementById('tray'), tog = document.getElementById('traytog');
  const setH = () => document.documentElement.style.setProperty('--trayh', tray.offsetHeight + 'px');
  const ro = new ResizeObserver(setH); ro.observe(tray); setH();
  tog.addEventListener('click', () => {
    const min = document.body.classList.toggle('traymin');
    tog.textContent = min ? 'Show answers ▴' : 'Hide ▾';
    tog.setAttribute('aria-expanded', String(!min));
  });
}
</script>
"""
for p in sys.argv[1:]:
    b = open(p, 'rb').read(); crlf = b'\r\n' in b
    s = b.decode('utf-8').replace('\r\n', '\n')
    if 'id="traytog"' in s: print(p, 'already patched'); continue
    assert s.count('</style>') == 1 and s.count('<div id="tray">') == 1 and s.count('</body>') == 1, p
    s = s.replace('</style>', CSS + '</style>').replace('<div id="tray">', BTN + '<div id="tray">').replace('</body>', JS + '</body>')
    if crlf: s = s.replace('\n', '\r\n')
    open(p, 'wb').write(s.encode('utf-8')); print(p, 'patched')
