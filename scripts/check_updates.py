#!/usr/bin/env python
"""Monthly update check for GeoData sources.

1. Checks every enabled source in config/1_extract.yaml for a new release.
2. Writes a report to <data_dir>/updates/ (report.md, latest.json).
3. If any source has a new release, re-downloads those sources, then reruns
   steps 2-4 once (local and --profile web). New Land Registry data also runs
   05_house_prices.py --monthly. Nothing is uploaded to the site.

Sources pinned to a year (MOT, air quality, Ofcom, HadUK years) are only reported
when a newer year exists; switch them by hand in the config.
The first run records a baseline and does not rebuild.

    python scripts/check_updates.py               # check, then rebuild if needed
    python scripts/check_updates.py --check-only  # report only
    python scripts/check_updates.py --only police fsa
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from geodata import arcgis, govuk                      # noqa: E402
from geodata import download as dl                     # noqa: E402
from geodata.config import load_settings               # noqa: E402

NO_FORCE = {"police", "land_registry"}   # these fetch new months themselves; --force would re-download everything
NOT_CHECKED = {"census_2021": "Census 2021, fixed", "imd_england": "IMD 2025, next edition years away",
               "noise": "noise round 3, fixed", "metoffice_cdp": "1991-2020 averages, fixed",
               "epc": "manual download (GOV.UK One Login): refresh domestic-csv.zip by hand"}


# ----------------------------------------------------------------------------- probe helpers
def headers_id(url: str) -> str:
    """Fingerprint a fixed URL by ETag / Last-Modified / size. Live feeds with none count as monthly snapshots."""
    r = dl.session().get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60, allow_redirects=True)
    r.close()
    r.raise_for_status()
    h = r.headers
    size = (h.get("Content-Range") or "").rsplit("/", 1)[-1]
    parts = [h.get("ETag"), h.get("Last-Modified"), size if size not in ("", "*") else None]
    parts = [p for p in parts if p]
    return " | ".join(parts) if parts else f"snapshot {dt.date.today():%Y-%m}"


def links(url: str, pattern: str) -> list[str]:
    return sorted(set(re.findall(pattern, dl.get_text(url))))


def arcgis_edit(spec, root: str) -> str:
    spec = {"service": spec} if isinstance(spec, str) else dict(spec)
    url = arcgis.resolve_service(spec, root=spec.get("root", root))
    info = arcgis.layer_info(url)
    edit = (info.get("editingInfo") or {}).get("lastEditDate") or (info.get("editingInfo") or {}).get("dataLastEditDate")
    return f"{url.rsplit('/services/', 1)[-1]} @ {edit}"


def layers(params) -> dict:
    return {k: v for k, v in (params.get("layers") or {}).items()
            if v is not None and not (isinstance(v, dict) and v.get("enabled", True) is False)}


# ----------------------------------------------------------------------------- probes
# Each returns (release, newer): release = fingerprint of the current release (None = not tracked),
# newer = text describing a newer pinned release that needs a config change (None = none).
def p_ons_nspl(p):
    i = arcgis.find_latest_item('"National Statistics Postcode Lookup" owner:ONSGeography_data',
                                r"^National Statistics Postcode Lookup \(", item_type="CSV Collection",
                                exclude_regex=r"user guide|2011 census")
    return i["title"], None


def p_ons_nsul(p):
    i = arcgis.find_latest_item('"National Statistics UPRN Lookup" owner:ONSGeography_data',
                                r"^National Statistics UPRN Lookup \(", item_type="CSV Collection",
                                exclude_regex=r"user guide|2011 census")
    return i["title"], None


def p_ons_boundaries(p):
    # only layers that follow the newest release (service_regex); exact names never change
    found = [f"{k}={arcgis.resolve_service(v).rsplit('/services/', 1)[-1]}"
             for k, v in layers(p).items() if isinstance(v, dict) and v.get("service_regex")]
    return "; ".join(found) or None, None


def p_police(p):
    from geodata.step1_extract import police
    return dl.get_json(police.DATES)[0]["date"], None


def p_scotland_crime(p):
    from geodata.step1_extract import scotland_crime
    return headers_id(scotland_crime.URL), None


def p_road_safety(p):
    from geodata.step1_extract import transport
    years = p.get("years", "last-5-years")
    period = years if isinstance(years, str) else str(max(years))
    return headers_id(transport.STATS19.format(table="collision", period=period)), None


def p_naptan(p):
    from geodata.step1_extract import transport
    return headers_id(transport.NAPTAN), None


def p_land_registry(p):
    from geodata.step1_extract import postcode_level
    return headers_id(postcode_level.PP.format(f=f"pp-{dt.date.today().year}.csv")), None


def p_schools(p):
    return f"snapshot {dt.date.today():%Y-%m}", None      # published daily


def p_energy_postcode(p):
    this = dt.date.today().year
    out = []
    for fuel, path, rx in (("electricity", "government/statistics/postcode-level-electricity-statistics-{year}",
                            r"all (domestic )?meters electricity"),
                           ("gas", "government/statistics/postcode-level-gas-statistics-{year}", r"domestic gas")):
        y, att = govuk.latest_in_series(path, range(this - 4, this + 1), rx)
        out.append(f"{fuel} {y}: {att['url'].rsplit('/', 1)[-1]}")
    return "; ".join(out), None


def p_os_open(p):
    from geodata.step1_extract import os_open
    out = []
    for product, spec in (p.get("products") or {}).items():
        if (spec or {}).get("enabled", True) is False:
            continue
        info = dl.get_json(f"{os_open.API}/{product}")
        out.append(f"{product} {info.get('version') or info.get('updated') or '?'}")
    return "; ".join(out), None


def p_environment_agency(p):
    from geodata.step1_extract import environment_agency as ea
    out = []
    for d in p.get("datasets") or ea.DATASETS:
        url = ea._resolve(ea.DATASETS[d])
        out.append(f"{d}: {headers_id(url)}")
    return "; ".join(out), None


def p_ofcom(p):
    from geodata.step1_extract import ofcom
    page = p.get("page") or ofcom.PAGE
    m = re.search(r"(20\d\d)", page)
    if not m:
        return None, None
    nxt = page.replace(m.group(1), str(int(m.group(1)) + 1))
    return None, (f"Connected Nations {int(m.group(1)) + 1} page exists: {nxt}" if dl.head_ok(nxt) else None)


def p_nhs_ods(p):
    return f"snapshot {dt.date.today():%Y-%m}", None      # live API, no release dates


def p_cqc(p):
    from geodata.step1_extract import health
    found = links(health.CQC_PAGE, r'href="([^"]*HSCA_Active_Locations\.ods)"')
    if not found:
        raise LookupError("CQC link not found")
    url = found[0] if found[0].startswith("http") else "https://www.cqc.org.uk" + found[0]
    return headers_id(url), None


def p_fsa(p):
    from geodata.step1_extract import food
    return headers_id(food.ALL_CSV), None


def p_geolytix(p):
    from geodata.step1_extract import geolytix
    return headers_id(p.get("url") or geolytix.URL), None   # Drive gives Last-Modified and size


def p_natural_england(p):
    from geodata.step1_extract import environment
    return "; ".join(arcgis_edit(v, environment.NE_ROOT) for v in layers(p).values()), None


def p_historic_england(p):
    from geodata.step1_extract import environment
    return "; ".join(arcgis_edit(v, environment.HE_ROOT) for v in layers(p).values()), None


def p_metoffice_haduk(p):
    from geodata.step1_extract import environment
    base = "https://dap.ceda.ac.uk/badc/ukmo-hadobs/data/insitu/MOHC/HadOBS/HadUK-Grid"
    version = environment._latest_dir(base + "/", "v")
    newer = None
    years = p.get("years") or []
    if years:
        res, freq = p.get("resolution", "1km"), p.get("frequency", "ann")
        var = (p.get("variables") or ["tas"])[0]
        vdir = f"{base}/{version}/{res}/{var}/{freq}/"
        listing = dl.get_text(vdir + environment._latest_dir(vdir, "v") + "/")
        y = max(years) + 1
        if f"_{y}01-{y}12" in listing:
            newer = f"HadUK-Grid {y} is out (config years end at {max(years)})"
    return version, newer


def p_fire(p):
    from geodata.step1_extract import fire
    want = p.get("england_files", ["to_present"])
    eng = [u.rsplit("/", 1)[-1] for u in links(fire.ENG_PAGE, r"https://assets\.publishing\.service\.gov\.uk/media/"
                                                              r"[^\"'<> ]+?/Low_level_geography_dataset_[^\"'<> ]+?\.ods")
           if any(w in u for w in want)]
    return f"england {eng}; scotland {headers_id(fire.SCOT_FIRES)}", None


def p_income(p):
    from geodata.step1_extract import income
    return headers_id(income.URL), None


def p_rail_usage(p):
    from geodata.step1_extract import rail_usage
    return f"{headers_id(p.get('usage_url', rail_usage.USAGE))} ; {headers_id(p.get('attributes_url', rail_usage.ATTRS))}", None


def p_vehicles(p):
    from geodata.step1_extract import vehicles
    html = dl.get_text(vehicles.PAGE)
    out = []
    for name in ("VEH0125", "VEH0135"):
        m = re.search(r"https://assets\.publishing\.service\.gov\.uk/media/([^\"'<> /]+)/df_%s\.csv" % name, html)
        out.append(f"{name} {m.group(1) if m else 'missing'}")
    return "; ".join(out), None


def p_air_quality(p):
    from geodata.step1_extract import air_quality
    y = int(p.get("year", 0)) + 1
    ok = dl.head_ok(air_quality.BASE.format(code="no2", year=y, suffix=""))
    return None, (f"PCM {y} files are out (config year is {y - 1})" if ok else None)


def p_trees(p):
    from geodata.step1_extract import trees
    return headers_id(p.get("url", trees.URL)), None


def p_active_places(p):
    from geodata.step1_extract import active_places as ap
    out = []
    for name, service in (p.get("facilities") or ap.DEFAULT).items():
        base = ap.BASE.format(service)
        layer = (dl.get_json(base, params={"f": "json"}).get("layers") or [{}])[0].get("id", 0)
        info = arcgis.layer_info(f"{base}/{layer}")
        out.append(f"{name} @ {(info.get('editingInfo') or {}).get('lastEditDate')}")
    return "; ".join(out), None


def p_mot(p):
    from geodata.step1_extract import mot
    y = int(p.get("year", 0)) + 1
    html = dl.get_text(mot.PAGE)
    hit = any(re.search(rf"test_result[a-z_]*_{y}\.zip$", u) or f"results+({y})" in u
              for u in re.findall(r'https://[^"\']+\.zip', html))
    return None, (f"MOT results {y} are out (config year is {y - 1})" if hit else None)


def p_voa_ctsop(p):
    from geodata.step1_extract import housing_stock
    this = dt.date.today().year
    y, att = govuk.latest_in_series(housing_stock.PAGE, range(this - 3, this + 1), r"^CTSOP1\.1")
    return f"{y}: {att['url'].rsplit('/', 1)[-1]}", None


def p_ofsted(p):
    from geodata.step1_extract import education
    as_at, _ = education.latest_ofsted_csv()
    return f"as at {as_at}", None


def p_school_results(p):
    from geodata.step1_extract import education
    v = [dl.get_json(f"{education.EES}/data-sets/{i}").get("latestVersion", {}).get("version")
         for i in (education.KS2_SET, education.KS4_SET)]
    return f"KS2 v{v[0]}, KS4 v{v[1]}", None


def p_repd(p):
    from geodata.step1_extract import planning
    return govuk.find_attachment(planning.REPD_PAGE, r"\(CSV\)")["url"].rsplit("/", 1)[-1], None


def p_private_rents(p):
    import re
    from geodata.step1_extract import economy
    links = re.findall(r'href="(/file\?uri=[^"]+\.xlsx)"', dl.get_text(economy.PIPR_PAGE))
    return (links[0].split("/")[-2] if links else None), None


def p_business_counts(p):
    from geodata.step1_extract import economy
    yrs = []
    for ds in ("NM_141_1", "NM_189_1"):
        txt = dl.get_text(economy.NOMIS.format(ds=ds), params=dict(geography="2092957703", date="latest",
                          measures=20100, industry=37748736, select="date_name"))
        yrs.append(txt.splitlines()[1].strip('"') if len(txt.splitlines()) > 1 else "?")
    return f"UBC {yrs[0]}, BRES {yrs[1]}", None


def p_planning_data(p):
    return f"snapshot {dt.date.today():%Y-%m}", None      # updated continuously, no release dates


def p_storm_overflows(p):
    import re
    d = dl.get_json("https://www.data.gov.uk/api/action/package_show",
                    params={"id": "event-duration-monitoring-storm-overflows-annual-returns"})["result"]
    yrs = sorted(int(m[1]) for r in d["resources"] if (m := re.search(r"EDM_(\d{4})_", r.get("url", ""))))
    return f"latest return {yrs[-1] if yrs else '?'}; modified {d.get('metadata_modified', '')[:10]}", None


def p_wfd_status(p):
    from geodata.step1_extract import water
    return headers_id(p.get("url") or water.WFD_URL), None


def p_tap_water(p):
    # each new company-year is a new Stream item, so a change in the count means new data
    items = dl.get_json("https://www.streamwaterdata.co.uk/api/search/v1/collections/dataset/items",
                        params={"q": "water quality", "limit": 100}).get("features", [])
    titles = sorted(f["properties"].get("title", "") for f in items if "uality" in f["properties"].get("title", ""))
    return f"{len(titles)} water quality datasets on Stream", None


def p_bathing_water(p):
    return f"snapshot {dt.date.today():%Y-%m}", None      # classes change once a year (November)


PROBES = {k[2:]: v for k, v in globals().items() if k.startswith("p_")}


# ----------------------------------------------------------------------------- run
def run(cmd: list[str], log, usage_dir: Path | None = None) -> tuple[bool, float]:
    """Run one pipeline step; with ``usage_dir``, also log CPU, RAM and temperature (scripts/monitor_run.py)."""
    t0 = time.perf_counter()
    log.write(f"\n$ {' '.join(cmd)}\n")
    log.flush()
    p = subprocess.Popen([sys.executable, *cmd], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    if usage_dir is not None:
        import threading
        from monitor_run import watch
        name = Path(cmd[0]).stem + ("_" + cmd[1].lstrip("-") if len(cmd) > 1 else "")
        csv_path = usage_dir / f"usage_{dt.date.today():%Y-%m-%d}_{name}.csv"
        th = threading.Thread(target=watch, args=(p.pid, csv_path), daemon=True)
        th.start()
    rc = p.wait()
    if usage_dir is not None:
        th.join(timeout=60)
        log.write(f"usage: {csv_path.with_suffix('.summary.txt')}\n")
    return rc == 0, time.perf_counter() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-only", action="store_true", help="report only, no download or rebuild")
    ap.add_argument("--only", nargs="+", help="check just these sources")
    ap.add_argument("--data-dir", help="override the data folder")
    a = ap.parse_args(argv)

    s = load_settings(data_dir=Path(a.data_dir) if a.data_dir else None)
    upd = s.data_dir / "updates"
    upd.mkdir(parents=True, exist_ok=True)
    state_path = upd / "releases.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    today = dt.date.today().isoformat()
    started = dt.datetime.now(dt.timezone.utc)

    enabled = [n for n, c in s.sources.items() if (c or {}).get("enabled")]
    todo = [n for n in enabled if not a.only or n in a.only]

    result = {"date": today, "updated": {}, "baseline": [], "unchanged": [], "newer_pinned": {},
              "errors": {}, "not_checked": {}, "steps": [], "published": False}
    for name in todo:
        if name in NOT_CHECKED or name not in PROBES:
            result["not_checked"][name] = NOT_CHECKED.get(name, "no check written for this source")
            continue
        try:
            release, newer = PROBES[name](s.sources.get(name) or {})
        except Exception as e:
            result["errors"][name] = f"{type(e).__name__}: {e}"[:300]
            continue
        if newer:
            result["newer_pinned"][name] = newer
        if release is None:
            continue
        old = (state.get(name) or {}).get("release")
        if old is None:
            result["baseline"].append(name)
            state[name] = {"release": release, "since": today}
        elif old != release:
            result["updated"][name] = {"old": old, "new": release}
        else:
            result["unchanged"].append(name)
        print(f"{name:<20} {'NEW' if name in result['updated'] else 'ok':<4} {release[:90]}")
    state_path.write_text(json.dumps(state, indent=2))

    updated = list(result["updated"])
    if updated and not a.check_only:
        with open(upd / f"run_{today}.log", "a", encoding="utf-8") as log:
            ok_sources = []
            for force, group in ((True, [n for n in updated if n not in NO_FORCE]),
                                 (False, [n for n in updated if n in NO_FORCE])):
                if not group:
                    continue
                ok, secs = run(["01_extract.py", "--only", *group, *(["--force"] if force else [])], log)
                result["steps"].append({"step": f"extract {' '.join(group)}", "ok": ok, "minutes": round(secs / 60, 1)})
                man = json.loads((s.out_dir / "_manifest.json").read_text())
                ok_sources += [n for n in group
                               if dt.datetime.fromisoformat(man.get(n, {}).get("finished", "1970-01-01T00:00:00+00:00")) >= started]
            for n in ok_sources:          # only record releases that actually downloaded
                state[n] = {"release": result["updated"][n]["new"], "since": today}
            state_path.write_text(json.dumps(state, indent=2))
            failed = [n for n in updated if n not in ok_sources]
            if failed:
                result["errors"].update({n: "extract failed, see run log" for n in failed})
            if ok_sources:
                for step in (["02_collate.py"], ["03_features.py"], ["04_visualise.py"], ["04_visualise.py", "--profile", "web"]):
                    ok, secs = run(step, log, usage_dir=upd)
                    result["steps"].append({"step": " ".join(step), "ok": ok, "minutes": round(secs / 60, 1)})
                    if not ok:
                        break
                else:
                    if "land_registry" in ok_sources:   # score the house price models on the new sales, retrain
                        ok, secs = run(["05_house_prices.py", "--monthly"], log, usage_dir=upd)
                        result["steps"].append({"step": "05_house_prices.py --monthly", "ok": ok,
                                                "minutes": round(secs / 60, 1)})

    (upd / "latest.json").write_text(json.dumps(result, indent=2))
    (upd / f"report_{today}.md").write_text(report(result), encoding="utf-8")
    (upd / "report.md").write_text(report(result), encoding="utf-8")
    print(f"\nReport: {upd / 'report.md'}")
    return 1 if any(not st["ok"] for st in result["steps"]) else 0


def report(r: dict) -> str:
    out = [f"# GeoData update check {r['date']}", ""]
    if r["updated"]:
        out += ["## New releases", ""] + [f"- **{n}**: {v['old'][:80]} → {v['new'][:80]}" for n, v in r["updated"].items()] + [""]
    else:
        out += ["No new releases.", ""]
    if r["steps"]:
        out += ["## Rebuild", ""] + [f"- {'OK' if st['ok'] else 'FAILED'} {st['step']} ({st['minutes']} min)"
                                      for st in r["steps"]]
        out += ["", "Not uploaded. Review the maps, then run upload_site.sh when happy.", ""]
    if r["newer_pinned"]:
        out += ["## Newer releases needing a config change (not downloaded)", ""] + \
               [f"- **{n}**: {v}" for n, v in r["newer_pinned"].items()] + [""]
    if r["errors"]:
        out += ["## Problems", ""] + [f"- **{n}**: {v}" for n, v in r["errors"].items()] + [""]
    if r["baseline"]:
        out += [f"First check (baseline recorded): {', '.join(r['baseline'])}", ""]
    out += [f"Unchanged: {', '.join(r['unchanged']) or 'none'}", "",
            f"Not checked: {', '.join(r['not_checked']) or 'none'}", ""]
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main())
