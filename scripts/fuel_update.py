#!/usr/bin/env python
"""Fortnightly petrol price refresh, from a new Fuel Finder CSV to rebuilt maps and games.

Save the CSV (link: see geodata/step1_extract/fuel.py) as
``data/1_raw/fuel_finder/fuel_finder_<YYYY-MM-DD>_<HHMM>.csv``, using the "last updated" time on the download page, then:

    python scripts/fuel_update.py              # everything (about an hour)
    python scripts/fuel_update.py --check      # only test the newest CSV, change nothing
    python scripts/fuel_update.py --from games # restart at a step: features, maps, web, games

It checks the CSV, puts its date in the config labels, and reruns 01 (Fuel Finder only), 03, 04 (local and web) and
the hex game's petrol files. It never commits or uploads: see hexgame/deploy.sh and scripts/deploy_pages.sh.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from geodata.config import load_settings               # noqa: E402

STEPS = ("extract", "features", "maps", "web", "games")
CONFIGS = ("config/3_features.yaml", "config/4_visualise.yaml", "config/sources.yaml")
MIN_STATIONS, MAX_MEDIAN_MOVE = 7000, 25               # stop if the CSV looks cut short, or prices jump (pence)


def newest_csv(raw: Path) -> tuple[Path, dt.datetime]:
    found = [(dt.datetime.strptime(m[1], "%Y-%m-%d_%H%M"), p) for p in raw.glob("*.csv")
             if (m := re.fullmatch(r"fuel_finder_(\d{4}-\d\d-\d\d_\d{4})\.csv", p.name))]
    if not found:
        raise SystemExit(f"No fuel_finder_<date>_<time>.csv in {raw}")
    when, path = max(found)
    if path != max(raw.glob("*.csv"), key=lambda p: p.stat().st_mtime):
        raise SystemExit(f"{path.name} has the latest date but isn't the last file saved; 01_extract.py uses the last saved")
    return path, when


def check(csv: Path, old: Path) -> None:
    d = pd.read_csv(csv, dtype=str, keep_default_na=False)
    e10 = pd.to_numeric(d["forecourts.fuel_price.E10"].str.strip(), errors="coerce")
    e10 = e10[e10.between(100, 200)]
    print(f"{csv.name}: {len(d):,} stations, {len(e10):,} with E10, median {e10.median():.1f}p")
    if len(d) < MIN_STATIONS or len(e10) < 0.8 * len(d):
        raise SystemExit("Too few stations or prices: not using this CSV")
    if old.exists():
        was = pd.read_parquet(old, columns=["e10_p"])["e10_p"].median()
        print(f"  median E10 in the current data {was:.1f}p")
        if abs(e10.median() - was) > MAX_MEDIAN_MOVE:
            raise SystemExit(f"Median E10 moved more than {MAX_MEDIAN_MOVE}p: check the CSV by hand")


def hour(t: dt.datetime) -> str:
    return f"{t.hour % 12 or 12}{f':{t.minute:02d}' if t.minute else ''} {'am' if t.hour < 12 else 'pm'}"


def set_dates(when: dt.datetime) -> None:
    """Put the CSV's date in the labels and notes that quote it."""
    short, long = f"{when.day} {when:%b %Y}", f"{when.day} {when:%B %Y}"
    for name in CONFIGS:
        p = REPO / name
        old = p.read_bytes().decode("utf-8")
        new, a = re.subn(r"(Fuel Finder(?:,| CSV of) )\d{1,2} [A-Z][a-z]{2} \d{4}", rf"\g<1>{short}", old)
        new, b = re.subn(r"(snapshot from the CSV of )\d{1,2} [A-Z][a-z]+ \d{4}, [\d:]+ [ap]m", rf"\g<1>{long}, {hour(when)}", new)
        if not a + b:
            raise SystemExit(f"No petrol price date found in {name}")
        if new != old:
            p.write_bytes(new.encode("utf-8"))
        print(f"  {name}: {a + b} dates set to {short}")


def run(*cmd: str) -> None:
    t0 = time.perf_counter()
    print(f"$ {' '.join(cmd)}", flush=True)
    rc = subprocess.run([sys.executable, *cmd], cwd=REPO).returncode
    print(f"  exit {rc}, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    if rc:
        raise SystemExit(f"Stopped: {cmd[0]} failed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only test the newest CSV")
    ap.add_argument("--from", dest="start", choices=STEPS, default="extract", help="restart at this step")
    a = ap.parse_args()

    data = load_settings().data_dir
    csv, when = newest_csv(data / "1_raw" / "fuel_finder")
    if a.start == "extract":
        check(csv, data / "1_extract" / "fuel_finder" / "forecourts.parquet")
    if a.check:
        return 0
    set_dates(when)
    todo = STEPS[STEPS.index(a.start):]
    if "extract" in todo:
        run("01_extract.py", "--only", "fuel_finder")
    if "features" in todo:
        f = data / "3_features" / "postcode_features.parquet"
        shutil.copy2(f, f.with_name("postcode_features.before_fuel_update.parquet"))     # one copy, replaced each time
        run("03_features.py")
    if "maps" in todo:
        run("04_visualise.py")
    if "web" in todo:
        run("04_visualise.py", "--profile", "web")
    if "games" in todo:
        run("hexgame/add_fuel.py", "hexgame/data/r6", str(data), "hexgame/data/counties")
        run("hexgame/score_stats.py", "hexgame/data/r6")
        run("hexgame/build_petrol.py", str(data), "hexgame/data/petrol")
    print(f"DONE: petrol prices of {when:%Y-%m-%d %H:%M}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
