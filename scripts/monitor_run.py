"""Run a command and log the machine's load while it runs.

    python scripts/monitor_run.py --csv run_usage.csv -- python 05_house_prices.py --monthly

Every 30 seconds (``--every``) it writes CPU % (whole machine and the run with its child processes), RAM,
free disk and, when LibreHardwareMonitor's web server is running on localhost:8085, the CPU package
temperature. At the end it writes a short summary next to the CSV (<name>.summary.txt) and exits with the
command's exit code. Use ``watch(proc, csv)`` from Python to monitor a process you started yourself.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import psutil

LHM_URL = "http://localhost:8085/data.json"       # LibreHardwareMonitor: Options > Remote Web Server
FIELDS = ["time", "cpu_pct", "ram_used_gb", "ram_total_gb", "run_cpu_pct", "run_ram_gb", "disk_free_gb", "cpu_temp_c"]


def cpu_temp() -> float | None:
    """Hottest 'CPU Package' (else any CPU core) temperature from LibreHardwareMonitor, or None."""
    try:
        with urllib.request.urlopen(LHM_URL, timeout=2) as r:
            tree = json.load(r)
    except Exception:
        return None
    found = []

    def walk(n, path):
        text = n.get("Text", "")
        val = str(n.get("Value", ""))
        if "°C" in val and ("cpu" in path.lower() or "package" in text.lower()):
            try:
                found.append((("package" in text.lower()), float(val.split()[0].replace(",", "."))))
            except ValueError:
                pass
        for c in n.get("Children", []):
            walk(c, path + "/" + text)

    walk(tree, "")
    pkg = [v for is_pkg, v in found if is_pkg]
    return max(pkg or [v for _, v in found] or [None]) if found else None


def _tree(p: psutil.Process) -> list[psutil.Process]:
    try:
        return [p, *p.children(recursive=True)]
    except psutil.Error:
        return []


def _alive(p: psutil.Process) -> bool:
    try:
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def watch(proc_pid: int, csv_path: Path, every: float = 30, stop: threading.Event | None = None) -> dict:
    """Sample until the process ends (or ``stop`` is set); write the CSV and the summary. Returns the summary."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    disk = csv_path.anchor or "/"
    root = psutil.Process(proc_pid)
    rows, t0 = [], time.time()
    psutil.cpu_percent()
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        while _alive(root) and not (stop and stop.is_set()):
            procs = _tree(root)
            for p in procs:
                try:
                    p.cpu_percent()
                except psutil.Error:
                    pass
            time.sleep(min(every, 5) if not rows else every)
            run_cpu = run_ram = 0.0
            for p in _tree(root):
                try:
                    run_cpu += p.cpu_percent() / psutil.cpu_count()
                    run_ram += p.memory_info().rss
                except psutil.Error:
                    pass
            vm = psutil.virtual_memory()
            row = {"time": datetime.now().isoformat(timespec="seconds"), "cpu_pct": psutil.cpu_percent(),
                   "ram_used_gb": round((vm.total - vm.available) / 1e9, 2), "ram_total_gb": round(vm.total / 1e9, 1),
                   "run_cpu_pct": round(run_cpu, 1), "run_ram_gb": round(run_ram / 1e9, 2),
                   "disk_free_gb": round(shutil.disk_usage(disk).free / 1e9, 1), "cpu_temp_c": cpu_temp()}
            w.writerow(row)
            f.flush()
            rows.append(row)
    return summarise(rows, time.time() - t0, csv_path)


def summarise(rows: list[dict], secs: float, csv_path: Path) -> dict:
    def stat(k, fn):
        v = [r[k] for r in rows if r[k] is not None]
        return round(fn(v), 1) if v else None
    s = {"minutes": round(secs / 60, 1), "samples": len(rows),
         "cpu_mean_pct": stat("cpu_pct", lambda v: sum(v) / len(v)), "cpu_max_pct": stat("cpu_pct", max),
         "run_ram_peak_gb": stat("run_ram_gb", max), "ram_used_peak_gb": stat("ram_used_gb", max),
         "disk_free_min_gb": stat("disk_free_gb", min), "cpu_temp_max_c": stat("cpu_temp_c", max),
         "cpu_temp_mean_c": stat("cpu_temp_c", lambda v: sum(v) / len(v))}
    lines = [f"{k}: {'n/a' if v is None else v}" for k, v in s.items()]
    if s["cpu_temp_max_c"] is None:
        lines.append("(no temperature: start LibreHardwareMonitor as administrator with its web server on port 8085)")
    csv_path.with_suffix(".summary.txt").write_text("\n".join(lines) + "\n")
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="where to write the samples")
    ap.add_argument("--every", type=float, default=30, help="seconds between samples")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the command to run")
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("give the command to run after --")
    p = subprocess.Popen(cmd)
    t = threading.Thread(target=watch, args=(p.pid, Path(a.csv), a.every), daemon=True)
    t.start()
    rc = p.wait()
    t.join(timeout=a.every + 10)
    print(Path(a.csv).with_suffix(".summary.txt").read_text() if Path(a.csv).with_suffix(".summary.txt").exists() else "")
    return rc


if __name__ == "__main__":
    sys.exit(main())
