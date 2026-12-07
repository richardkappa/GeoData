#!/usr/bin/env python
"""Section 5b - house price model lab: research runs around the step 5 model, with a results website.

    python 05b_model_lab.py                       # run every stage; finished stages are skipped (resumable)
    python 05b_model_lab.py --stages capacity     # run some stages (comma separated)
    python 05b_model_lab.py --force tuning,test   # rerun stages
    python 05b_model_lab.py --site                # rebuild the website only

Stages: data, splits, capacity, features, correlation, selection, tuning, test, time, ave, pdp, extra,
lgbm (LightGBM tuned with Optuna; needs lightgbm and optuna) and shap (needs shap).
Never touches 05_house_prices.py outputs. Everything goes to <data_dir>/5_models/lab/<run_id>/:
cache/ (dataset), results/ (one JSON per stage), lab.log and site/index.html.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

from geodata.config import REPO_ROOT, load_settings
from geodata.step5_models.lab import data as labdata
from geodata.step5_models.lab import site, stages
from geodata.step5_models.lab.common import Run

log = logging.getLogger("model_lab")
ORDER = ["data", "splits", "capacity", "features", "correlation", "selection", "tuning", "test", "time",
         "ave", "pdp", "extra", "lgbm", "shap"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "config" / "5_model_lab.yaml"))
    ap.add_argument("--data-dir")
    ap.add_argument("--run-id")
    ap.add_argument("--stages", help="comma separated; default all")
    ap.add_argument("--force", default="", help="stages to rerun even if finished")
    ap.add_argument("--site", action="store_true", help="only rebuild the website")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    base = yaml.safe_load(open(REPO_ROOT / "config" / cfg.get("base_config", "5_house_prices.yaml"), encoding="utf-8"))
    settings = load_settings(data_dir=Path(a.data_dir) if a.data_dir else None)
    root = settings.data_dir / base.get("output", "5_models") / "lab" / (a.run_id or cfg.get("run_id", "lab1"))
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(root / "lab.log", encoding="utf-8")])
    run = Run(root, cfg, base)

    if not a.site:
        want = a.stages.split(",") if a.stages else ORDER
        force = set(filter(None, a.force.split(",")))
        for st in ORDER:
            if st not in want and st not in force:
                continue
            if st == "data":
                if "data" in force:
                    for f in run.cache.glob("*"):
                        f.unlink()
                labdata.build(run, settings)
                continue
            if run.done(st) and st not in force:
                log.info("stage %s: done already", st)
                continue
            log.info("=== stage %s", st)
            stages.STAGES[st](run)
            log.info("stage %s finished", st)
    site.build(run)
    log.info("site: %s", root / "site" / "index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
