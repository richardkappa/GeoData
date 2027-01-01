# Hex map game

"Which statistic is this?": a guessing game on H3 hexagons covering England and Wales, live at https://richardkappa.co.uk/geodata/hexgame/. `index.html` is the page; it reads JSON from `data/r6/` next to it.

Games picked on the landing screen (a sixth, "River, road or canal?", is its own page in `river/`, built by `build_rrc.py` from OS Open Rivers and OS Open Roads); a seventh, "Same latitude, same longitude", is its own page in `latlon/`, with `data.js` built by `build_latlon.py` from Natural Earth (public domain). "Which statistic is this?": six maps, challenge (streak) or design your own quiz. "Higher or lower": ten pairs, pick the higher one, or a challenge streak; one pair in five is two towns and their E10 petrol prices (`data/petrol/`), always shown with the date of the prices, and the rest are counties. "Name the counties": all 55 ceremonial counties of England and Wales light up one at a time in random order; easy mode is multiple choice, expert mode means typing the name (forgiving about "-shire", common short names and small typos). "Warped map": the counties become a cartogram (Dougenik rubber-sheet, worked out in the browser) sized by one stat, guess which from four; six maps or a challenge streak. The county games use `data/counties/` (`areas.json` boundaries from the ceremonial counties file that comes with OS Boundary-Line, OGL; `values.json` values), made by `build_la.py` from the r6 hexagons (resident-weighted; land-weighted for geology and farming).

## Workflow

This folder is the source of truth: `index.html` and `data/` here match `/geodata/hexgame/` on the site, file for file.

- Live page may have been changed elsewhere? Run `./pull_live.sh` first and commit any drift.
- Edit files here and test locally (`python -m http.server` in this folder).
- Commit, then run `./deploy.sh` (`--dry-run` to preview). It backs up the live copies of changed files on the server, then uploads them one by one.

The scripts run in Git Bash and read server details from `secrets/hexgame_deploy.env`, outside the repo.

## Rebuild the data

After steps 2-3. Intermediate files go to `data/game_h3/` (git-ignored); `<out>` can be `hexgame/data`.

```
python hexgame/extract_slim.py; python hexgame/extract_extra.py; python hexgame/extract_new.py; python hexgame/mot_area.py
python hexgame/build_h3.py data/game_h3/postcodes_slim.parquet <out> 6 500
python hexgame/add_geology.py <out>/r6 data; python hexgame/add_farming.py <out>/r6 data; python hexgame/add_names.py <out>/r6 data
python hexgame/build_la.py <out>/r6 data <out>/counties counties; python hexgame/add_booths.py <out>/r6 data <out>/counties
python hexgame/add_earthquakes.py <out>/r6 data; python hexgame/add_unused.py <out>/r6 data
python hexgame/add_zones.py <out>/r6 data; python hexgame/add_fuel.py <out>/r6 data <out>/counties
python hexgame/add_county_values.py <out>/r6 <out>/counties
python hexgame/score_stats.py <out>/r6
python hexgame/build_petrol.py data <out>/petrol; python hexgame/build_closer.py data/1_extract <out>/closer
```

Run them all: `score_stats.py` stops if a stat is missing. It also puts the stats in the order of `stat_order.json`.
Made-set codes hold positions in that list, so never reorder it: add new stats at its end, and replace a removed one with `null` (and add its place to `GONE` in `index.html`).

The river game (`river/`: `build_rrc.py`, then `build_rrc_context.py` and `build_rrc_areas.py`) and `latlon/data.js`
(`build_latlon.py`) have their own inputs, listed at the top of each script.
