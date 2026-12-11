# Hex map game

"Which statistic is this?": a guessing game on H3 hexagons covering England and Wales, live at https://richardkappa.co.uk/geodata/hexgame/. `index.html` is the page; it reads JSON from `data/r6/` next to it.

Rebuild (after steps 2-3; outputs go to `data/game_h3/`, which is git-ignored):

```
python hexgame/extract_slim.py; python hexgame/extract_extra.py; python hexgame/extract_new.py; python hexgame/mot_area.py
python hexgame/build_h3.py data/game_h3/postcodes_slim.parquet <out> 6 500
python hexgame/add_geology.py <out>/r6 data; python hexgame/add_farming.py <out>/r6 data
python hexgame/score_stats.py <out>/r6
```

Then upload `index.html` and `<out>/r6/*` to `/geodata/hexgame/` and `/geodata/hexgame/data/r6/`.
