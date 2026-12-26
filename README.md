# GeoData

Builds a UK geographic feature set from open data. Every source but one is downloaded by Python straight from
the publisher. The exception is the energy certificates (EPC): they need a free GOV.UK One Login and a manual
download (see Keys). Everything ends up joined to the **postcode** (`postcode_ns`),
and can also be linked through a UPRN or any ONS area code the postcode lookup carries.

The pipeline runs in five steps, in order. Each step reads the previous step's outputs from the data folder:

| # | Step | Script and config | What it does | Writes to `<data_dir>/` |
|---|---|---|---|---|
| 1 | **Extract** | `01_extract.py`, `config/1_extract.yaml` | Downloads each enabled source (cached, resumable), standardises it to Parquet / GeoParquet on the British National Grid, and gives every point table coordinates: its own, converted from latitude / longitude, or its postcode's centre | `1_raw/<source>/` downloads, `1_extract/<source>/*.parquet` |
| 2 | **Collate** | `02_collate.py`, `config/2_collate.yaml` | Starts from every UK postcode in the ONS postcode directory and adds columns: tables keyed on an area code (census, deprivation, income, Council Tax bands, private rents, workplaces and jobs, vehicles, Scottish crime, farm surveys by council, names), tables keyed on the postcode (energy use, energy certificates, flood risk, broadband), the polygon the postcode falls in (designations, green belt, radon, ground stability, geology, noise, climate averages), and summaries of records (house sales, crimes, food businesses, health services) | `2_collate/postcode_lookup.parquet`: one row per postcode, plus a column dictionary |
| 3 | **Features** | `03_features.py`, `config/3_features.yaml` | For every live postcode: counts and rates of things within set distances, distances to the nearest, the nearest school's Ofsted score and results, land cover, crop and tree shares, height and slope, climate and air quality, walking and driving times over OS Open Roads, what can be reached within N minutes (collisions, fires, takeaways, people...), house price and crime trends, and neighbourhood averages over adjoining LSOAs | `3_features/postcode_features.parquet`, plus a column dictionary and per-square reach values |
| 4 | **Visualise** | `04_visualise.py`, `config/4_visualise.yaml` | Self-contained HTML maps from steps 2 and 3: mini maps, the map explorer, cartograms (fixed and dynamic), choropleths, heat maps, small multiples, geology, farming and the data dictionary (`variables.html`). `--profile web` writes a lighter copy for publishing | `4_visualise/` (`4_visualise_web/` for the web copy) |
| 5 | **House prices** | `05_house_prices.py`, `config/5_house_prices.yaml` | Predicts Land Registry sale prices in England and Wales from earlier sales nearby, scores saved models on later sales and promotes a better challenger. `05b_model_lab.py` is the research lab | `5_models/` |

## Quick start

**1. Code and data folder.** Clone the repo and choose a folder for the data:

```bash
git clone https://github.com/richardkappa/GeoData.git
export GEODATA_DIR=/path/to/geodata-data      # PowerShell: $env:GEODATA_DIR = "D:\geodata-data"
```

**2. Environment.** One conda environment, from the repo (conda is easiest on Windows, where it supplies GDAL
and PROJ; `pip install -r requirements.txt` also works elsewhere):

```bash
conda env create -f environment.yml
conda activate GeoData
```

**3. Keys.** Two sources need a free login. Set keys as environment variables, never in a repo file:

| Variable | Needed for | How to get it |
|---|---|---|
| `CEDA_USERNAME`, `CEDA_PASSWORD` | Met Office HadUK-Grid 1 km climate grids (`metoffice_haduk`) | Free account at [services.ceda.ac.uk](https://services.ceda.ac.uk). A short-lived access token is then made automatically. (`CEDA_TOKEN` can be used instead, with a token made by hand on the CEDA site.) Without these, that one source is skipped |
| (manual download) | Energy certificates (`epc`) | Sign in with a free GOV.UK One Login at [get-energy-performance-data.communities.gov.uk](https://get-energy-performance-data.communities.gov.uk/), download all domestic certificates (`domestic-csv.zip`, about 8 GB) and put it in `<data_dir>/1_raw/epc/`. Without it, that source is skipped |
| `CARTO_API_KEY` (optional) | Street-map tiles in step 4 | Free key at [carto.com/basemaps](https://carto.com/basemaps/apikey). Without it the pages use Esri tiles |

**4. Run** the steps:

```bash
python 01_extract.py              # first run: about 55 GB of downloads, so an hour or more depending on your connection
python 02_collate.py              # about 2 minutes
python 03_features.py             # about 25 minutes
python 04_visualise.py            # about 10 minutes; open <data_dir>/4_visualise/index.html
python 05_house_prices.py --train # optional: house price model (England and Wales)
python 05_house_prices.py --predict
```

Step 1 can't fetch the EPC file: download `domestic-csv.zip` by hand first (see Keys), or the `epc` source is skipped.

On Windows, `scripts/setup_and_run_windows.ps1` does the clone, environment and steps 1-4 in one go.

Reruns are cheap: downloads are cached in `<data_dir>/1_raw/`, finished outputs are skipped, and interrupted
downloads resume. `python 01_extract.py --list` shows the sources and which are enabled; `--only <source>`
runs just those; `--reprocess` rebuilds outputs from the cache; `--force` downloads again.

---

## Configuration: `config/1_extract.yaml`

* **`global`**: `data_dir`, `crs` (EPSG:27700), `threads` (parallel HTTP
  requests), `force`, `reprocess`, `keep_raw` (set this to false to delete large
  zips once they've been processed).
* **`sources.<name>.enabled`**: turns a source on or off. `--only` ignores
  this setting.
* **Source parameters** choose what each source pulls. Examples: which census
  tables and at what level, the **start/end period** for police data and Land Registry sales,
  which NaPTAN stop types, which OS products and GeoPackage layers, which
  boundary or designation layers, and how much to simplify polygons.

Boundary and designation layers can be given in three ways:
* by exact service name: `lsoa21: LSOA_2021_EW_BSC_V4_RUC`
* by regex, which always picks the newest vintage: `lad: {service_regex: '^Local_Authority_Districts_.*_Boundaries_UK_BGC$'}`
* by full URL: `{url: https://.../FeatureServer/0}`

---

## Output conventions

```
<data_dir>/
  1_raw/<source>/...                 cached downloads (zip/csv/gpkg)
  1_extract/<source>/*.parquet       standardised outputs
  1_extract/_manifest.json           what ran, when, files, keys, last errors
  extract.log                      full log of every run
```

* **Tables** are written as Parquet (zstd). **Geometries** are written as
  GeoParquet in **EPSG:27700** (British National Grid). Read them with
  `pandas.read_parquet` / `geopandas.read_parquet`, or query them in place with
  DuckDB.
* **`postcode_ns`** is the postcode in upper case with all whitespace removed
  (`"sw1a 1aa"` → `SW1A1AA`). Every postcode-level table has this column.
* **Point data** carries `easting`/`northing` (EPSG:27700), checked as each
  table is extracted (`geodata/geocode.py`, settings under `geocode:` in
  `config/1_extract.yaml`). Every row gets the source's own coordinates if they
  are valid, else its latitude/longitude converted with PROJ, else the centre of
  its postcode from the NSPL. Tables that only have a postcode (GP practices,
  pharmacies, house sales...) get the columns added. When anything is filled,
  `xy_source` records where each row's coordinates came from (`source`,
  `latlong`, `postcode`, or empty if there was nothing to go on, e.g. food
  businesses run from private homes, whose addresses the FSA withholds).
  Tables with one row per postcode are postcode attributes, not points, and are
  left alone. `python 01_extract.py --geocode-only` re-runs this on what has
  already been extracted. Northern Ireland postcodes are on the Irish Grid in
  the NSPL and are converted to the British grid as well. Points are kept as
  plain x/y columns rather than geometry objects, so section 2 can use fast
  numpy/KD-tree joins.
* **Area codes** use NSPL column names (`oa21cd`, `lsoa21cd`, `msoa21cd`...), so
  joining an area table to postcodes is a single merge on the NSPL.
* ONS "not applicable" pseudo codes (`E99999999`, `S99999999`…) become null.
* Column names are lower_snake_case.

> **UDPRN vs UPRN.** The UDPRN is Royal Mail's address key and is *not* open
> data. The open equivalent is the **UPRN**: `ons_nsul` maps UPRN → postcode and
> geographies, and `os_open: OpenUPRN` gives UPRN → coordinates.

### Performance (designed to run on a modest laptop or desktop)
* CSVs are parsed by Arrow's multi-threaded C++ reader, which only materialises
  the columns asked for. The 2.7m-row NSPL processes in about 13 s.
* Postcode cleaning, filtering, type casting and grouping run as Arrow compute
  kernels, and coordinate conversion runs on numpy arrays through PROJ. There
  are no row-by-row Python loops.
* OS GeoPackages are streamed GDAL → Arrow → GeoParquet in batches, so even
  Open Roads (~4m links) uses little memory.
* Paged ArcGIS APIs are fetched with a few parallel threads, which is I/O work.
  Polygons can be simplified on the server (`simplify_m`): Natural England
  shrinks from 484 MB to 61 MB at 5 m.
* Low-cardinality text such as crime types is dictionary-encoded.

---

## Section 2: flat postcode lookup (`02_collate.py`)

One row per UK postcode (`2_collate/postcode_lookup.parquet`, primary key `postcode_ns`), with each source's
values joined by postcode, by an area the postcode is in, by the polygon it falls in, or as counts of records.
Joins are set in `config/2_collate.yaml`; each column's source, join and coverage are in the
[data dictionary](https://richardkappa.co.uk/geodata/variables.html).

---

## Section 3: postcode features (`03_features.py`)

Calculated features for every live postcode, set in `config/3_features.yaml`, written to
`3_features/postcode_features.parquet`. Each column is described in the
[data dictionary](https://richardkappa.co.uk/geodata/variables.html).

- Counts and rates within set distances, and distance to the nearest (including brownfield sites, green belt,
  wind and solar farms)
- Supermarkets by brand and size (GEOLYTIX Retail Points, Great Britain): distance to the nearest store of each
  of 11 main brands, counts within 1 and 5 km, and how many of the brands are within 5 km
- The Ofsted score and test results of the nearest primary and secondary school
- Walking and driving times over OS Open Roads, and what can be reached within N minutes
- Land cover, trees, height, slope, climate and air quality
- Geology: the share of land within 2 km on each of 15 rock types (BGS 1:625,000 map)
- Crops (England): the share of land within 2 km under each of the 10 most grown crops (Crop Map of England)
- House price and crime trends
- Neighbourhood averages over adjoining LSOAs

Planned: a vehicle value per postcode, from MOT results (value per car) scaled down to LSOAs with DfT vehicle
and income data.

## Section 4: visualisations (`04_visualise.py`)

Self-contained HTML pages from steps 2 and 3, written to `<data_dir>/4_visualise/` (open `index.html`); see the
[example output](https://richardkappa.co.uk/geodata/). Pages, layers, locations and variables are set in
`config/4_visualise.yaml`; `--profile web` writes a lighter copy for publishing (`4_visualise_web/`).

- Mini maps
- Map explorer
- Cartograms
- Dynamic cartograms
- Choropleths
- Heat maps
- Small multiples
- Geology
- Farming: crop map layers for England (1 km squares) and June farm survey layers by council for the UK
- Data dictionary

---

## Sources

Every source, its publisher, licence (including what can't be used commercially), any paid alternative not used,
coverage and links is in the [data dictionary](https://richardkappa.co.uk/geodata/variables.html), with every
column and file the pipeline makes. It is built from `config/sources.yaml` by `04_visualise.py` (`<data_dir>/4_visualise/variables.html`).

---

## Section 5: house price model (`05_house_prices.py`)

Predicts Land Registry sale prices in England and Wales as a gap from a local reference price, built only from
earlier same-type sales nearby. Saved models are scored on sales published later, and a challenger that beats the
champion is promoted. The champion is LightGBM: on the November 2026 release it beat the first model (scikit-learn histogram
gradient boosting), with a median error of 12.6% against 15.8% on 72,108 unseen sales. It uses the 50 features the lab chose, plus the home's own EPC (floor area, rooms, energy
efficiency, age). Each sale is matched to its home by postcode and house or flat number, then takes the latest certificate lodged
by the month of the sale (`geodata/step5_models/epc_match.py`, about 93% of sales); only a hashed sale id and the
home details are kept, never addresses. The map variant leaves out
the previous sale and the EPC of each address, which a postcode has not got. `05b_model_lab.py` runs research around the model (feature selection, tuning, LightGBM,
PDP/ICE and SHAP plots) and writes an offline results website. Settings are in `config/5_house_prices.yaml` and
`config/5_model_lab.yaml`; outputs go to `<data_dir>/5_models/`.

```bash
python 05_house_prices.py --monthly   # score saved models, train a challenger, predict postcode prices
python 05b_model_lab.py               # lab stages (resumable); open 5_models/lab/lab1/site/index.html
```

---

## Monthly update check

`scripts/check_updates.py` checks every enabled source for a new release and writes a report to
`<data_dir>/updates/report.md`. If anything changed, it re-downloads those sources and reruns steps 2-4 once
(local and `--profile web`). It never uploads to a website.

- Sources pinned to a year (MOT, air quality, Ofcom, HadUK years) are only reported when a newer year is out.
- The first run records a baseline and doesn't rebuild.
- `--check-only` reports without downloading.
- Steps 2-5 log CPU, RAM, free disk and (with LibreHardwareMonitor's web server on port 8085) CPU temperature
  every 30 seconds to `<data_dir>/updates/usage_*.csv`, with a summary next to each. For any other long run:
  `python scripts/monitor_run.py --csv usage.csv -- python 05b_model_lab.py`.

- New Land Registry data also runs `05_house_prices.py --monthly`.
- Sources whose files carry no version details (snapshots such as NaPTAN or schools) look new every month.
- EPC needs a manual download, so it is not checked: refresh `domestic-csv.zip` by hand.

On Windows, `scripts/monthly_update.ps1` runs it in the conda env (`-CheckOnly` reports only). It can be
registered as a monthly scheduled task with `-Register` (day 2, 02:00 by default), or run by hand.

---

## Repository layout

Files and folders are numbered by the pipeline step they belong to; the rest is shared.

```
01_extract.py                    step 1 runner: download and standardise every source
02_collate.py                    step 2 runner: the flat postcode lookup
03_features.py                   step 3 runner: calculated postcode features
04_visualise.py                  step 4 runner: the HTML maps and the data dictionary page
05_house_prices.py               step 5 runner: house price model (train, score, predict)
05b_model_lab.py                 step 5 research runs and their results website
config/
  1_extract.yaml                 step 1: which sources, and their parameters
  2_collate.yaml                 step 2: the joins and columns of the postcode lookup
  3_features.yaml                step 3: feature groups and their settings
  4_visualise.yaml               step 4: pages, locations, map layers and variables
  5_house_prices.yaml            step 5: filters, reference settings, model families and features
  5_model_lab.yaml               model lab: splits, capacity grid, tuning budgets, candidate features
  sources.yaml                   source catalogue: publisher, dataset, guide, licence, coverage, gaps
  column_descriptions.yaml       column descriptions for the data dictionary
geodata/
  step1_extract/                 one module per data family; each registers its extractors
  step2_collate/                 the join engine (postcode / area / polygon / summary)
  step3_features/                feature groups: densities, distances, network travel and reach, land cover...
  step4_visualise/               mini maps, map explorer, area maps, dynamic cartograms, data dictionary page
  step5_models/                  house price model; lab/ holds the model lab stages and website
  config.py                      loads the YAML, resolves the data folder
  download.py                    cached, resumable, retrying HTTP downloads
  io.py                          Arrow CSV reader, column cleaning, BNG conversion, Parquet writers
  postcode.py                    vectorised postcode_ns standardisation
  geocode.py                     coordinates for every point table (own, from lat/long, or postcode centre)
  dictionary.py                  the data dictionary tables (sources, columns, plottable files)
  descriptions.py                fills column descriptions from config/column_descriptions.yaml
  arcgis.py, govuk.py, vector.py ArcGIS paging, GOV.UK attachment resolver, streaming GDAL -> GeoParquet
scripts/
  setup_and_run_windows.ps1      Windows set-up and run of steps 1-4
  check_updates.py               monthly check for new source releases, then rebuild
  monthly_update.ps1             runs check_updates.py in the conda env (Windows)
```

### Adding a source
Create a function in `geodata/step1_extract/<family>.py`:

```python
from . import source
from .. import download as dl, io
from ..postcode import add_postcode_ns

@source("my_source", order=60, keys=["postcode_ns"], description="What it is")
def my_source(settings, params):
    out = settings.out("my_source") / "my_source.parquet"
    if io.is_fresh(out, settings.reprocess or settings.force):
        return [out]
    f = dl.download(URL, settings.raw("my_source") / "file.csv", force=settings.force)
    t = add_postcode_ns(io.read_csv(f, strings=True), "Postcode")
    io.write_table(t, out)
    return [out]
```

Then add a `my_source:` block with `enabled: true` to `config/1_extract.yaml`.
