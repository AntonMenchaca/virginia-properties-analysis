# Virginia Property Analysis

A data mining project on Virginia home sales from 2020 to 2024 (CS 6220, Northeastern, Fall 2026). It asks
three questions: where prices rose fastest, what drives prices, and whether prices can be predicted.

**Results in brief**

- Prices rose about 40% for the same kind of single-family home, against about 27% with no controls.
- Where a home is explains more of its price (48.9%) than what it is (39.4%).
- Cheaper counties grew faster. County figures are within 7.4 points of FHFA's independent index.
- A LightGBM model prices a typical 2024 sale to within about 8%, against 11% for a regression.

The final report is in [`report/final_report.pdf`](report/final_report.pdf). An earlier draft is in
[`report/final_report_draft.pdf`](report/final_report_draft.pdf).

## Where the data came from

| Source | What it gives | How it's obtained |
|---|---|---|
| [RentCast API](https://www.rentcast.io/api) | 723,969 properties, 892,508 sales, 484,600 listings, monthly zip rents | `src.fetch.fetch_properties`, `fetch_listings`, `fetch_markets` (paid API key) |
| Census ACS 5-year (2020–2024 and 2015–2019) | Income, education, tenure, commute and other traits by county and zip area | `src.fetch.fetch_acs` (free API key) |
| Census boundary files | County and zip-area shapes | `src.build.build_zip_list`, `src.build.download_counties` |
| FHFA county house price index, Zillow rent index | Outside checks only; they never enter the results | `src.build.download_benchmarks` |

None of the data is in this repository. `data/` and `figures/` are gitignored because they are built from
RentCast records, and notebook outputs are cleared before committing.

## Setup

1. Install dependencies (Python 3.13, [uv](https://docs.astral.sh/uv/)):
   ```
   uv sync
   ```
2. Copy `.env.example` to `.env` and fill in `RENTCAST_API_KEY` and `CENSUS_API_KEY`.
3. Build the Virginia zip code list:
   ```
   uv run python -m src.build.build_zip_list
   ```
   This writes `data/reference/va_zips.csv` and `data/reference/va_zcta_county.csv`.

All downloaded data lives in `data/`, which is gitignored.

## Reproducing the results

Run these in order from the repository root. Each step is described in the section named beside it.

| Step | Command | Section |
|---|---|---|
| 1. Pull the data | `uv run python -m src.fetch.fetch_acs`, then `fetch_properties`, `fetch_listings`, `fetch_markets` | 3 |
| 2. Load it into DuckDB | `uv run python -m src.build.build_db` | 4 |
| 3. Download boundaries and benchmarks | `uv run python -m src.build.download_counties` and `src.build.download_benchmarks` | 7, 8 |
| 4. Build the clean tables | `uv run python -m src.build.build_clean` | 6 |
| 5. Run the analysis | Notebooks `05_eda_kde`, `06_price_growth`, `07_drivers`, `08_price_model`, top to bottom | 7–10 |
| 6. Rebuild the page's data | `uv run python -m src.build.export_web` | 11 |
| 7. Run the tests | `uv run pytest` | |

Notes:

- Step 1 makes about 3,656 RentCast calls, which RentCast bills for. Responses are cached, so a rerun
  sends nothing that is already on disk.
- Verified on 2026-12-12: rebuilding the database from the cached raw files (step 2) gave all 13 tables
  identical to the working database, row for row, and the clean tables built from it (step 4) were identical
  too. Steps 5 to 7 were rerun on 2026-12-07 and the results matched. Step 1 was not repeated, since it
  would re-bill every RentCast call and RentCast's records change over time.
- Step 2 also needs the zip list from Setup step 3 (`src.build.build_zip_list`).
- LightGBM's predictions reproduce across machines, but the per-sale SHAP breakdowns can differ, because
  credit shifts among overlapping location inputs.
- The interactive page runs without any of this, from the committed `web/public/data/` (section 11).

## Pipeline, step by step

Raw API responses are saved to disk exactly as received and are never edited. Every later
step reads them and writes its own output, so any step can be rebuilt from the raw files.

### 1. Virginia zip list

`src.build.build_zip_list` downloads the Census 2020 ZCTA-to-county relationship file and
keeps every ZCTA with land in a Virginia county: 907 ZCTAs, with their county overlaps.
The `/markets` pull loops over this list, and the national ACS ZCTA tables are filtered to it.

### 2. RentCast probe

`src.fetch.probe_rentcast` made a handful of calls to check listing history depth, total
counts, and whether deep statewide offsets work before committing to the bulk pulls.
The main finding: one statewide `/properties` result set (about 724k records) times out
when paged near its end, so the bulk pulls split the query into smaller windows.

### 3. Bulk pulls

All RentCast calls go through `src/rentcast.py`: cache-first (a request already on disk is
never sent again), throttled to 15 requests/s, retried on 429/5xx, and logged to
`data/raw/rentcast/request_log.jsonl`. The pulls made 3,656 calls in total.

| Source | Module | How | Result |
|---|---|---|---|
| `/properties` | `src.fetch.fetch_properties` | Statewide, split into 14-day `saleDateRange` windows (one-day overlaps); windows over 5,000 records split in half | 723,969 properties sold since late 2019, with sale history, tax assessments and house features |
| `/listings/sale` | `src.fetch.fetch_listings` | Statewide inactive listings, 7-day `daysOld` windows; oversized windows split in half | 484,600 listings |
| `/markets` | `src.fetch.fetch_markets` | One call per VA zip | Monthly rent stats from Apr 2020 and sale stats from Jan 2024; 860 of 903 zips returned data |
| Census ACS | `src.fetch.fetch_acs` | 14 whole tables (`group(<table>)`), 2020–2024 5-year, plus the 2015–2019 baseline | 133 counties; 907 ZCTAs (887 in 2015–2019, which uses 2010 ZCTA boundaries) |

`daysOld` counts back from today, so listing windows sit on a fixed day grid (`LISTINGS_DAYS_OLD_MIN..MAX`
in `src/config.py`) rather than calendar years; that keeps cached pages valid when a run resumes on a later
day. Listings outside 2020–2024 are dropped by `listedDate` at load.

Run each with `uv run python -m <module>`; each module's docstring lists quick-test flags.
`src/fetch/fetch_pipeline.ipynb` runs the pulls in order.

**Personal data is scrubbed from the raw files after every pull.** `src.fetch.scrub_pii` removes the
fields below from every cached RentCast response. The properties, listings and probe pulls run it
when they finish; you can also run it on its own with `uv run python -m src.fetch.scrub_pii`. It
rewrites each file in place, so the cache-first client still finds it and never calls RentCast again.
Each run appends what it removed to `data/raw/rentcast/pii_scrub_log.jsonl`, and a second run removes
nothing. Apart from these fields, the raw files are exactly as received.

| Removed from | Fields | Why |
|---|---|---|
| `/properties` | `owner.names`, `owner.mailingAddress` | Who owns the home and where they get mail: personal data, and no step uses it. `owner.type` (Individual / Organization) stays. |
| `/listings/sale` (and long-term rental, if pulled) | `listingAgent`, `listingOffice` | Agents' and brokerages' names, emails, phones and websites: personal data (many brokerages are named after a person), and no step uses it. |
| same | `builder` (name, development, phone), `mlsNumber` | No step needs them. |

The first scrub (2026-11-23) removed owner names from 675,827 property records, mailing addresses
from 672,442, and agent details from 60,057 listings. Rebuilt from the scrubbed files, every table
is identical to before, except for the listing columns that were dropped with these fields.

### 4. Load the raw data

Two loaders flatten the nested JSON into tables, as-is. Duplicates from the overlapping
windows are removed by `id`; nothing else is filtered.

- `src.build.build_db` builds `data/va.duckdb`.
- `src.build.phase1_transform_to_csv` writes the same tables as CSVs to `data/phase1_transform/`.

`src/build/build_pipeline.ipynb` runs both.

| Table | Rows | One row per |
|---|---|---|
| `properties` | 723,969 | property |
| `property_features` | 652,098 | property with a features record (a NULL field = not in county records) |
| `sales` | 892,508 | sale event (sale history plus last sale) |
| `tax_assessments` | 2,065,651 | property × year |
| `listings_sale` | 484,600 | listing |
| `listings_sale_history` | 49,150 | listing event |
| `market_monthly` | 310,617 | zip × month × bedroom count (NULL = all), sale or rental |
| `acs` | 164,800 | vintage × geography × ACS variable (Census special codes become NULL) |
| `acs_variables` | 80 | ACS variable, with a readable name and label |
| `zips`, `zip_county` | 907, 1,314 | ZCTA; ZCTA × county overlap |
| `county_region` | 133 | county or independent city, with its Planning District Commission and region |
| `request_log` | 3,656 | RentCast call |

#### What the load leaves out

The load drops no row for its content. It leaves out only repeats and records outside Virginia, and
it leaves out fields no step uses.

| Rows not loaded | How many | Why |
|---|---|---|
| Repeated `/properties` ids | 21,000 of 744,969 records | Overlapping sale-date windows return the same property twice; the first copy is kept |
| Repeated listing ids | 6,113 of 490,713 records | Same, for the overlapping `daysOld` windows |
| The probe's leftover pages | 3 properties files, 2 listings files | Probe queries (checking history depth and paging), not bulk-pull windows |
| `/markets` responses that aren't 200 | 43 of 903 zips | RentCast had no market data for them |
| ACS ZCTAs outside Virginia | all but 907 (2020–2024) / 887 (2015–2019) | Since 2020 the API can't filter ZCTAs by state, so the pull is national |

| Fields not loaded | Why |
|---|---|
| The scrubbed fields above | Not in the raw files any more |
| `addressLine1`, `addressLine2`, `state` | Repeat `formattedAddress`; `stateFips` + `countyFips` become `county_fips` |
| `assessorID`, `legalDescription` | Parcel identifiers no step uses |
| `/properties` history events other than `Sale` | Every event in the data is a sale |
| `/markets` medians, per-sqft values, days on market, new-listing counts, property-type splits and the current-month snapshot | Not loaded so far. The medians and property-type splits exist only for some months (37% of rental zip-months, 80% of sale zip-months). Worth revisiting for rent growth |

`county_region` comes from `src/reference/va_county_regions.csv`, the one hand-built reference file. It is
committed because Virginia's PDC roster is a web page, not a download (sources in `src/config.py`). The 21
PDCs roll up into 8 regions, each PDC going to the metro area most of its 2020–2024 market sales are in.
Five counties belong to two PDCs; each goes to the one that shares its metro area. Join on
`clean.sales.county_fips_final`.

### 5. Profile the data

`src/helpers/` profiles the phase 1 CSVs without changing them: null counts, distinct
values, type checks, number ranges, placeholder codes, text variants, and links between
tables. `src/helpers/analyze_csv.ipynb` walks through these checks for one CSV at a time.

### 6. Data cleaning

Rows are flagged with the reason they'd be excluded rather than deleted, so each analysis
picks its own filters and every exclusion is backed by evidence.

```
uv run python -m src.build.build_clean
```

- Builds a `clean` schema in `data/va.duckdb`: a copy of every main table (`properties`,
  `sales`, `tax_assessments`, `listings_sale`, `listings_sale_history`, `market_monthly`,
  `acs`) with one extra column per rule. The main tables are only read; the build fingerprints
  them before and after and fails if any changed.
- Flags are TRUE (flagged), FALSE (checked, passed) or NULL (couldn't be judged, e.g. no
  assessment to compare with). Nothing is deleted or overwritten.
- `clean.sales.is_market_sale` is the one filter for arm's-length, single-parcel residential
  sales: TRUE when every exclusion flag is FALSE or NULL. `attr_trust` says whether today's
  bedrooms and year built describe the home as it was when it sold.
- Data-derived cutoffs (fences, the multi-parcel distance and group size) are computed from the
  data on every build and stored in `clean.rule_thresholds`, with their sensitivity checks in
  `clean.build_notes`. Fixed cutoffs, such as the 30-listing minimum for a rent cell, state
  their reason.
- `clean.market_monthly.flag_rent_break` marks months where a zip's rent series jumps (RentCast
  source changes). Measure rent growth within a zip between flags, and build regional series
  from zip-level changes, not one listing-weighted mean across zips.
- Outputs go to `data/phase2_clean/`: `decision_log.md` (every rule: why, its cutoff, what it
  flagged) and one CSV per clean table.

`src/build/clean_evidence.ipynb` derives each data-driven cutoff step by step, with plots.

#### How each rule works

Fences are Tukey fences (Q1 − k·IQR, Q3 + k·IQR) on log values, and every rule uses k = 3 ("far out"), so a
flag means implausible, not just unusual.

- **County from coordinates** (`clean/properties.py`):
  - Each property's county is the Census TIGER boundary its point falls inside. RentCast's county is used
    only when the point is in no boundary.
  - RentCast disagrees about 1.5% of the time, and its disagreements follow the mailing city. For example,
    Richmond city homes are labeled Richmond County, about 70 km away. The zip's primary county is worse,
    disagreeing about 11% of the time.
  - `flag_county_mismatch` keeps every disagreement visible.
  - TIGER (NAD83) and RentCast (WGS84) differ by under 2 m in Virginia, so points are compared as-is.
    Distances use Virginia Lambert (EPSG:3968), in meters.
- **Duplicate records** (`clean/properties.py`):
  - The same house is sometimes stored under two ids that differ only in the city name ("Ashburn" vs
    "Brambleton"), so records are grouped by street line, unit and zip.
  - The record kept is the one with the most attributes, then one with an assessment, then one with a
    listing, then the smallest id.
  - A unit is a whole word such as Unit, Apt, Lot or Ste, or "#", found anywhere before the city. That
    keeps "Lot 43" and "Lot 44" apart, while Sterling and Floyd don't count as units.
- **Bedrooms:** more than 10 bedrooms is flagged only below 100 sqft per bedroom.
  - The smallest habitable room is 70 sqft (IRC R304.1), and a home also needs a kitchen, bathrooms and halls.
  - Among 11+ bedroom records, nothing falls between 80 and 183 sqft per bedroom. Below that gap are
    errors like 482 bedrooms in 482 sqft.
- **Sale price vs assessment** (`clean/assessment.py`):
  - Each sale is paired with its sale-year assessment, else the prior year's. A later assessment may already
    reflect the sale.
  - Fences are computed per county × sale year × which assessment year was used, since a prior-year
    assessment lags one more year of appreciation.
  - Only homes known to be older are judged. Of 11,437 in-scope 2020–2024 sales at 3× their assessment or
    more, 65% were new construction, whose assessment values only the lot.
  - Homes with no build year are skipped too: in Chesterfield 2024, 185 of 191 sales at 3×+ had no build
    year and a lot-only assessment.
  - The fences leave out every sale that shares a date, price and zip with another, since bundled deeds
    would widen them.
- **Multi-parcel deeds** (`clean/multi_parcel.py`):
  - A group is sales with the same date, price and zip.
  - A group is flagged when every member is within D m of another member. D is where grouped-pair
    distances stop being more than twice as common as random same-zip, same-day pairs.
  - A group is also flagged at k or more members, whatever the distance. k is the smallest size that 200
    price shuffles almost never build.
  - The shuffle counts each transaction (date + price + zip) once. Shuffling rows instead treated a
    200-parcel deal as 200 independent sales, so chance rebuilt it and pushed k to 195.
  - Either way, a group is cleared when every member has evidence it sold on its own: its own listing near
    the price, or a normal ratio to its own assessment.
  - The listing-ratio fences use 2020–2024 sales only, because a 2025 sale can only match a slow-selling
    2024 listing.
- **Price per sqft** (`clean/ppsf.py`):
  - Fences are computed per county × property type × sale year.
  - A thin group first falls back to the county's own pooled 2020–2024 sales, shifted to the target year by
    the statewide median. A county's own other years reproduce its fences far better than statewide
    fences do (median error 0.12 vs 0.86 in log units).
  - Next it falls back to statewide type × year fences, or it isn't judged.
  - Only in-scope sales with a real price and date and a plausible size are judged, which excludes
    duplicates and multi-parcel rows.
- **Attribute trust** (`clean/attr_trust.py`): whether today's attributes describe the home at its sale.
  - **contradicted:** built after the sale; or its listing shows bedrooms two or more away from the record;
    or the improvements value jumped after the sale by more than the county's normal for the same years.
  - **confirmed:** its listing matches, or its improvements growth is normal.
  - **no_contrary_evidence:** everything else.
  - Contradicting evidence wins.
  - A one-bedroom gap is set aside: its share doesn't grow with time since the sale, so it's a counting
    difference such as a den, not a change.
  - Square footage is never compared, because listing and county sqft agree within 5% only 57% of the time.
  - The growth check judges only homes known to be older. 16.5% of homes built in the sale year or the year
    before more than doubled their improvements value, against 4.1% of older homes.
- **Rents and ACS** (`clean/area.py`):
  - A rental cell under 30 listings is flagged thin. That's a convention, since noise falls steadily with
    the count and never levels off.
  - `flag_rent_break` marks a month whose rent or listing count moved far more than is normal for a cell
    its size (RentCast source changes, July 2021 and March 2023).
  - Each ACS estimate gets its coefficient of variation and a reliability level, and values at a published
    limit ("250,000+") are flagged.
- **`is_market_sale`** (`clean/composite.py`): TRUE when every exclusion flag is FALSE or NULL, since NULL
  means a rule couldn't judge the sale, which is not evidence against it. Informational flags, such as a
  quick resale, aren't exclusions.

### 7. Exploratory analysis (distributions)

`notebooks/05_eda_kde.ipynb` looks at the shape of the data before any modeling: how prices and
price per sqft are distributed, how that shifted from 2020 to 2024, and how the regions differ. It
reads the `clean` schema read-only. It needs the Census cartographic county boundaries for its maps:

```
uv run python -m src.build.download_counties
```

Open the notebook with the project's virtual environment as its kernel and run it top to bottom. It
writes 10 figures to `figures/05_eda/`, which is gitignored like `data/`, since the figures are built
from RentCast data. Outputs are cleared before committing (`uv run python -m src.helpers.clear_outputs
notebooks/05_eda_kde.ipynb`). The data pulls and statistics it uses are in `src/analysis/eda.py`, which
the tests cover.

What it settles for the later analysis (each with its evidence in the notebook):
- **Population:** 2020–2024 market sales (`is_market_sale`), except homes whose square footage is
  flagged implausible. Those include whole apartment buildings sold as one "Condo" or "Single Family".
- **Scale:** log sale price and log price per sqft. The log removes nearly all the skew in every
  region.
- **KDE bandwidth:** Silverman's robust rule (`eda.robust_bw_factor`). Log prices have long tails that
  make sd-based rules (Scott's) flatten the peak. Narrower widths only pick up price rounding.
- **Regions:** 8 regions built from Virginia's 21 Planning District Commissions, for plots and summaries.
  Prices differ as much within a region as between regions, so models use county or PDC.
- **ACS features:** masked where their own margin of error, derived with the Census formulas, gives a
  CV above 0.40. County level for comparisons across places.

The notebook ends with the data gaps the later phases have to handle: sales no price rule can judge,
thin zips, rent data that covers mostly metro zips and has RentCast source changes, and collinear
ACS features.

### 8. Price and rent growth

`notebooks/06_price_growth.ipynb` measures how much home prices rose from 2020 to 2024 in each county,
in a way that isn't fooled by which homes happened to sell, and how much rents rose statewide and by
region. Like the EDA notebook, it reads the `clean` schema read-only, needs the county boundaries from
`src.build.download_counties` and the outside benchmarks below, writes its figures to
`figures/06_growth/` (gitignored), and has its outputs cleared before committing. The estimation code is in `src/analysis/prices.py` and `src/analysis/rents.py`, which the
tests cover.

How growth is measured:
- **Prices: a hedonic index** (`prices.fit_hedonic`). Each sale's log price is regressed on its sale
  year plus its square footage, lot size, bedrooms, bathrooms, age, property type and zip. The year
  terms are price growth with those held fixed. Sales priced far from what those predict (about 5%,
  such as distressed sales) are flagged by `prices.flag_price_outliers` and left out of the fits: where
  their share changes between years, the index would read the change as growth. Standard errors are
  clustered by zip. A repeat-sales index (`prices.fit_repeat_sales`) is
  kept only as a check: RentCast records a home's earlier sales mostly when it resold recently, so the
  homes with two recorded sales aren't a fair sample.
- **Two populations:** single-family homes, and the full mix of types. They differ where condos are
  common.
- **Thin counties:** every county's figure is its own estimate pulled toward the centre of its Planning
  District Commission (PDC), by more the noisier the estimate is (`prices.shrunk_growth`). The weight on
  its own estimate comes from its standard error and from how much counties in a PDC truly differ, so a
  big county keeps its own figure and a thin one mostly takes its PDC's. Each figure carries its weight
  and an interval.
- **Rents:** RentCast's monthly zip averages, with the statewide seasonal pattern removed. Growth is a
  listing-weighted trend inside each stretch between RentCast source changes (`flag_rent_break`), of 6+
  months each. It's reported statewide and by region (the median zip), covering metro zips only. Zip and
  county rent growth isn't reported: zip by zip it doesn't agree with Zillow's rent index beyond chance.
- **Outside checks:** FHFA's annual county House Price Index and Zillow's Observed Rent Index (ZORI, by zip
  and county; source: Zillow Research) measure the same markets differently. They only check the results
  and never enter them. Download them once (public files, cached in `data/reference/`):
  ```
  uv run python -m src.build.download_benchmarks
  ```
  `src/analysis/benchmarks.py` reads them. Both are revised as new data arrives, so the cached copies pin
  the vintage the notebook was checked against; delete a file to refresh it.

The notebook also compares the median-based answers with the hedonic index, shows each region's
year-by-year path, tests whether counties moved apart over time with an SVD checked against simulated
sampling noise (no shared pattern of 10% or more), compares the results with FHFA and Zillow, and ends with a summary of what
Phase 6 settled. The noise baseline resamples each cell around its own median (`rents.sampling_null`)
rather than shuffling columns: differencing ties neighboring columns together, so a shuffled baseline sits
too low and lets noise pass for shared timing.

### 9. What drives prices

`notebooks/07_drivers.ipynb` asks how much of a sale price comes from the house and how much from where
it is, which neighborhood traits explain "where", and which 2015–2019 county traits went with faster
2020–2024 growth. It reads the `clean` schema read-only, needs the county and ZCTA boundaries from
`src.build.download_counties` and the FHFA file from `src.build.download_benchmarks`, writes its figures to
`figures/07_drivers/` (gitignored), and has its outputs cleared before committing. The estimation code is
in `src/analysis/drivers.py`, which the tests cover.

How it works:
- **Population:** the same sales as the hedonic index in section 8 (price outliers and contradicted
  attributes left out), single-family homes and then all types. Market sales with no square footage are
  outside the model.
- **Stage 1, one row per sale** (`drivers.fit_stage1`): log price on the house's features, zip effects and
  sale-month effects. Its explained variance is split between house, location and month by Shapley values
  (`drivers.block_r2`, `drivers.shapley_shares`), which average each block's added R² over every order the
  blocks could enter, and report each block's own and shared parts.
- **Neighborhood traits:** 12 ACS features per zip (income, education, work, age, tenure, density, housing
  stock, commuting; no price or rent variables), combined into three varimax-rotated principal components
  (`drivers.fit_pca`): detached and owner-occupied, affluence, and newer housing with long commutes.
- **Stage 2, one row per zip** (`drivers.fit_stage2`): each zip's effect from stage 1 on the three
  components and its PDC, weighted by 1 / (SE² + τ²) with τ the true spread between zips, and standard
  errors clustered by county. `drivers.location_split` splits location's share into traits, PDC and local.
- **Growth regression** (`drivers.meta_regression`): each county's own 2020–2024 growth estimate from
  section 8 (not its shrunk figure) on 2015–2019 traits, weighted by its precision, with standard errors
  clustered by PDC.

The notebook also refits on sales with confirmed attributes only and with county instead of PDC effects,
checks the three PDCs with the largest hedonic corrections against flexible age and size effects
(`drivers.flexible_growth`) and FHFA, smooths the monthly index with a local-level model
(`drivers.local_level_smooth`), and ends with a summary of what Phase 7 settled and what the price model
has to handle.

### 10. Price model

`notebooks/08_price_model.ipynb` predicts 2024 sale prices with two models trained on 2020–2023 and shows
where they fail. It reads the `clean` schema read-only, needs the county boundaries and the FHFA file
(sections 8–9), writes figures to `figures/08_model/` (gitignored) and tables for the interactive page to
`exports/08_model/`. The code is in `src/analysis/model.py`, which the tests cover. LightGBM and SHAP are
project dependencies (`uv sync`).

How it works:
- **A time-adjusted price:** both models predict log price minus a monthly market index for the sale's PDC
  (or its region, for PDCs under 20,000 training sales; `model.pdc_index`), so neither has to extrapolate time.
  The 2024 market level is then added back two ways: **valuation**, the level at the sale month estimated from
  the *other* 2024 sales in five folds (`model.crossfit_index`), and **forecast**, the end-of-2023 level plus
  the last 12 months' drift (`model.forecast_index`).
- **The regression:** section 9's two stages on the time-adjusted price, with each zip's effect pulled toward
  what its neighborhood traits predict (`model.fit_baseline`, `model.predict_baseline`).
- **LightGBM:** the house, coordinates, PDC, county and the three neighborhood traits (`model.lgbm_features`,
  `model.fit_lgbm`, deterministic). SHAP values come from LightGBM's own TreeSHAP (`model.lgbm_contributions`).
- **No peeking at 2024:** price outliers are flagged on the training years only (`model.flag_training_outliers`)
  and only removed from training; every 2024 sale is scored. All choices are made on 2020–2022 against 2023,
  and the rule for picking a model (the regression unless LightGBM's single-family valuation RMSE is at least
  5% lower, with a 95% zip-clustered bootstrap interval below zero; `model.paired_bootstrap`) is written
  down before 2024 is scored.

The exports are Parquet, checked for personal-data columns before writing (`model.write_export`):
`errors_by_area` (zip, county, PDC, region, state), `errors_by_band` (predicted-price quintiles),
`shap_by_area` and `shap_curves` are committed; `test_predictions` (every 2024 sale with its address,
coordinates, prices and predictions) and `shap_by_sale` are regenerated by the notebook and kept out of git
(too big); the page uses a compact form of them (section 11). Rerunning the notebook from scratch takes
about 30–40 minutes (the LightGBM search and SHAP).

### 11. Interactive page

`web/` is a static page for presenting the results live: one map with a **Counties** view (growth, typical
price, neighborhood traits or model error, by county or zip, with a panel per county) and a **Sales** view
(every 2024 test sale as a dot; click one for its prices, both models' predictions and a dollar waterfall of
why LightGBM priced it there), plus a charts drawer. The view is kept in the URL, so a slide can link to it.
It's Vite + React + TypeScript, MapLibre with OpenFreeMap's OpenStreetMap tiles (no token), deck.gl for the
dots and Vega-Lite for the charts.

Run it (Node 22 via nvm; everything installs into `web/`):
```
cd web
nvm use
npm ci
npm run dev        # http://localhost:5173
```

The page reads `web/public/data/`, which is committed so it builds without the Python side. It's made from
`exports/` by `src/build/export_web.py`; rebuild it after rerunning notebooks 06–08:
```
uv run python -m src.build.export_web
```
That script refuses personal-data columns, prints file sizes and fails over its budget (25 MB in all,
3 MB of boundaries). Boundaries are simplified Census shapes; house details for the sale panel come from
the database read-only. `tests/test_web_consistency.py` checks the web data still matches the exports.

Web data files (the per-sale exports from notebook 08 aren't committed; these are):
- `counties.geojson`, `zips.geojson`: boundaries with ids only, simplified together at 250 m so shared
  borders stay shared.
- `county_panels.json`, `zip_values.json`, `charts.json`: the panel, map and chart numbers.
- `sales.bin` + `sales.json`: every 2024 test sale as little-endian float32 columns, plus a manifest of the
  columns and codes. A sale's id on the page is its row.
- `sale_detail/<county_fips>.json`, loaded when a sale is clicked:
  - `houses`: each house once, with its address, type, sqft, beds, baths and year built.
  - `sales`: each sale's row in `sales.bin`, its house and month, and its waterfall as
    [feature, hundreds of dollars] steps (feature −N means "N smaller").
  - The page sets the waterfall's start to the prediction minus the steps, so it always lands on the
    prediction; rounding moves the start by at most $50 a step.

Tests: `npm test` (unit), `npm run e2e` (Playwright against a small made-up dataset in
`web/e2e/fixtures/`, regenerated with `npm run fixtures`; locally it uses the installed Chrome),
`npm run typecheck`, `npm run lint`. GitHub Actions (`.github/workflows/ci.yml`) runs these and the
Python tests on every push and pull request.

Deploys: Vercel, with the project's root directory set to `web/` (`web/vercel.json` holds the build
settings; the Node version comes from `engines`). Connecting the GitHub repo to a Vercel project is a
one-time step in Vercel's dashboard; after that the default branch deploys to production and every other
branch gets a preview URL.

## Layout

```
data/                        # gitignored
  raw/rentcast/<endpoint>/   # cached API responses, one JSON file per page
  raw/acs/<vintage>/<geo>/   # one JSON file per ACS table
  reference/                 # ZCTA–county relationship file, VA zip list, boundaries, FHFA and Zillow indexes
  phase1_transform/          # flattened CSVs
  phase2_clean/              # clean tables as CSVs, plus decision_log.md
  va.duckdb
figures/<phase>/             # gitignored: saved plots, e.g. figures/05_eda/
exports/<phase>/             # tables for the interactive page (aggregates committed; per-sale files ignored)
notebooks/                   # analysis notebooks, one per phase (outputs cleared)
src/
  config.py                  # paths, constants, API keys
  rentcast.py                # RentCast client
  reference/                 # hand-built reference tables (county -> PDC -> region)
  fetch/                     # API pulls: run as src.fetch.<module>
  build/                     # raw JSON -> tables: run as src.build.<module>
  analysis/                  # tested data pulls and statistics for the notebooks
  helpers/                   # CSV viewing, profiling and plots
report/                      # the final report and its earlier draft
web/                         # the interactive page (section 11)
  public/data/               # web data made by src/build/export_web.py (committed)
  src/                       # React app: data/, county/, sales/, charts/, components/, state/
  e2e/                       # Playwright smoke test and its made-up fixture data
.github/workflows/ci.yml     # Python and page tests
```
