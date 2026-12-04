"""Project paths, constants, and API keys."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REFERENCE_DIR = DATA_DIR / "reference"
PHASE1_DIR = DATA_DIR / "phase1_transform"
PHASE2_DIR = DATA_DIR / "phase2_clean"
TEMP_DIR = DATA_DIR / "temp"
DB_PATH = DATA_DIR / "va.duckdb"

VA_STATE_FIPS = "51"
VA_STATE_ABBR = "VA"
# 95 counties + 38 independent cities
VA_COUNTY_EQUIVALENTS = 133

# Each county's PDC and region, hand-built from https://www.vapdc.org/pdc-directory and
# https://www.vapdc.org/pdc-map. Each PDC goes to the metro area (2023 CBSA) most of its market sales are in.
REGIONS_CSV = ROOT / "src" / "reference" / "va_county_regions.csv"

# Census TIGER/Line county boundaries, for assigning a county to properties from their coordinates.
TIGER_COUNTY_URL = "https://www2.census.gov/geo/tiger/TIGER2024/COUNTY/tl_2024_us_county.zip"
TIGER_COUNTY_PATH = REFERENCE_DIR / "tl_2024_us_county.zip"
# Census cartographic boundaries: generalized and clipped to the coastline, for maps (TIGER county polygons
# extend into open water, so they'd fill in much of the Chesapeake Bay).
CB_COUNTY_URL = "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_500k.zip"
CB_COUNTY_PATH = REFERENCE_DIR / "cb_2024_us_county_500k.zip"
# ZCTA cartographic boundaries, 2020: the same vintage as the ZCTA list (va_zips.csv). National, with no state
# field, so filter by ZCTA5CE20 against the Virginia list.
CB_ZCTA_URL = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip"
CB_ZCTA_PATH = REFERENCE_DIR / "cb_2020_us_zcta520_500k.zip"

# Outside benchmarks for the Phase 6 growth figures; the cached copy pins the vintage checked against.
# FHFA's annual county House Price Index (all-transactions), developmental.
FHFA_COUNTY_URL = "https://www.fhfa.gov/hpi/download/annual/hpi_at_county.xlsx"
FHFA_COUNTY_PATH = REFERENCE_DIR / "fhfa_hpi_at_county.xlsx"
# Zillow Observed Rent Index (ZORI), smoothed, all homes, monthly; Zillow Research.
ZORI_ZIP_URL = "https://files.zillowstatic.com/research/public_csvs/zori/Zip_zori_uc_sfrcondomfr_sm_month.csv"
ZORI_ZIP_PATH = REFERENCE_DIR / "zori_zip.csv"
ZORI_COUNTY_URL = "https://files.zillowstatic.com/research/public_csvs/zori/County_zori_uc_sfrcondomfr_sm_month.csv"
ZORI_COUNTY_PATH = REFERENCE_DIR / "zori_county.csv"

FIGURES_DIR = ROOT / "figures"

# /properties pulls properties last sold up to this many days ago, back past 2020-01-01 with margin.
PROPERTIES_MAX_DAYS_SINCE_SALE = 2600
PROPERTIES_SALE_DATE_RANGE = f"*:{PROPERTIES_MAX_DAYS_SINCE_SALE}"

# daysOld range for the listings pull, fixed so cached windows stay valid across days. It spans 2020-2024
# with margin, and listings outside are dropped at load.
LISTINGS_DAYS_OLD_MIN = 640
LISTINGS_DAYS_OLD_MAX = 2600


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Add it to .env (see .env.example).")
    return value
