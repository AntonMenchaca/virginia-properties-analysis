# Virginia Property Analysis

Analysis of Virginia property data (RentCast API) and Census ACS data, 2020–2024.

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
