"""Pull Census ACS 5-year tables for Virginia counties and ZCTAs.

Each table is saved as the Census API returns it (a JSON array of rows, header row
first) to data/raw/acs/<vintage>/<geo>/<table>.json, and skipped on later runs.
Since 2020 the API can't filter ZCTAs by state, so the ZCTA pull is national; it's
filtered to Virginia with data/reference/va_zips.csv 

Run: uv run python -m src.fetch.fetch_acs
"""

import httpx

from src.config import RAW_DIR, VA_STATE_FIPS, require_env

ACS_DIR = RAW_DIR / "acs"
# 2024 = the 2020–2024 5-year estimates; 2019 = the 2015–2019 baseline, measured before the growth
# being explained, so drivers of 2020–2024 growth aren't read from the same years.
VINTAGES = [2019, 2024]
TABLES = {
    "B25064": "Median gross rent",
    "B25077": "Median home value",
    "B19013": "Median household income",
    "B25070": "Gross rent as % of household income",
    "B25071": "Median gross rent as % of household income",
    "B25003": "Tenure (owner vs. renter)",
    "B01003": "Total population",
    "B25024": "Units in structure",
    "B25035": "Median year structure built",
    "B08303": "Travel time to work",
    "B25001": "Housing units",
    "B23025": "Employment status",
    "B15003": "Educational attainment",
    "B01002": "Median age",
}
GEOGRAPHIES = {
    "county": {"for": "county:*", "in": f"state:{VA_STATE_FIPS}"},
    "zcta": {"for": "zip code tabulation area:*"},
}


def fetch_table(client: httpx.Client, key: str, vintage: int, geo: str, table: str) -> str:
    params = {"get": f"group({table})", **GEOGRAPHIES[geo], "key": key}
    resp = client.get(f"https://api.census.gov/data/{vintage}/acs/acs5", params=params)
    # Errors never print the URL, since it contains the API key.
    if resp.status_code != 200:
        raise RuntimeError(f"Census {resp.status_code} for {vintage} {geo} {table}: {resp.text[:300]}")
    if not resp.text.lstrip().startswith("["):
        # An invalid key comes back as a 200 HTML page.
        raise RuntimeError(f"Census returned non-JSON for {vintage} {geo} {table} (invalid key?): {resp.text[:300]}")
    return resp.text


def main() -> None:
    key = require_env("CENSUS_API_KEY")
    with httpx.Client(timeout=120) as client:
        for vintage in VINTAGES:
            for geo in GEOGRAPHIES:
                for table, label in TABLES.items():
                    path = ACS_DIR / str(vintage) / geo / f"{table}.json"
                    if path.exists():
                        continue
                    text = fetch_table(client, key, vintage, geo, table)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    part_path = path.with_suffix(".part")
                    part_path.write_text(text)
                    part_path.rename(path)
                    print(f"{vintage} {geo:6} {table} {label}: {text.count(chr(10))} rows")


if __name__ == "__main__":
    main()
