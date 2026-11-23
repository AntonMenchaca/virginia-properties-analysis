"""Build DuckDB tables from the cached RentCast and ACS JSON (no API calls).

Rebuilds every table in data/va.duckdb:

- zips, zip_county: the VA ZCTA reference files
- county_region: each county or city's Planning District Commission and analysis region
- properties: one row per property, deduped by id
- property_features: one row per property that has a features object; NULL = not in county records
- sales: one row per sale, from each property's sale history plus its last sale
- tax_assessments: one row per property per year (assessed values + property tax)
- listings_sale: one row per address, its latest inactive sale listing; deduped by id
- listings_sale_history: one row per listing event in a listing's history
- market_monthly: zip x month x bedrooms (NULL = all) averages from /markets history
- acs: long format, one row per geography x ACS variable, special codes -> NULL
- acs_variables: readable name, label, and table info for each ACS variable (join on variable)
- request_log: every RentCast call made

Values are loaded as-is; filtering outliers and non-arm's-length sales happens in
the analysis, once the distributions have been looked at.

Run: uv run python -m src.build.build_db  
"""

import csv
import json
import re
from collections.abc import Iterator
from datetime import date

import duckdb
import pyarrow as pa

from src.build.helpers.acs_variable_mapping import ACS_TABLES, ACS_VARIABLES
from src.config import DB_PATH, RAW_DIR, REFERENCE_DIR, REGIONS_CSV, VA_STATE_ABBR

RENTCAST_DIR = RAW_DIR / "rentcast"
ACS_DIR = RAW_DIR / "acs"
BATCH_ROWS = 50_000
# The ACS margin of error for estimates controlled to official counts; treat as 0.
MOE_CONTROLLED = -555555555

PROPERTIES_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("formatted_address", pa.string()),
    ("city", pa.string()),
    ("zip_code", pa.string()),
    ("county_name", pa.string()),
    ("county_fips", pa.string()),
    ("latitude", pa.float64()),
    ("longitude", pa.float64()),
    ("property_type", pa.string()),
    ("bedrooms", pa.int32()),
    ("bathrooms", pa.float64()),
    ("square_footage", pa.int64()),
    ("lot_size", pa.int64()),
    ("year_built", pa.int32()),
    ("subdivision", pa.string()),
    ("zoning", pa.string()),
    ("last_sale_date", pa.date32()),
    ("last_sale_price", pa.int64()),
    ("hoa_fee", pa.float64()),
    ("owner_occupied", pa.bool_()),
    ("owner_type", pa.string()),
])
# Every key RentCast documents for the features object (all 19 appear in the VA data).
FEATURES_SCHEMA = pa.schema([
    ("property_id", pa.string()),
    ("architecture_type", pa.string()),
    ("cooling", pa.bool_()),
    ("cooling_type", pa.string()),
    ("exterior_type", pa.string()),
    ("fireplace", pa.bool_()),
    ("fireplace_type", pa.string()),
    ("floor_count", pa.int32()),
    ("foundation_type", pa.string()),
    ("garage", pa.bool_()),
    ("garage_spaces", pa.int32()),
    ("garage_type", pa.string()),
    ("heating", pa.bool_()),
    ("heating_type", pa.string()),
    ("pool", pa.bool_()),
    ("pool_type", pa.string()),
    ("roof_type", pa.string()),
    ("room_count", pa.int32()),
    ("unit_count", pa.int32()),
    ("view_type", pa.string()),
])
SALES_SCHEMA = pa.schema([
    ("property_id", pa.string()),
    ("sale_date", pa.date32()),
    ("sale_price", pa.int64()),
])
TAX_SCHEMA = pa.schema([
    ("property_id", pa.string()),
    ("year", pa.int32()),
    ("assessed_value", pa.int64()),
    ("land_value", pa.int64()),
    ("improvements_value", pa.int64()),
    ("property_tax", pa.float64()),
])
LISTINGS_SALE_SCHEMA = pa.schema([
    ("id", pa.string()),  # same address id as properties.id
    ("formatted_address", pa.string()),
    ("city", pa.string()),
    ("zip_code", pa.string()),
    ("county_name", pa.string()),
    ("county_fips", pa.string()),
    ("latitude", pa.float64()),
    ("longitude", pa.float64()),
    ("property_type", pa.string()),
    ("bedrooms", pa.int32()),
    ("bathrooms", pa.float64()),
    ("square_footage", pa.int64()),
    ("lot_size", pa.int64()),
    ("year_built", pa.int32()),
    ("status", pa.string()),
    ("price", pa.float64()),  # three listings have cents
    ("listing_type", pa.string()),
    ("listed_date", pa.date32()),
    ("removed_date", pa.date32()),
    ("created_date", pa.date32()),
    ("last_seen_date", pa.date32()),
    ("days_on_market", pa.int32()),
    ("mls_name", pa.string()),
    ("mls_number", pa.string()),
    ("listing_office", pa.string()),
    ("builder_name", pa.string()),
    ("builder_development", pa.string()),
    ("hoa_fee", pa.float64()),
])
# One row per entry in a listing's history; the latest one repeats the listings_sale row.
LISTINGS_SALE_HISTORY_SCHEMA = pa.schema([
    ("property_id", pa.string()),
    ("event", pa.string()),
    ("listed_date", pa.date32()),
    ("removed_date", pa.date32()),
    ("price", pa.float64()),
    ("listing_type", pa.string()),
    ("days_on_market", pa.int32()),
])
MARKET_SCHEMA = pa.schema([
    ("zip_code", pa.string()),
    ("kind", pa.string()),  # "sale" or "rental"
    ("month", pa.date32()),
    ("bedrooms", pa.int32()),  # NULL = all bedroom counts
    ("average", pa.float64()),
    ("minimum", pa.float64()),
    ("maximum", pa.float64()),
    ("total_listings", pa.int64()),
])
ACS_SCHEMA = pa.schema([
    ("vintage", pa.int32()),  # 2024 = 2020–2024 5-year estimates
    ("geo_level", pa.string()),  # "county" or "zcta"
    ("geoid", pa.string()),  # 5-digit county FIPS or ZCTA
    ("name", pa.string()),
    ("table_id", pa.string()),
    ("variable", pa.string()),  # e.g. B25070_007
    ("estimate", pa.float64()),
    ("moe", pa.float64()),
    ("estimate_note", pa.string()),  # e.g. "250,000+" for top-coded medians
])


class BatchWriter:
    """Collects rows and writes them to a DuckDB table in batches, replacing the table."""

    def __init__(self, con: duckdb.DuckDBPyConnection, table: str, schema: pa.Schema):
        self.con, self.table, self.schema = con, table, schema
        self.rows: list[dict] = []
        self.created = False

    def add(self, rows: list[dict]) -> None:
        self.rows.extend(rows)
        if len(self.rows) >= BATCH_ROWS:
            self.flush()

    def flush(self) -> None:
        if self.created and not self.rows:
            return
        self.con.register("batch", pa.Table.from_pylist(self.rows, schema=self.schema))
        if self.created:
            self.con.execute(f"INSERT INTO {self.table} SELECT * FROM batch")
        else:
            self.con.execute(f"CREATE OR REPLACE TABLE {self.table} AS SELECT * FROM batch")
        self.con.unregister("batch")
        self.rows = []
        self.created = True


def to_int(value) -> int | None:
    return None if value is None else int(value)


def to_date(value: str | None) -> date | None:
    return date.fromisoformat(value[:10]) if value else None


def build_reference(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"""
        CREATE OR REPLACE TABLE zips AS
        SELECT * FROM read_csv('{REFERENCE_DIR / "va_zips.csv"}',
                               types={{'zcta': 'VARCHAR', 'primary_county_fips': 'VARCHAR'}})
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE zip_county AS
        SELECT * FROM read_csv('{REFERENCE_DIR / "va_zcta_county.csv"}',
                               types={{'zcta': 'VARCHAR', 'county_fips': 'VARCHAR'}})
    """)


def build_regions(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"""
        CREATE OR REPLACE TABLE county_region AS
        SELECT * FROM read_csv('{REGIONS_CSV}', types={{'county_fips': 'VARCHAR'}})
    """)


def property_row(r: dict) -> dict:
    state_fips, county_fips = r.get("stateFips"), r.get("countyFips")
    return {
        "id": r["id"],
        "formatted_address": r.get("formattedAddress"),
        "city": r.get("city"),
        "zip_code": r.get("zipCode"),
        "county_name": r.get("county"),
        # RentCast gives the 3-digit county code; ACS joins on state + county.
        "county_fips": state_fips + county_fips if state_fips and county_fips else None,
        "latitude": r.get("latitude"),
        "longitude": r.get("longitude"),
        "property_type": r.get("propertyType"),
        "bedrooms": to_int(r.get("bedrooms")),
        "bathrooms": r.get("bathrooms"),
        "square_footage": to_int(r.get("squareFootage")),
        "lot_size": to_int(r.get("lotSize")),
        "year_built": to_int(r.get("yearBuilt")),
        "subdivision": r.get("subdivision"),
        "zoning": r.get("zoning"),
        "last_sale_date": to_date(r.get("lastSaleDate")),
        "last_sale_price": to_int(r.get("lastSalePrice")),
        "hoa_fee": (r.get("hoa") or {}).get("fee"),
        "owner_occupied": r.get("ownerOccupied"),
        # Owner names and mailing addresses are left out on purpose.
        "owner_type": (r.get("owner") or {}).get("type"),
    }


def feature_rows(r: dict) -> list[dict]:
    f = r.get("features")
    if not f:
        return []
    return [{
        "property_id": r["id"],
        "architecture_type": f.get("architectureType"),
        "cooling": f.get("cooling"),
        "cooling_type": f.get("coolingType"),
        "exterior_type": f.get("exteriorType"),
        "fireplace": f.get("fireplace"),
        "fireplace_type": f.get("fireplaceType"),
        "floor_count": to_int(f.get("floorCount")),
        "foundation_type": f.get("foundationType"),
        "garage": f.get("garage"),
        "garage_spaces": to_int(f.get("garageSpaces")),
        "garage_type": f.get("garageType"),
        "heating": f.get("heating"),
        "heating_type": f.get("heatingType"),
        "pool": f.get("pool"),
        "pool_type": f.get("poolType"),
        "roof_type": f.get("roofType"),
        "room_count": to_int(f.get("roomCount")),
        "unit_count": to_int(f.get("unitCount")),
        "view_type": f.get("viewType"),
    }]


def fix_pool(row: dict) -> dict:
    # Two records have pool = "Other" with no poolType: a pool of an unlisted type.
    if isinstance(row["pool"], str):
        row["pool"], row["pool_type"] = True, row["pool_type"] or row["pool"]
    return row


def sale_rows(r: dict) -> list[dict]:
    sales = {}
    for key, event in (r.get("history") or {}).items():
        if event.get("event") == "Sale":
            sales[to_date(key)] = event.get("price")
    # Some records have a last sale but no history; don't lose it.
    last_sale = to_date(r.get("lastSaleDate"))
    if last_sale and last_sale not in sales:
        sales[last_sale] = r.get("lastSalePrice")
    return [{"property_id": r["id"], "sale_date": d, "sale_price": to_int(p)} for d, p in sales.items()]


def tax_rows(r: dict) -> list[dict]:
    assessments = r.get("taxAssessments") or {}
    taxes = r.get("propertyTaxes") or {}
    rows = []
    for year in sorted(set(assessments) | set(taxes)):
        a = assessments.get(year) or {}
        rows.append({
            "property_id": r["id"],
            "year": int(year),
            "assessed_value": to_int(a.get("value")),
            "land_value": to_int(a.get("land")),
            "improvements_value": to_int(a.get("improvements")),
            "property_tax": (taxes.get(year) or {}).get("total"),
        })
    return rows


def property_records() -> Iterator[dict]:
    """Yield each cached /properties record once (the same id can appear in overlapping windows)."""
    seen: set[str] = set()
    n_files = n_records = 0

    for path in sorted((RENTCAST_DIR / "properties" / VA_STATE_ABBR).glob("*.json")):
        envelope = json.loads(path.read_text())
        # Only the sale-date window pulls; skips the probe's leftover pages (*:2600, limit=1).
        if not re.fullmatch(r"\d+:\d+", envelope["params"].get("saleDateRange", "")):
            continue
        n_files += 1
        for r in envelope["data"] or []:
            n_records += 1
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            yield r

    print(f"properties: {n_files} files, {n_records:,} records, {n_records - len(seen):,} duplicates dropped")


def build_properties(con: duckdb.DuckDBPyConnection) -> None:
    properties = BatchWriter(con, "properties", PROPERTIES_SCHEMA)
    features = BatchWriter(con, "property_features", FEATURES_SCHEMA)
    sales = BatchWriter(con, "sales", SALES_SCHEMA)
    taxes = BatchWriter(con, "tax_assessments", TAX_SCHEMA)

    for r in property_records():
        properties.add([property_row(r)])
        features.add([fix_pool(row) for row in feature_rows(r)])
        sales.add(sale_rows(r))
        taxes.add(tax_rows(r))

    for writer in (properties, features, sales, taxes):
        writer.flush()


def listing_records() -> Iterator[dict]:
    """Yield each cached sale listing once (the same id can appear in overlapping windows)."""
    seen: set[str] = set()
    n_files = n_records = 0

    for path in sorted((RENTCAST_DIR / "listings_sale" / VA_STATE_ABBR).glob("*.json")):
        envelope = json.loads(path.read_text())
        # Only the daysOld window pulls; skips the probe's leftover pages.
        if "daysOld" not in envelope["params"]:
            continue
        n_files += 1
        for r in envelope["data"] or []:
            n_records += 1
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            yield r

    print(f"listings_sale: {n_files} files, {n_records:,} records, {n_records - len(seen):,} duplicates dropped")


def listing_row(r: dict) -> dict:
    state_fips, county_fips = r.get("stateFips"), r.get("countyFips")
    builder = r.get("builder") or {}
    return {
        "id": r["id"],
        "formatted_address": r.get("formattedAddress"),
        "city": r.get("city"),
        "zip_code": r.get("zipCode"),
        "county_name": r.get("county"),
        "county_fips": state_fips + county_fips if state_fips and county_fips else None,
        "latitude": r.get("latitude"),
        "longitude": r.get("longitude"),
        "property_type": r.get("propertyType"),
        "bedrooms": to_int(r.get("bedrooms")),
        "bathrooms": r.get("bathrooms"),
        "square_footage": to_int(r.get("squareFootage")),
        "lot_size": to_int(r.get("lotSize")),
        "year_built": to_int(r.get("yearBuilt")),
        "status": r.get("status"),
        "price": r.get("price"),
        "listing_type": r.get("listingType"),
        "listed_date": to_date(r.get("listedDate")),
        "removed_date": to_date(r.get("removedDate")),
        "created_date": to_date(r.get("createdDate")),
        "last_seen_date": to_date(r.get("lastSeenDate")),
        "days_on_market": to_int(r.get("daysOnMarket")),
        "mls_name": r.get("mlsName"),
        "mls_number": r.get("mlsNumber"),
        # Agent and office contact details (names, phones, emails) are left out on purpose.
        "listing_office": (r.get("listingOffice") or {}).get("name"),
        "builder_name": builder.get("name"),
        "builder_development": builder.get("development"),
        "hoa_fee": (r.get("hoa") or {}).get("fee"),
    }


def listing_history_rows(r: dict) -> list[dict]:
    return [
        {
            "property_id": r["id"],
            "event": event.get("event"),
            "listed_date": to_date(event.get("listedDate")),
            "removed_date": to_date(event.get("removedDate")),
            "price": event.get("price"),
            "listing_type": event.get("listingType"),
            "days_on_market": to_int(event.get("daysOnMarket")),
        }
        for event in (r.get("history") or {}).values()
    ]


def build_listings(con: duckdb.DuckDBPyConnection) -> None:
    listings = BatchWriter(con, "listings_sale", LISTINGS_SALE_SCHEMA)
    history = BatchWriter(con, "listings_sale_history", LISTINGS_SALE_HISTORY_SCHEMA)

    for r in listing_records():
        listings.add([listing_row(r)])
        history.add(listing_history_rows(r))

    for writer in (listings, history):
        writer.flush()


def market_row(zip_code: str, kind: str, month: str, bedrooms, entry: dict, suffix: str) -> dict:
    return {
        "zip_code": zip_code,
        "kind": kind,
        "month": date.fromisoformat(month + "-01"),
        "bedrooms": to_int(bedrooms),
        "average": entry.get(f"average{suffix}"),
        "minimum": entry.get(f"min{suffix}"),
        "maximum": entry.get(f"max{suffix}"),
        "total_listings": to_int(entry.get("totalListings")),
    }


def market_rows() -> Iterator[dict]:
    n_zips = 0
    for path in sorted((RENTCAST_DIR / "markets").glob("*/*.json")):
        envelope = json.loads(path.read_text())
        if envelope["status"] != 200:
            continue
        n_zips += 1
        zip_code = envelope["params"]["zipCode"]
        for kind, block, suffix in (("sale", "saleData", "Price"), ("rental", "rentalData", "Rent")):
            history = (envelope["data"].get(block) or {}).get("history") or {}
            for month, entry in history.items():
                yield market_row(zip_code, kind, month, None, entry, suffix)
                for by_bedrooms in entry.get("dataByBedrooms") or []:
                    yield market_row(zip_code, kind, month, by_bedrooms.get("bedrooms"), by_bedrooms, suffix)
    print(f"market_monthly: {n_zips} zips with data")


def build_markets(con: duckdb.DuckDBPyConnection) -> None:
    writer = BatchWriter(con, "market_monthly", MARKET_SCHEMA)
    for row in market_rows():
        writer.add([row])
    writer.flush()


def clean_estimate(value: str | None) -> float | None:
    # Negative values are Census special codes (e.g. -666666666 = too few responses).
    if value is None or float(value) < 0:
        return None
    return float(value)


def clean_moe(value: str | None) -> float | None:
    if value is None:
        return None
    if float(value) == MOE_CONTROLLED:
        return 0.0
    return None if float(value) < 0 else float(value)


def acs_rows() -> Iterator[dict]:
    """Yield one row per geography x variable with estimate and moe as the Census sent them."""
    with (REFERENCE_DIR / "va_zips.csv").open() as f:
        va_zctas = {row["zcta"] for row in csv.DictReader(f)}

    for path in sorted(ACS_DIR.glob("*/*/*.json")):
        vintage, geo_level, table_id = int(path.parts[-3]), path.parts[-2], path.stem
        header, *body = json.loads(path.read_text())
        col = {name: i for i, name in enumerate(header)}
        variables = [h[:-1] for h in header if h.startswith(table_id + "_") and h.endswith("E")]

        for row in body:
            if geo_level == "county":
                geoid = row[col["state"]] + row[col["county"]]
            else:
                geoid = row[col["zip code tabulation area"]]
                # The ZCTA files are national; keep Virginia's.
                if geoid not in va_zctas:
                    continue
            for var in variables:
                yield {
                    "vintage": vintage,
                    "geo_level": geo_level,
                    "geoid": geoid,
                    "name": row[col["NAME"]],
                    "table_id": table_id,
                    "variable": var,
                    "estimate": row[col[var + "E"]],
                    "moe": row[col[var + "M"]],
                    "estimate_note": row[col[var + "EA"]] if var + "EA" in col else None,
                }


def build_acs(con: duckdb.DuckDBPyConnection) -> None:
    writer = BatchWriter(con, "acs", ACS_SCHEMA)
    for row in acs_rows():
        row["estimate"], row["moe"] = clean_estimate(row["estimate"]), clean_moe(row["moe"])
        writer.add([row])
    writer.flush()


def build_acs_variables(con: duckdb.DuckDBPyConnection) -> None:
    rows = [
        {
            "variable": variable,
            "name": name,
            "label": label,
            "table_id": variable[:6],
            "table_name": ACS_TABLES[variable[:6]]["name"],
            "table_title": ACS_TABLES[variable[:6]]["title"],
            "universe": ACS_TABLES[variable[:6]]["universe"],
        }
        for variable, (name, label) in ACS_VARIABLES.items()
    ]
    con.register("batch", pa.Table.from_pylist(rows))
    con.execute("CREATE OR REPLACE TABLE acs_variables AS SELECT * FROM batch")
    con.unregister("batch")

    unmapped = con.execute(
        "SELECT DISTINCT variable FROM acs WHERE variable NOT IN (SELECT variable FROM acs_variables)"
    ).fetchall()
    if unmapped:
        print(f"WARNING: ACS variables with no readable name (add them to acs_variable_mapping): {unmapped}")


def build_request_log(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"""
        CREATE OR REPLACE TABLE request_log AS
        SELECT * FROM read_json('{RENTCAST_DIR / "request_log.jsonl"}', format='newline_delimited')
    """)


def main() -> None:
    with duckdb.connect(str(DB_PATH)) as con:
        build_reference(con)
        build_regions(con)
        build_properties(con)
        build_listings(con)
        build_markets(con)
        build_acs(con)
        build_acs_variables(con)
        build_request_log(con)

        print()
        tables = ("zips", "zip_county", "county_region", "properties", "property_features", "sales", "tax_assessments",
                  "listings_sale", "listings_sale_history", "market_monthly", "acs", "acs_variables",
                  "request_log")
        for table in tables:
            n_rows = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            print(f"{table:21} {n_rows:>10,} rows")
    print(f"\nSaved to {DB_PATH}")


if __name__ == "__main__":
    main()
