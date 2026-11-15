import duckdb
import pyarrow as pa
import pytest

from src.build.build_db import (
    ACS_SCHEMA, FEATURES_SCHEMA, LISTINGS_SALE_HISTORY_SCHEMA, LISTINGS_SALE_SCHEMA, MARKET_SCHEMA,
    PROPERTIES_SCHEMA, SALES_SCHEMA, TAX_SCHEMA,
)

# Same tables and column types as data/va.duckdb, so tests never need the real database.
MAIN_SCHEMAS = {
    "properties": PROPERTIES_SCHEMA,
    "property_features": FEATURES_SCHEMA,
    "sales": SALES_SCHEMA,
    "tax_assessments": TAX_SCHEMA,
    "listings_sale": LISTINGS_SALE_SCHEMA,
    "listings_sale_history": LISTINGS_SALE_HISTORY_SCHEMA,
    "market_monthly": MARKET_SCHEMA,
    "acs": ACS_SCHEMA,
    # Columns of data/reference/va_zips.csv and va_zcta_county.csv
    "zips": pa.schema([
        ("zcta", pa.string()), ("primary_county_fips", pa.string()), ("primary_county_name", pa.string()),
        ("va_land_share", pa.float64()), ("n_va_counties", pa.int64()),
    ]),
    "zip_county": pa.schema([
        ("zcta", pa.string()), ("county_fips", pa.string()), ("county_name", pa.string()),
        ("land_area_part", pa.int64()), ("zcta_land_area", pa.int64()), ("land_share", pa.float64()),
    ]),
}


@pytest.fixture
def con():
    c = duckdb.connect()
    for table, schema in MAIN_SCHEMAS.items():
        c.register("empty", pa.Table.from_pylist([], schema=schema))
        c.execute(f"CREATE TABLE main.{table} AS SELECT * FROM empty")
        c.unregister("empty")
    yield c
    c.close()


@pytest.fixture
def spatial_con(con):
    """`con` with DuckDB's spatial extension loaded; skips when it can't be installed (e.g. offline)."""
    try:
        con.install_extension("spatial")
        con.load_extension("spatial")
    except duckdb.Error as e:
        pytest.skip(f"DuckDB spatial extension unavailable: {e}")
    return con
