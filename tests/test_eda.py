from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.analysis.eda import flag_removals, market_sales, rent_points, zip_coverage
from src.build.build_db import build_regions
from src.build.clean.rules import EXCLUSION_FLAGS
from tests.factories import insert

# Only the clean columns the EDA reads; the clean build itself is tested elsewhere.
CLEAN_SALES = pa.schema([
    ("property_id", pa.string()), ("sale_date", pa.date32()), ("sale_price", pa.int64()),
    ("property_type", pa.string()), ("county_fips_final", pa.string()), ("zip_code", pa.string()),
    ("latitude", pa.float64()), ("longitude", pa.float64()), ("price_per_sqft", pa.float64()),
    ("period", pa.string()), ("is_market_sale", pa.bool_()),
    *[(flag, pa.bool_()) for flag in EXCLUSION_FLAGS],
])
CLEAN_PROPERTIES = pa.schema([("id", pa.string()), ("flag_sqft_implausible", pa.bool_())])
CLEAN_MARKET = pa.schema([
    ("zip_code", pa.string()), ("kind", pa.string()), ("month", pa.date32()), ("bedrooms", pa.int32()),
    ("average", pa.float64()), ("flag_thin_cell", pa.bool_()),
])


def clean_table(con: duckdb.DuckDBPyConnection, table: str, schema: pa.Schema, rows: list[dict]) -> None:
    con.execute("CREATE SCHEMA IF NOT EXISTS clean")
    con.register("rows", pa.Table.from_pylist([{n: r.get(n) for n in schema.names} for r in rows], schema=schema))
    con.execute(f"CREATE TABLE clean.{table} AS SELECT * FROM rows")
    con.unregister("rows")


def sale(id_: str, **cols) -> dict:
    base = {"property_id": id_, "sale_date": date(2022, 6, 1), "sale_price": 400_000, "property_type": "Single Family",
            "county_fips_final": "51013", "zip_code": "22201", "price_per_sqft": 200.0, "period": "2020_2024",
            "is_market_sale": True, **{flag: False for flag in EXCLUSION_FLAGS}}
    return {**base, **cols}


@pytest.fixture
def eda_con(con):
    build_regions(con)
    insert(con, "zips", [{"zcta": "22201", "primary_county_fips": "51013"},
                         {"zcta": "24999", "primary_county_fips": "51001"}])
    clean_table(con, "sales", CLEAN_SALES, [
        sale("in"),
        sale("sqft_bad", price_per_sqft=50.0),
        sale("no_region", county_fips_final=None, sale_price=300_000),
        sale("not_market", is_market_sale=False, flag_nominal_price=True),
        sale("two_flags", is_market_sale=False, flag_nominal_price=True, flag_multi_parcel=True),
        sale("pre", sale_date=date(2019, 6, 1), period="pre_2020"),
        sale("unjudged", is_market_sale=False, flag_out_of_scope_type=True, flag_ppsf_outlier=None),
    ])
    clean_table(con, "properties", CLEAN_PROPERTIES, [
        {"id": "in", "flag_sqft_implausible": False}, {"id": "sqft_bad", "flag_sqft_implausible": True},
        {"id": "no_region", "flag_sqft_implausible": None},
    ])
    clean_table(con, "market_monthly", CLEAN_MARKET, [
        {"zip_code": "22201", "kind": "rental", "month": date(2020, 4, 1), "average": 2000.0, "flag_thin_cell": False},
        {"zip_code": "22201", "kind": "rental", "month": date(2024, 12, 1), "average": 2100.0, "flag_thin_cell": False},
        {"zip_code": "22201", "kind": "rental", "month": date(2021, 1, 1), "average": 1900.0, "flag_thin_cell": True},
        {"zip_code": "22201", "kind": "rental", "month": date(2021, 1, 1), "bedrooms": 2, "average": 1800.0,
         "flag_thin_cell": False},
        {"zip_code": "22201", "kind": "sale", "month": date(2024, 6, 1), "average": 500_000.0, "flag_thin_cell": False},
        {"zip_code": "22201", "kind": "rental", "month": date(2025, 1, 1), "average": 2200.0, "flag_thin_cell": False},
    ])
    return con


def test_market_sales_population(eda_con):
    # Out: not market sales, and a market sale before 2020.
    assert set(market_sales(eda_con).property_id) == {"in", "sqft_bad", "no_region"}


def test_market_sales_region_and_year(eda_con):
    row = market_sales(eda_con).set_index("property_id").loc["in"]
    assert (row.region, row.pdc_name, row.year) == (
        "Northern Virginia", "Northern Virginia Regional Commission", 2022)


def test_market_sales_keeps_unmatched_county(eda_con):  # Review Focus 1
    row = market_sales(eda_con).set_index("property_id").loc["no_region"]
    assert pd.isna(row.region) and row.log_price == pytest.approx(np.log(300_000))


def test_market_sales_ppsf_needs_plausible_sqft(eda_con):  # Review Focus 2
    df = market_sales(eda_con).set_index("property_id")
    assert np.isnan(df.loc["sqft_bad", "log_ppsf"]) and not np.isnan(df.loc["sqft_bad", "log_price"])
    assert df.loc["in", "log_ppsf"] == pytest.approx(np.log(200.0))
    # no properties-table verdict (NULL) is not a reason to drop price per sqft
    assert df.loc["no_region", "log_ppsf"] == pytest.approx(np.log(200.0))


def test_flag_removals_counts_only_flag(eda_con):
    t = flag_removals(eda_con).set_index("flag")
    assert list(t.index) == EXCLUSION_FLAGS
    # a sale with two TRUE flags counts in `flagged` for both, in `only_flag` for neither
    assert t.loc["flag_nominal_price", ["flagged", "only_flag"]].tolist() == [2, 1]
    assert t.loc["flag_multi_parcel", ["flagged", "only_flag"]].tolist() == [1, 0]
    # the pre-2020 sale isn't in the population; the unjudged one is
    assert t.loc["flag_ppsf_outlier", "not_judged"] == 1
    assert t.loc["flag_out_of_scope_type", ["flagged", "only_flag"]].tolist() == [1, 1]


def test_rent_points_window_and_cells(eda_con):  # Review Focus 5
    pts = rent_points(eda_con)
    # thin cell, bedroom split, sale row and a 2025 month are all excluded
    assert sorted(pts.month) == [pd.Timestamp("2020-04-01"), pd.Timestamp("2024-12-01")]
    assert pts.year.tolist() == [2020, 2024] and set(pts.region) == {"Northern Virginia"}
    assert pts.log_rent.tolist() == pytest.approx([np.log(2000), np.log(2100)])


def test_zip_coverage_includes_zips_without_sales(eda_con):
    cov = zip_coverage(eda_con, market_sales(eda_con)).set_index("zcta")
    assert cov.loc["24999", ["n_sales", "n_ppsf"]].tolist() == [0, 0]
    assert cov.loc["24999", "region"] == "Chesapeake Bay"
    assert cov.loc["22201", ["n_sales", "n_ppsf"]].tolist() == [3, 2]
    assert cov.loc["22201", "ppsf_share"] == pytest.approx(2 / 3)
