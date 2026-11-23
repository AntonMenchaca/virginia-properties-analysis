from datetime import date

import pytest

from src.build.clean.db import add_column, copy_base, init_clean, table_checksums
from tests.factories import insert


def sales_rows():
    return [
        {"property_id": "p1", "sale_date": date(2021, 1, 1), "sale_price": 100_000},
        {"property_id": "p2", "sale_date": date(2022, 6, 1), "sale_price": 200_000},
    ]


def test_copy_base_keeps_rows(con):
    insert(con, "sales", sales_rows())
    init_clean(con)
    copy_base(con, "sales")
    assert con.execute("SELECT count(*) FROM clean.sales").fetchone()[0] == 2
    assert con.execute("SELECT count(*) FROM main.sales").fetchone()[0] == 2


def test_add_column_joins_on_keys(con):
    insert(con, "sales", sales_rows())
    init_clean(con)
    copy_base(con, "sales")
    add_column(con, "sales", "flag_x", "BOOLEAN",
               "SELECT 'p1' AS property_id, DATE '2021-01-01' AS sale_date, TRUE AS value",
               ["property_id", "sale_date"])
    rows = dict(con.execute("SELECT property_id, flag_x FROM clean.sales").fetchall())
    assert rows == {"p1": True, "p2": None}


def test_add_column_matches_null_keys(con):
    insert(con, "market_monthly", [
        {"zip_code": "22201", "kind": "rental", "month": date(2021, 1, 1), "bedrooms": None},
        {"zip_code": "22201", "kind": "rental", "month": date(2021, 1, 1), "bedrooms": 2},
    ])
    init_clean(con)
    copy_base(con, "market_monthly")
    add_column(con, "market_monthly", "flag_x", "BOOLEAN",
               "SELECT zip_code, kind, month, bedrooms, bedrooms IS NULL AS value FROM main.market_monthly",
               ["zip_code", "kind", "month", "bedrooms"])
    rows = dict(con.execute("SELECT bedrooms, flag_x FROM clean.market_monthly").fetchall())
    assert rows == {None: True, 2: False}


def test_add_column_rejects_duplicate_keys(con):
    insert(con, "sales", sales_rows())
    init_clean(con)
    copy_base(con, "sales")
    dupes = ("SELECT 'p1' AS property_id, DATE '2021-01-01' AS sale_date, TRUE AS value "
             "UNION ALL SELECT 'p1', DATE '2021-01-01', FALSE")
    with pytest.raises(ValueError, match="duplicate"):
        add_column(con, "sales", "flag_x", "BOOLEAN", dupes, ["property_id", "sale_date"])


def test_init_clean_drops_previous_schema(con):
    insert(con, "sales", sales_rows())
    init_clean(con)
    copy_base(con, "sales")
    add_column(con, "sales", "flag_x", "BOOLEAN",
               "SELECT property_id, sale_date, TRUE AS value FROM main.sales", ["property_id", "sale_date"])
    init_clean(con)
    copy_base(con, "sales")
    columns = [r[0] for r in con.execute("DESCRIBE clean.sales").fetchall()]
    assert "flag_x" not in columns


def test_checksums_detect_change(con):
    insert(con, "sales", sales_rows())
    before = table_checksums(con)
    con.execute("UPDATE main.sales SET sale_price = 1 WHERE property_id = 'p1'")
    after = table_checksums(con)
    assert before["sales"][0] == after["sales"][0] == 2
    assert before["sales"][1] != after["sales"][1]


def test_checksums_cover_every_main_table(con):
    # Not only the tables the clean build copies: reference tables like zips are read too.
    insert(con, "zips", [{"zcta": "22201"}])
    before = table_checksums(con)
    con.execute("UPDATE main.zips SET zcta = '22202'")
    assert "zips" in before and before["zips"] != table_checksums(con)["zips"]
