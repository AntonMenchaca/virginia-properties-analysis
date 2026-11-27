from datetime import date

import pytest

from src.build.clean.db import add_column, copy_base, init_clean
from src.build.clean.sales_basic import (
    add_date_flags, add_duplicate_sale, add_property_context, add_resale_flags, add_scope_and_price_flags,
)
from tests.factories import insert


def setup(con, properties: list[dict], sales: list[dict], duplicates: dict[str, str] | None = None) -> None:
    """Load main tables, copy them to clean, and mark `duplicates` ({duplicate_id: kept_id}) on clean.properties."""
    insert(con, "properties", properties)
    insert(con, "sales", sales)
    init_clean(con)
    copy_base(con, "properties")
    copy_base(con, "sales")
    duplicates = duplicates or {}
    rows = " UNION ALL ".join(
        f"SELECT '{p['id']}' AS id, {('TRUE' if p['id'] in duplicates else 'FALSE')} AS flag, "
        f"{repr(duplicates[p['id']]) if p['id'] in duplicates else 'NULL'} AS kept"
        for p in properties
    )
    add_column(con, "properties", "flag_duplicate_record", "BOOLEAN", f"SELECT id, flag AS value FROM ({rows})", ["id"])
    add_column(con, "properties", "duplicate_of", "VARCHAR", f"SELECT id, kept AS value FROM ({rows})", ["id"])
    # Stand-in for the county step, which normally adds this column before any sale step runs.
    con.execute("ALTER TABLE clean.properties ADD COLUMN county_fips_final VARCHAR")
    con.execute("UPDATE clean.properties SET county_fips_final = county_fips")


def by_sale(con, column: str) -> dict[tuple[str, date], object]:
    rows = con.execute(f"SELECT property_id, sale_date, {column} FROM clean.sales").fetchall()
    return {(p, d): v for p, d, v in rows}


def sale(pid: str, d: date, price: int | None = 300_000) -> dict:
    return {"property_id": pid, "sale_date": d, "sale_price": price}


def test_property_context_copied(con):
    setup(con, [{"id": "a", "property_type": "Condo", "county_fips": "51013", "zip_code": "22201",
                 "latitude": 38.9, "longitude": -77.1, "square_footage": 900}],
          [sale("a", date(2021, 5, 1))])
    add_property_context(con)
    row = con.execute(
        "SELECT property_type, county_fips_final, zip_code, latitude, longitude, square_footage FROM clean.sales"
    ).fetchone()
    assert row == ("Condo", "51013", "22201", 38.9, -77.1, 900)


def test_property_context_requires_county_step(con):
    insert(con, "properties", [{"id": "a"}])
    insert(con, "sales", [sale("a", date(2021, 5, 1))])
    init_clean(con)
    copy_base(con, "properties")
    copy_base(con, "sales")
    with pytest.raises(ValueError, match="county_fips_final"):
        add_property_context(con)


def test_scope(con):
    setup(con, [{"id": "land", "property_type": "Land"}, {"id": "none", "property_type": None},
                {"id": "condo", "property_type": "Condo"}, {"id": "mfh", "property_type": "Manufactured"}],
          [sale("land", date(2021, 1, 1)), sale("none", date(2021, 1, 1)),
           sale("condo", date(2021, 1, 1)), sale("mfh", date(2021, 1, 1))])
    add_property_context(con)
    add_scope_and_price_flags(con)
    out = {k[0]: v for k, v in by_sale(con, "flag_out_of_scope_type").items()}
    assert out == {"land": True, "none": True, "condo": False, "mfh": False}


def test_nominal_boundary(con):
    setup(con, [{"id": "a", "property_type": "Condo"}],
          [sale("a", date(2021, 1, 1), 100), sale("a", date(2022, 1, 1), 101), sale("a", date(2023, 1, 1), None)])
    add_property_context(con)
    add_scope_and_price_flags(con)
    nominal = {k[1].year: v for k, v in by_sale(con, "flag_nominal_price").items()}
    missing = {k[1].year: v for k, v in by_sale(con, "flag_missing_price").items()}
    assert nominal == {2021: True, 2022: False, 2023: None}
    assert missing == {2021: False, 2022: False, 2023: True}


def test_placeholder_dates(con):
    setup(con, [{"id": "a"}], [sale("a", date(1899, 12, 30)), sale("a", date(1800, 1, 1)), sale("a", date(1900, 1, 1))])
    add_date_flags(con)
    out = {k[1]: v for k, v in by_sale(con, "flag_placeholder_date").items()}
    assert out == {date(1899, 12, 30): True, date(1800, 1, 1): True, date(1900, 1, 1): False}


def test_period_edges(con):
    days = [date(2019, 12, 31), date(2020, 1, 1), date(2024, 12, 31), date(2025, 1, 1)]
    setup(con, [{"id": "a"}], [sale("a", d) for d in days])
    add_date_flags(con)
    out = {k[1]: v for k, v in by_sale(con, "period").items()}
    assert out == {days[0]: "pre_2020", days[1]: "2020_2024", days[2]: "2020_2024", days[3]: "post_2024"}


def test_next_day_pair_flags_earlier_only(con):
    setup(con, [{"id": "a"}], [sale("a", date(2021, 5, 1)), sale("a", date(2021, 5, 2))])
    add_resale_flags(con)
    same_day = {k[1]: v for k, v in by_sale(con, "flag_same_day_resale").items()}
    quick = {k[1]: v for k, v in by_sale(con, "flag_quick_resale").items()}
    assert same_day == {date(2021, 5, 1): True, date(2021, 5, 2): False}
    assert quick == {date(2021, 5, 1): False, date(2021, 5, 2): False}


def test_two_days_apart_is_quick_not_same_day(con):
    setup(con, [{"id": "a"}], [sale("a", date(2021, 5, 1)), sale("a", date(2021, 5, 3))])
    add_resale_flags(con)
    same_day = {k[1]: v for k, v in by_sale(con, "flag_same_day_resale").items()}
    quick = {k[1]: v for k, v in by_sale(con, "flag_quick_resale").items()}
    assert same_day == {date(2021, 5, 1): False, date(2021, 5, 3): False}
    assert quick == {date(2021, 5, 1): False, date(2021, 5, 3): True}


def test_quick_resale_flags_later_at_90_not_91(con):
    setup(con, [{"id": "a"}, {"id": "b"}], [
        sale("a", date(2021, 1, 1)), sale("a", date(2021, 4, 1)),  # 90 days
        sale("b", date(2021, 1, 1)), sale("b", date(2021, 4, 2)),  # 91 days
    ])
    add_resale_flags(con)
    out = by_sale(con, "flag_quick_resale")
    assert out[("a", date(2021, 4, 1))] is True
    assert out[("b", date(2021, 4, 2))] is False
    assert out[("a", date(2021, 1, 1))] is False


def test_resales_are_per_property(con):
    setup(con, [{"id": "a"}, {"id": "b"}], [sale("a", date(2021, 5, 1)), sale("b", date(2021, 5, 2))])
    add_resale_flags(con)
    assert set(by_sale(con, "flag_same_day_resale").values()) == {False}


def test_duplicate_sale_same_date_flagged(con):
    setup(con, [{"id": "kept"}, {"id": "twin"}],
          [sale("kept", date(2022, 3, 1)), sale("twin", date(2022, 3, 1))], duplicates={"twin": "kept"})
    add_duplicate_sale(con)
    assert by_sale(con, "flag_duplicate_sale")[("twin", date(2022, 3, 1))] is True


def test_duplicate_sale_other_date_not_flagged(con):
    setup(con, [{"id": "kept"}, {"id": "twin"}],
          [sale("kept", date(2022, 3, 1)), sale("twin", date(2022, 4, 1))], duplicates={"twin": "kept"})
    add_duplicate_sale(con)
    assert by_sale(con, "flag_duplicate_sale")[("twin", date(2022, 4, 1))] is False


def test_kept_twin_sale_not_flagged(con):
    setup(con, [{"id": "kept"}, {"id": "twin"}],
          [sale("kept", date(2022, 3, 1)), sale("twin", date(2022, 3, 1))], duplicates={"twin": "kept"})
    add_duplicate_sale(con)
    assert by_sale(con, "flag_duplicate_sale")[("kept", date(2022, 3, 1))] is False
