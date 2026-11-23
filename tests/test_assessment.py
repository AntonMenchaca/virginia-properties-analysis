import json
from datetime import date

import numpy as np

from src.build.clean.assessment import add_assessment_ratio_flag, pair_assessments
from src.build.clean.db import copy_base, init_clean
from src.build.clean.sales_basic import (
    add_date_flags, add_duplicate_sale, add_property_context, add_resale_flags, add_scope_and_price_flags,
)
from tests.factories import insert


def build(con, properties: list[dict], sales: list[dict], assessments: list[dict]) -> None:
    insert(con, "properties", properties)
    insert(con, "sales", sales)
    insert(con, "tax_assessments", assessments)
    init_clean(con)
    copy_base(con, "properties")
    copy_base(con, "sales")
    # Stand-ins for the property steps (Tasks 3-4) the sale steps depend on.
    for column, sql_type, value in [("county_fips_final", "VARCHAR", "county_fips"),
                                    ("flag_duplicate_record", "BOOLEAN", "FALSE"),
                                    ("duplicate_of", "VARCHAR", "NULL")]:
        con.execute(f"ALTER TABLE clean.properties ADD COLUMN {column} {sql_type}")
        con.execute(f"UPDATE clean.properties SET {column} = {value}")
    add_property_context(con)
    add_scope_and_price_flags(con)
    add_date_flags(con)
    add_resale_flags(con)
    add_duplicate_sale(con)
    pair_assessments(con)


def paired(con) -> dict[str, tuple]:
    rows = con.execute(
        "SELECT property_id, assessed_value_paired, assessment_offset, assessment_ratio FROM clean.sales"
    ).fetchall()
    return {r[0]: r[1:] for r in rows}


def one_sale(assessments: list[tuple[int, int]]):
    props = [{"id": "a", "property_type": "Single Family", "county_fips": "51001", "zip_code": "22201"}]
    sales = [{"property_id": "a", "sale_date": date(2022, 6, 1), "sale_price": 330_000}]
    tax = [{"property_id": "a", "year": y, "assessed_value": v} for y, v in assessments]
    return props, sales, tax


def test_pairs_same_year_first(con):
    build(con, *one_sale([(2021, 280_000), (2022, 300_000), (2023, 320_000)]))
    assert paired(con)["a"] == (300_000, 0, 1.1)


def test_pairs_prior_year_when_no_same_year(con):
    build(con, *one_sale([(2021, 280_000), (2023, 320_000)]))
    value, offset, _ = paired(con)["a"]
    assert (value, offset) == (280_000, -1)


def test_never_pairs_later_year(con):
    # A later assessment may already reflect this sale's price, which would make the ratio circular.
    build(con, *one_sale([(2023, 320_000)]))
    assert paired(con)["a"] == (None, None, None)


def test_zero_assessment_is_null(con):
    build(con, *one_sale([(2022, 0)]))
    assert paired(con)["a"] == (None, None, None)


def test_zero_same_year_falls_back_to_prior(con):
    build(con, *one_sale([(2021, 280_000), (2022, 0)]))
    assert paired(con)["a"][:2] == (280_000, -1)


def county_group(n: int, county: str, ratio: float = 1.1, start: int = 0, rng=None) -> tuple[list, list, list]:
    """n single-family sales in one county and year, each sold at about `ratio` x its assessment."""
    rng = rng or np.random.default_rng(7)
    props, sales, tax = [], [], []
    for i in range(start, start + n):
        pid = f"{county}-{i}"
        assessed = 200_000 + 1_000 * i
        r = ratio * float(np.exp(rng.normal(0, 0.05)))
        props.append({"id": pid, "property_type": "Single Family", "county_fips": county, "zip_code": f"2{i:04d}",
                      "year_built": 1990})
        # Distinct zips and prices, so no sale lands in a same date + price + zip group.
        sales.append({"property_id": pid, "sale_date": date(2022, 6, 1), "sale_price": int(assessed * r)})
        tax.append({"property_id": pid, "year": 2022, "assessed_value": assessed})
    return props, sales, tax


def flags(con) -> dict[str, bool | None]:
    return dict(con.execute("SELECT property_id, flag_assessment_ratio FROM clean.sales").fetchall())


def test_ratio_outlier_flagged(con):
    props, sales, tax = county_group(40, "51001")
    props.append({"id": "odd", "property_type": "Single Family", "county_fips": "51001", "zip_code": "29999",
                  "year_built": 1990})
    sales.append({"property_id": "odd", "sale_date": date(2022, 6, 1), "sale_price": 2_000_000})
    tax.append({"property_id": "odd", "year": 2022, "assessed_value": 200_000})  # ratio 10
    build(con, props, sales, tax)
    add_assessment_ratio_flag(con)
    out = flags(con)
    assert out["odd"] is True
    assert not any(v for k, v in out.items() if k != "odd")


def test_small_group_uses_state_fallback(con):
    big = county_group(40, "51001")
    small = county_group(5, "51003", start=100)
    props, sales, tax = (big[i] + small[i] for i in range(3))
    build(con, props, sales, tax)
    add_assessment_ratio_flag(con)
    groups = con.execute("""
        SELECT group_key, name, n, method FROM clean.rule_thresholds WHERE rule = 'flag_assessment_ratio'
    """).fetchall()
    small_rows = [g for g in groups if g[0].startswith("51003|")]
    assert small_rows and all("fallback" in g[3] for g in small_rows)
    assert all(v is False for v in flags(con).values())


def test_no_assessment_flag_null(con):
    props, sales, tax = county_group(40, "51001")
    props.append({"id": "none", "property_type": "Single Family", "county_fips": "51001", "zip_code": "29999",
                  "year_built": 1990})
    sales.append({"property_id": "none", "sale_date": date(2022, 6, 1), "sale_price": 300_000})
    build(con, props, sales, tax)
    add_assessment_ratio_flag(con)
    assert flags(con)["none"] is None


def test_grouped_sales_left_out_of_fences(con):
    # 40 normal sales plus 30 sales sharing one date + price + zip at ratio 5; if those entered the
    # fences, ratio 5 would look normal. Left out, they're far outside and get flagged.
    props, sales, tax = county_group(40, "51001")
    for i in range(30):
        pid = f"bundle-{i}"
        props.append({"id": pid, "property_type": "Single Family", "county_fips": "51001", "zip_code": "29998",
                      "year_built": 1990})
        sales.append({"property_id": pid, "sale_date": date(2022, 6, 1), "sale_price": 1_000_000})
        tax.append({"property_id": pid, "year": 2022, "assessed_value": 200_000})
    build(con, props, sales, tax)
    add_assessment_ratio_flag(con)
    out = flags(con)
    assert all(out[f"bundle-{i}"] is True for i in range(30))


def test_sensitivity_note_recorded(con):
    build(con, *county_group(40, "51001"))
    add_assessment_ratio_flag(con)
    note = con.execute(
        "SELECT value FROM clean.build_notes WHERE topic = 'flag_assessment_ratio_sensitivity'"
    ).fetchone()
    counts = json.loads(note[0])
    assert set(counts) == {"1.5", "3.0"} and counts["1.5"] >= counts["3.0"]


def one_sale_built(year_built: int, price: int):
    props = [{"id": "a", "property_type": "Single Family", "county_fips": "51001", "zip_code": "22201",
              "year_built": year_built}]
    sales = [{"property_id": "a", "sale_date": date(2022, 6, 1), "sale_price": price}]
    tax = [{"property_id": "a", "year": 2022, "assessed_value": 100_000}]
    return props, sales, tax


def with_group(single):
    group = county_group(40, "51001", start=100)
    return tuple(single[i] + group[i] for i in range(3))


def test_new_construction_not_judged(con):
    # A $500k house assessed at $100k: the assessment predates the house and values only the lot.
    build(con, *with_group(one_sale_built(2022, 500_000)))
    add_assessment_ratio_flag(con)
    row = con.execute("SELECT is_new_construction, flag_assessment_ratio FROM clean.sales WHERE property_id = 'a'").fetchone()
    assert row == (True, None)


def test_built_prior_year_counts_as_new(con):
    build(con, *with_group(one_sale_built(2021, 500_000)))
    add_assessment_ratio_flag(con)
    assert flags(con)["a"] is None


def test_older_house_still_judged(con):
    build(con, *with_group(one_sale_built(2020, 1_000_000)))
    add_assessment_ratio_flag(con)
    row = con.execute("SELECT is_new_construction, flag_assessment_ratio FROM clean.sales WHERE property_id = 'a'").fetchone()
    assert row == (False, True)


def test_unknown_year_built_not_judged(con):
    # Without a build year, an assessment made before the house existed can't be ruled out.
    build(con, *with_group(one_sale_built(None, 1_000_000)))
    add_assessment_ratio_flag(con)
    row = con.execute("SELECT is_new_construction, flag_assessment_ratio FROM clean.sales WHERE property_id = 'a'").fetchone()
    assert row == (None, None)


def test_unknown_year_built_left_out_of_fences(con):
    # Same setup as the new-construction fence test, but the 20 high sales have no build year.
    props, sales, tax = county_group(40, "51001")
    for i in range(20):
        pid = f"unknown-{i}"
        props.append({"id": pid, "property_type": "Single Family", "county_fips": "51001", "zip_code": f"3{i:04d}"})
        sales.append({"property_id": pid, "sale_date": date(2022, 6, 1), "sale_price": 160_000 + i})
        tax.append({"property_id": pid, "year": 2022, "assessed_value": 100_000})
    props.append({"id": "old", "property_type": "Single Family", "county_fips": "51001", "zip_code": "39999",
                  "year_built": 1990})
    sales.append({"property_id": "old", "sale_date": date(2022, 6, 1), "sale_price": 160_500})
    tax.append({"property_id": "old", "year": 2022, "assessed_value": 100_000})
    build(con, props, sales, tax)
    add_assessment_ratio_flag(con)
    assert flags(con)["old"] is True


def test_not_judged_reason(con):
    props = [
        {"id": "new", "property_type": "Single Family", "county_fips": "51001", "zip_code": "21001", "year_built": 2022},
        {"id": "unknown", "property_type": "Single Family", "county_fips": "51001", "zip_code": "21002"},
        {"id": "none", "property_type": "Single Family", "county_fips": "51001", "zip_code": "21003", "year_built": 1990},
        {"id": "judged", "property_type": "Single Family", "county_fips": "51001", "zip_code": "21004", "year_built": 1990},
    ]
    sales = [{"property_id": p["id"], "sale_date": date(2022, 6, 1), "sale_price": 300_000 + i} for i, p in enumerate(props)]
    tax = [{"property_id": pid, "year": 2022, "assessed_value": 250_000} for pid in ("new", "unknown", "judged")]
    group = county_group(40, "51001", start=100)
    build(con, props + group[0], sales + group[1], tax + group[2])
    add_assessment_ratio_flag(con)
    reasons = dict(con.execute(
        "SELECT property_id, assessment_ratio_not_judged FROM clean.sales WHERE property_id IN ('new', 'unknown', 'none', 'judged')"
    ).fetchall())
    assert reasons == {"new": "new_construction", "unknown": "unknown_year_built", "none": "no_assessment", "judged": None}


def test_new_construction_left_out_of_fences(con):
    # 20 new homes at 1.6x would push the upper fence past 1.6 if they counted. Left out, an older
    # house at 1.6x sits well above a group selling near 1.1x and is flagged.
    props, sales, tax = county_group(40, "51001")
    for i in range(20):
        pid = f"new-{i}"
        props.append({"id": pid, "property_type": "Single Family", "county_fips": "51001",
                      "zip_code": f"3{i:04d}", "year_built": 2022})
        sales.append({"property_id": pid, "sale_date": date(2022, 6, 1), "sale_price": 160_000 + i})
        tax.append({"property_id": pid, "year": 2022, "assessed_value": 100_000})
    props.append({"id": "old", "property_type": "Single Family", "county_fips": "51001", "zip_code": "39999",
                  "year_built": 1990})
    sales.append({"property_id": "old", "sale_date": date(2022, 6, 1), "sale_price": 160_500})
    tax.append({"property_id": "old", "year": 2022, "assessed_value": 100_000})
    build(con, props, sales, tax)
    add_assessment_ratio_flag(con)
    assert flags(con)["old"] is True


def test_no_fences_method_text(con):
    # 2017 has 5 sales statewide: no fences at any level, and the stored method says so rather than
    # naming a fallback that doesn't exist.
    props, sales, tax = county_group(40, "51001")
    for i in range(5):
        pid = f"old-{i}"
        props.append({"id": pid, "property_type": "Single Family", "county_fips": "51001", "zip_code": f"3{i:04d}",
                      "year_built": 1950})
        sales.append({"property_id": pid, "sale_date": date(2017, 6, 1), "sale_price": 200_000 + i})
        tax.append({"property_id": pid, "year": 2017, "assessed_value": 180_000})
    build(con, props, sales, tax)
    add_assessment_ratio_flag(con)
    methods = dict(con.execute("""
        SELECT group_key, any_value(method) FROM clean.rule_thresholds
        WHERE rule = 'flag_assessment_ratio' AND group_key IN ('51001|2017|0', 'state|2017|0') GROUP BY 1""").fetchall())
    assert len(methods) == 2 and all("no fences" in m for m in methods.values())
