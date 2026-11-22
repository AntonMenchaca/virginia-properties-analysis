import json
from datetime import date

import numpy as np

from src.build.clean.db import copy_base, init_clean
from src.build.clean.ppsf import add_ppsf_outlier
from src.build.clean.properties import add_plausibility_flags
from src.build.clean.sales_basic import (
    add_date_flags, add_duplicate_sale, add_property_context, add_resale_flags, add_scope_and_price_flags,
)
from tests.factories import insert

SALE_DAY = date(2022, 6, 1)


def build(con, properties: list[dict], sales: list[dict], multi_parcel: set[str] = frozenset()) -> None:
    insert(con, "properties", properties)
    insert(con, "sales", sales)
    init_clean(con)
    copy_base(con, "properties")
    copy_base(con, "sales")
    # Stand-ins for the steps before this one: county from coordinates, duplicate records, multi-parcel.
    for column, sql_type, value in [("county_fips_final", "VARCHAR", "county_fips"),
                                    ("flag_duplicate_record", "BOOLEAN", "FALSE"),
                                    ("duplicate_of", "VARCHAR", "NULL")]:
        con.execute(f"ALTER TABLE clean.properties ADD COLUMN {column} {sql_type}")
        con.execute(f"UPDATE clean.properties SET {column} = {value}")
    add_plausibility_flags(con)
    add_property_context(con)
    add_scope_and_price_flags(con)
    add_date_flags(con)
    add_resale_flags(con)
    add_duplicate_sale(con)
    con.execute("ALTER TABLE clean.sales ADD COLUMN flag_multi_parcel BOOLEAN")
    con.execute("UPDATE clean.sales SET flag_multi_parcel = list_contains(?, property_id)", [sorted(multi_parcel)])
    add_ppsf_outlier(con)


def county_group(n: int, county: str, ppsf: float = 200, start: int = 0, rng=None) -> tuple[list, list]:
    """n single-family 2,000 sqft sales in one county and year, each near `ppsf` dollars per sqft."""
    rng = rng or np.random.default_rng(11)
    props, sales = [], []
    for i in range(start, start + n):
        pid = f"{county}-{i}"
        props.append({"id": pid, "property_type": "Single Family", "county_fips": county, "zip_code": f"2{i:04d}",
                      "square_footage": 2_000})
        sales.append({"property_id": pid, "sale_date": SALE_DAY,
                      "sale_price": int(2_000 * ppsf * float(np.exp(rng.normal(0, 0.1))))})
    return props, sales


def add_sale(props, sales, pid, price, sqft=2_000, county="51001"):
    props.append({"id": pid, "property_type": "Single Family", "county_fips": county, "zip_code": "29999",
                  "square_footage": sqft})
    sales.append({"property_id": pid, "sale_date": SALE_DAY, "sale_price": price})


def flags(con) -> dict[str, bool | None]:
    return dict(con.execute("SELECT property_id, flag_ppsf_outlier FROM clean.sales").fetchall())


def test_ppsf_outlier_flagged(con):
    props, sales = county_group(40, "51001")
    add_sale(props, sales, "odd", 10_000_000)  # $5,000 / sqft
    build(con, props, sales)
    out = flags(con)
    assert out["odd"] is True
    assert not any(v for pid, v in out.items() if pid != "odd")


def test_zero_sqft_is_null(con):
    props, sales = county_group(40, "51001")
    add_sale(props, sales, "zero", 400_000, sqft=0)
    add_sale(props, sales, "missing", 400_000, sqft=None)
    build(con, props, sales)
    rows = dict(con.execute(
        "SELECT property_id, (price_per_sqft, flag_ppsf_outlier) FROM clean.sales WHERE property_id IN ('zero', 'missing')"
    ).fetchall())
    assert rows == {"zero": (None, None), "missing": (None, None)}


def test_ppsf_small_group_fallback(con):
    big = county_group(40, "51001")
    small = county_group(5, "51003", start=100)
    build(con, big[0] + small[0], big[1] + small[1])
    rows = con.execute("""
        SELECT group_key, method FROM clean.rule_thresholds WHERE rule = 'flag_ppsf_outlier'
    """).fetchall()
    small_rows = [r for r in rows if r[0].startswith("51003|")]
    assert small_rows and all("fallback" in r[1] for r in small_rows)
    assert all(v is False for v in flags(con).values())


def test_multi_parcel_rows_excluded_from_fences(con):
    # 40 normal sales plus 30 multi-parcel rows each carrying a $2M deed price ($1,000 / sqft). In the
    # fences, they would make $1,000 / sqft look normal; left out, a single sale at that level is flagged.
    props, sales = county_group(40, "51001")
    bundle = {f"bundle-{i}" for i in range(30)}
    for i, pid in enumerate(sorted(bundle)):
        props.append({"id": pid, "property_type": "Single Family", "county_fips": "51001", "zip_code": "29998",
                      "square_footage": 2_000})
        sales.append({"property_id": pid, "sale_date": SALE_DAY, "sale_price": 2_000_000})
    add_sale(props, sales, "odd", 2_000_000)
    build(con, props, sales, multi_parcel=bundle)
    out = flags(con)
    assert out["odd"] is True
    # A multi-parcel row's price is the whole deed's, so its price per sqft isn't judged.
    assert all(out[pid] is None for pid in bundle)


def test_implausible_sqft_not_judged(con):
    # 150 sqft is below the plausibility floor: the value is stored but not judged.
    props, sales = county_group(40, "51001")
    add_sale(props, sales, "tiny", 400_000, sqft=150)
    build(con, props, sales)
    ppsf, flagged = con.execute(
        "SELECT price_per_sqft, flag_ppsf_outlier FROM clean.sales WHERE property_id = 'tiny'").fetchall()[0]
    assert np.isclose(ppsf, 400_000 / 150) and flagged is None


def test_nominal_price_not_judged(con):
    props, sales = county_group(40, "51001")
    add_sale(props, sales, "gift", 1)
    build(con, props, sales)
    assert flags(con)["gift"] is None


def test_ppsf_sensitivity_note_recorded(con):
    props, sales = county_group(40, "51001")
    add_sale(props, sales, "odd", 10_000_000)
    build(con, props, sales)
    note = con.execute("SELECT value FROM clean.build_notes WHERE topic = 'flag_ppsf_outlier_sensitivity'").fetchall()
    counts = json.loads(note[0][0])
    assert set(counts) == {"1.5", "3.0"} and counts["1.5"] >= counts["3.0"] == 1


def test_too_few_sales_statewide_not_judged(con):
    # One Townhouse sale in 1975: its county group and its statewide type x year group both have fewer
    # than 30 sales, so there's nothing to say what's normal; it gets NULL, not fences pooled from
    # other types and years.
    props, sales = county_group(40, "51001")
    props.append({"id": "old", "property_type": "Townhouse", "county_fips": "51001", "zip_code": "29997",
                  "square_footage": 2_000})
    sales.append({"property_id": "old", "sale_date": date(1975, 6, 1), "sale_price": 20_000_000})
    build(con, props, sales)
    assert flags(con)["old"] is None
    # The stored thresholds say why there are none, rather than naming a fallback that doesn't exist.
    methods = dict(con.execute("""
        SELECT group_key, any_value(method) FROM clean.rule_thresholds
        WHERE rule = 'flag_ppsf_outlier' AND group_key IN ('51001|Townhouse|1975', 'state|Townhouse|1975')
        GROUP BY group_key""").fetchall())
    assert all("no fences" in m for m in methods.values()) and len(methods) == 2
