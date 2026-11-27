from datetime import date

from src.build.clean.db import copy_base, init_clean
from src.build.clean.properties import add_duplicate_records, add_plausibility_flags
from tests.factories import insert


def dupes(con, properties: list[dict]) -> dict[str, tuple]:
    insert(con, "properties", properties)
    init_clean(con)
    copy_base(con, "properties")
    add_duplicate_records(con)
    rows = con.execute("SELECT id, flag_duplicate_record, duplicate_of FROM clean.properties").fetchall()
    return {r[0]: r[1:] for r in rows}


def flags(con, properties: list[dict], column: str) -> dict[str, bool | None]:
    insert(con, "properties", properties)
    insert(con, "zips", [{"zcta": "22201"}])
    init_clean(con)
    copy_base(con, "properties")
    add_plausibility_flags(con)
    return dict(con.execute(f"SELECT id, {column} FROM clean.properties").fetchall())


def prop(id_: str, address: str, zip_code: str, **attrs) -> dict:
    return {"id": id_, "formatted_address": address, "zip_code": zip_code,
            "latitude": 37.5, "longitude": -77.5, **attrs}


def test_city_variant_is_duplicate(spatial_con):
    out = dupes(spatial_con, [
        prop("b", "2806 Fake St, South, Chesterfield, VA 23834", "23834"),
        prop("a", "2806 Fake St, South Chesterfield, VA 23834", "23834"),
    ])
    assert sorted(v[0] for v in out.values()) == [False, True]


def test_lot_numbers_are_not_duplicates(spatial_con):
    out = dupes(spatial_con, [
        prop("a", "0 Fake Dr, Lot 43, Town, VA 24184", "24184"),
        prop("b", "0 Fake Dr, Lot 44, Town, VA 24184", "24184"),
    ])
    assert out == {"a": (False, None), "b": (False, None)}


def test_city_starting_with_unit_word_is_not_a_unit(spatial_con):
    # "Sterling" starts with "Ste" and "Floyd" with "Fl"; they're cities, so these are one house.
    out = dupes(spatial_con, [
        prop("a", "100 Fake Ct, Sterling, VA 20164", "20164"),
        prop("b", "100 Fake Ct, Dulles, VA 20164", "20164"),
    ])
    assert out["b"] == (True, "a")
    unit = spatial_con.execute("SELECT unit FROM clean.properties WHERE id = 'a'").fetchone()[0]
    assert unit == ""


def test_unit_later_in_segment_keeps_units_apart(spatial_con):
    # RentCast sometimes splits the street name, so the unit sits mid-segment: "7350 Route, 29 Unit T2".
    out = dupes(spatial_con, [
        prop("a", "10 Fake Route, 29 Unit T2, Falls Church, VA 22046", "22046"),
        prop("b", "10 Fake Route, 29 Unit 104, Falls Church, VA 22046", "22046"),
        prop("c", "20 Fake Inlet, Quay Apt F, Chesapeake, VA 23320", "23320"),
        prop("d", "20 Fake Inlet, Quay Apt D, Chesapeake, VA 23320", "23320"),
    ])
    assert all(v == (False, None) for v in out.values())


def test_unit_in_first_segment_keeps_units_apart(spatial_con):
    out = dupes(spatial_con, [
        prop("a", "30 Fake Lake Ave # A, Norfolk, VA 23518", "23518"),
        prop("b", "30 Fake Lake Ave # B, Norfolk, VA 23518", "23518"),
    ])
    assert out == {"a": (False, None), "b": (False, None)}


def test_same_street_different_zip_not_duplicates(spatial_con):
    out = dupes(spatial_con, [
        prop("a", "1 Main St, Town, VA 22201", "22201"),
        prop("b", "1 Main St, Other, VA 24184", "24184"),
    ])
    assert out == {"a": (False, None), "b": (False, None)}


def test_more_complete_record_is_kept(spatial_con):
    out = dupes(spatial_con, [
        prop("a", "5 Fake Rd, Ashburn, VA 20148", "20148"),
        prop("b", "5 Fake Rd, Brambleton, VA 20148", "20148", bedrooms=3, square_footage=2400),
    ])
    assert out == {"a": (True, "b"), "b": (False, None)}


def test_assessment_breaks_completeness_tie(spatial_con):
    insert(spatial_con, "tax_assessments", [{"property_id": "b", "year": 2023, "assessed_value": 300_000}])
    out = dupes(spatial_con, [
        prop("a", "5 Fake Rd, Ashburn, VA 20148", "20148"),
        prop("b", "5 Fake Rd, Brambleton, VA 20148", "20148"),
    ])
    assert out["a"] == (True, "b")


def test_listing_breaks_tie_after_assessment(spatial_con):
    insert(spatial_con, "listings_sale", [{"id": "b", "price": 400_000.0, "listed_date": date(2023, 1, 1)}])
    out = dupes(spatial_con, [
        prop("a", "5 Fake Rd, Ashburn, VA 20148", "20148"),
        prop("b", "5 Fake Rd, Brambleton, VA 20148", "20148"),
    ])
    assert out["a"] == (True, "b")


def test_duplicate_tie_keeps_smallest_id(spatial_con):
    out = dupes(spatial_con, [
        prop("b", "5 Fake Rd, Ashburn, VA 20148", "20148", bedrooms=3),
        prop("a", "5 Fake Rd, Brambleton, VA 20148", "20148", bedrooms=3),
    ])
    assert out == {"a": (False, None), "b": (True, "a")}


def test_duplicate_of_points_to_kept_id(spatial_con):
    out = dupes(spatial_con, [
        prop("a", "7 Fake Ln, Henrico, VA 23226", "23226", bedrooms=3, bathrooms=2.0),
        prop("b", "7 Fake Ln, Richmond, VA 23226", "23226"),
        prop("c", "7 Fake Ln, Tuckahoe, VA 23226", "23226"),
    ])
    assert out == {"a": (False, None), "b": (True, "a"), "c": (True, "a")}


def test_far_apart_duplicates_counted(spatial_con):
    dupes(spatial_con, [
        prop("a", "9 Fake Way, Town, VA 22201", "22201"),
        {**prop("b", "9 Fake Way, Other, VA 22201", "22201"), "latitude": 37.51},  # about 1.1 km north
    ])
    note = spatial_con.execute("SELECT value FROM clean.build_notes WHERE topic = 'duplicate_far_apart'").fetchone()
    assert int(note[0]) == 1


def test_sqft_bounds(con):
    out = flags(con, [
        {"id": "s199", "square_footage": 199}, {"id": "s200", "square_footage": 200},
        {"id": "s15000", "square_footage": 15000}, {"id": "s15001", "square_footage": 15001},
        {"id": "null", "square_footage": None},
    ], "flag_sqft_implausible")
    assert out == {"s199": True, "s200": False, "s15000": False, "s15001": True, "null": None}


def test_bedrooms_bound(con):
    # 11+ bedrooms is implausible only when the floor area can't hold them (under 100 sqft each);
    # a big house with many bedrooms is real, and 10 or fewer isn't judged on size at all.
    out = flags(con, [
        {"id": "b10_small", "bedrooms": 10, "square_footage": 500},
        {"id": "b11_cramped", "bedrooms": 11, "square_footage": 1_099},
        {"id": "b11_at_bound", "bedrooms": 11, "square_footage": 1_100},
        {"id": "estate", "bedrooms": 24, "square_footage": 32_214},
        {"id": "sqft_copied", "bedrooms": 482, "square_footage": 482},
        {"id": "b11_no_sqft", "bedrooms": 11, "square_footage": None},
        {"id": "b11_zero_sqft", "bedrooms": 11, "square_footage": 0},
        {"id": "studio", "bedrooms": 0, "property_type": "Condo"}, {"id": "null", "bedrooms": None},
    ], "flag_bedrooms_implausible")
    assert out == {"b10_small": False, "b11_cramped": True, "b11_at_bound": False, "estate": False,
                   "sqft_copied": True, "b11_no_sqft": None, "b11_zero_sqft": None, "studio": False, "null": None}


def test_year_built_bounds(con):
    out = flags(con, [
        {"id": "y2026", "year_built": 2026}, {"id": "y2027", "year_built": 2027},
        {"id": "y1607", "year_built": 1607}, {"id": "y1606", "year_built": 1606},
        {"id": "null", "year_built": None},
    ], "flag_year_built_implausible")
    assert out == {"y2026": False, "y2027": True, "y1607": False, "y1606": True, "null": None}


def test_zip_not_va(con):
    out = flags(con, [
        {"id": "va", "zip_code": "22201"}, {"id": "wv", "zip_code": "26205"}, {"id": "null", "zip_code": None},
    ], "flag_zip_not_va")
    assert out == {"va": False, "wv": True, "null": None}


def test_zip_not_va_ignores_null_zcta(con):
    # A NULL zcta in the reference list must not turn every comparison into NULL (NOT IN would).
    insert(con, "zips", [{"zcta": None}])
    out = flags(con, [{"id": "va", "zip_code": "22201"}, {"id": "wv", "zip_code": "26205"}], "flag_zip_not_va")
    assert out == {"va": False, "wv": True}
