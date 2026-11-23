import json
from datetime import date, timedelta

import numpy as np

from src.build.clean.assessment import pair_assessments
from src.build.clean.attr_trust import add_attr_trust, add_improvements_growth, add_listing_evidence
from src.build.clean.db import copy_base, init_clean
from src.build.clean.sales_basic import (
    add_date_flags, add_duplicate_sale, add_property_context, add_resale_flags, add_scope_and_price_flags,
)
from tests.factories import insert

SALE_DAY = date(2022, 6, 1)


class Scenario:
    """Made-up homes sold in 2022, with assessments in 2022 and 2024, plus a background of 40 homes.

    The background gives the growth fences something to be computed from: 40 older homes in county
    51001 whose improvements value grew about 5% between the 2022 and 2024 assessments.
    """

    def __init__(self):
        self.props, self.sales, self.tax, self.listings = [], [], [], []
        rng = np.random.default_rng(5)
        for i in range(40):
            self.add(f"bg-{i}", growth=float(np.exp(rng.normal(np.log(1.05), 0.03))))

    def add(self, pid, *, bedrooms=3, year_built=1990, growth=None, listing=None, county="51001", sqft=1_800,
            years=(2022, 2024)):
        """growth: ratio of the improvements value in years[1] to years[0] (None: no assessments).
        listing: dict of listing fields (bedrooms, year_built, square_footage, days_before)."""
        self.props.append({"id": pid, "property_type": "Single Family", "county_fips": county,
                           "zip_code": f"2{len(self.props):04d}", "bedrooms": bedrooms, "year_built": year_built,
                           "square_footage": sqft})
        self.sales.append({"property_id": pid, "sale_date": SALE_DAY, "sale_price": 300_000 + len(self.sales)})
        if growth is not None:
            self.tax += [{"property_id": pid, "year": years[0], "assessed_value": 300_000, "land_value": 100_000,
                          "improvements_value": 200_000},
                         {"property_id": pid, "year": years[1], "assessed_value": int(100_000 + 200_000 * growth),
                          "land_value": 100_000, "improvements_value": int(200_000 * growth)}]
        if listing is not None:
            listing = dict(listing)
            days = listing.pop("days_before", 40)
            self.listings.append({"id": pid, "price": 300_000.0, "listed_date": SALE_DAY - timedelta(days=days),
                                  "bedrooms": bedrooms, "year_built": year_built, "square_footage": sqft, **listing})

    def build(self, con):
        insert(con, "properties", self.props)
        insert(con, "sales", self.sales)
        insert(con, "tax_assessments", self.tax)
        insert(con, "listings_sale", self.listings)
        init_clean(con)
        copy_base(con, "properties")
        copy_base(con, "sales")
        # Stand-ins for the property steps: county from coordinates, duplicate records.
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
        add_listing_evidence(con)
        add_improvements_growth(con)
        add_attr_trust(con)


def trust(con, pid: str) -> str:
    return con.execute("SELECT attr_trust FROM clean.sales WHERE property_id = ?", [pid]).fetchall()[0][0]


def column(con, pid: str, name: str):
    return con.execute(f"SELECT {name} FROM clean.sales WHERE property_id = ?", [pid]).fetchall()[0][0]


def test_built_after_sale_contradicted(con):
    s = Scenario()
    s.add("rebuilt", year_built=2023)
    s.build(con)
    assert trust(con, "rebuilt") == "contradicted"


def test_bedroom_mismatch_contradicted(con):
    # Listed with 3 bedrooms just before the sale; the record now says 5.
    s = Scenario()
    s.add("added-rooms", bedrooms=5, listing={"bedrooms": 3})
    s.build(con)
    assert column(con, "added-rooms", "listing_bedrooms_match") is False
    assert column(con, "added-rooms", "listing_bedrooms_gap") == -2
    assert trust(con, "added-rooms") == "contradicted"


def test_one_bedroom_gap_set_aside(con):
    # One bedroom apart either way is how listings and county records count rooms differently, not a
    # change: no contradiction, and the matching year built still confirms.
    s = Scenario()
    s.add("den-counted", bedrooms=3, listing={"bedrooms": 4})
    s.add("one-fewer", bedrooms=4, listing={"bedrooms": 3})
    s.build(con)
    assert column(con, "den-counted", "listing_bedrooms_gap") == 1
    assert column(con, "one-fewer", "listing_bedrooms_gap") == -1
    assert trust(con, "den-counted") == "confirmed"
    assert trust(con, "one-fewer") == "confirmed"


def test_one_bedroom_gap_alone_confirms_nothing(con):
    # The bedroom comparison is set aside and there's no year built to compare: no evidence either way.
    s = Scenario()
    s.add("gap-only", bedrooms=3, listing={"bedrooms": 4, "year_built": None})
    s.build(con)
    assert trust(con, "gap-only") == "no_contrary_evidence"


def test_bedroom_gap_note_recorded(con):
    s = Scenario()
    s.add("den-counted", bedrooms=3, listing={"bedrooms": 4})
    s.add("added-rooms", bedrooms=5, listing={"bedrooms": 3})
    s.build(con)
    note = con.execute("SELECT value FROM clean.build_notes WHERE topic = 'listing_bedrooms_gap'").fetchall()
    gaps = json.loads(note[0][0])
    assert gaps["by_gap"] == {"-2": 1, "1": 1}
    assert gaps["by_sale_year"]["2022"] == {"sales": 2, "gap_plus_1": 1, "gap_minus_1": 0}


def test_listing_match_confirmed(con):
    s = Scenario()
    s.add("as-listed", listing={})
    s.build(con)
    assert column(con, "as-listed", "listing_bedrooms_match") is True
    assert column(con, "as-listed", "listing_year_built_match") is True
    assert trust(con, "as-listed") == "confirmed"


def test_sqft_mismatch_ignored(con):
    # Listing and county square footage measure different things; a mismatch says nothing.
    s = Scenario()
    s.add("sqft-differs", sqft=1_800, listing={"square_footage": 2_600})
    s.build(con)
    assert trust(con, "sqft-differs") == "confirmed"


def test_listing_outside_window_ignored(con):
    # Listed 400 days before the sale: not this sale's listing, so it's no evidence either way.
    s = Scenario()
    s.add("old-listing", bedrooms=5, listing={"bedrooms": 3, "days_before": 400})
    s.build(con)
    assert column(con, "old-listing", "listing_bedrooms_match") is None
    assert trust(con, "old-listing") == "no_contrary_evidence"


def test_growth_jump_contradicted(con):
    # Improvements value up 300% (4x) between the 2022 and 2024 assessments; the county grew ~5%.
    s = Scenario()
    s.add("addition", growth=4.0)
    s.build(con)
    assert column(con, "addition", "impr_growth_flag") is True
    assert trust(con, "addition") == "contradicted"


def test_growth_normal_confirmed(con):
    s = Scenario()
    s.add("steady", growth=1.06)
    s.build(con)
    assert (column(con, "steady", "impr_before_year"), column(con, "steady", "impr_after_year")) == (2022, 2024)
    assert np.isclose(column(con, "steady", "impr_growth_log"), np.log(1.06), atol=1e-4)
    assert column(con, "steady", "impr_growth_flag") is False
    assert trust(con, "steady") == "confirmed"


def test_contradiction_beats_confirmation(con):
    s = Scenario()
    s.add("both", growth=4.0, listing={})
    s.build(con)
    assert column(con, "both", "listing_bedrooms_match") is True
    assert trust(con, "both") == "contradicted"


def test_no_evidence_level(con):
    s = Scenario()
    s.add("unknown")
    s.build(con)
    assert trust(con, "unknown") == "no_contrary_evidence"


def test_new_construction_growth_not_judged(con):
    # Built the year before the sale: the 2022 assessment may value a half-built house, so a jump
    # to 2024 is no sign of a change after the sale. Not judged, and not contradicted.
    s = Scenario()
    s.add("new-build", year_built=2021, growth=4.0)
    s.build(con)
    assert column(con, "new-build", "impr_growth_flag") is None
    assert trust(con, "new-build") == "no_contrary_evidence"


def test_growth_sensitivity_note_recorded(con):
    s = Scenario()
    s.add("addition", growth=4.0)
    s.build(con)
    note = con.execute("SELECT value FROM clean.build_notes WHERE topic = 'impr_growth_flag_sensitivity'").fetchall()
    counts = json.loads(note[0][0])
    assert set(counts) == {"1.5", "3.0"} and counts["1.5"] >= counts["3.0"] == 1


def growth_method(con, key: str) -> str:
    return con.execute("SELECT any_value(method) FROM clean.rule_thresholds WHERE rule = 'impr_growth_flag' AND group_key = ?",
                       [key]).fetchall()[0][0]


def test_small_county_uses_statewide_year_pair(con):
    # Five sales in another county: too few for its own fences, so it takes the statewide 2022->2024
    # fences (set by the 40 background homes), which still catch a 4x jump.
    s = Scenario()
    for i in range(4):
        s.add(f"small-{i}", county="51003", growth=1.05)
    s.add("small-jump", county="51003", growth=4.0)
    s.build(con)
    assert "fallback" in growth_method(con, "51003|2022|2024")
    assert column(con, "small-jump", "impr_growth_flag") is True
    assert column(con, "small-0", "impr_growth_flag") is False


def test_year_pair_too_small_not_judged(con):
    # The only sale assessed 2021 -> 2023: fewer than 30 statewide, so there are no fences at all.
    s = Scenario()
    s.add("lonely", growth=4.0, years=(2021, 2023))
    s.build(con)
    assert column(con, "lonely", "impr_growth_flag") is None
    assert trust(con, "lonely") == "no_contrary_evidence"
    assert "no fences" in growth_method(con, "51001|2021|2023")
