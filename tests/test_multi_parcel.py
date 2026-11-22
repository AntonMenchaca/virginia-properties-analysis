import json
from datetime import date, timedelta

import numpy as np

from src.build.clean.assessment import add_assessment_ratio_flag, pair_assessments
from src.build.clean.db import copy_base, init_clean
from src.build.clean.multi_parcel import (
    add_groups, add_multi_parcel_flag, add_price_to_sum_of_assessments, add_separate_sale_evidence,
    baseline_pair_distances,
)
from src.build.clean.sales_basic import (
    add_date_flags, add_duplicate_sale, add_property_context, add_resale_flags, add_scope_and_price_flags,
)
from src.build.clean.thresholds import IQR_K, iqr_fences
from tests.factories import insert

SALE_DAY = date(2022, 6, 1)
LAT, LON = 37.5, -77.5
M_PER_DEG_LAT = 111_195  # meters per degree of latitude on the sphere ST_Distance_Sphere uses
D, K = 200.0, 10


def north(meters: float) -> float:
    return LAT + meters / M_PER_DEG_LAT


class Scenario:
    """Made-up properties, sales, assessments and listings, plus a background of 40 ordinary sales.

    The background gives the assessment-ratio and sale-to-list fences something to be computed from:
    each background sale has its own zip and price (never grouped), sells near 1.1x its assessment,
    and near its list price.
    """

    def __init__(self):
        self.props, self.sales, self.tax, self.listings = [], [], [], []
        rng = np.random.default_rng(3)
        for i in range(40):
            pid = f"bg-{i}"
            assessed = 300_000 + 1_000 * i
            price = int(assessed * 1.1 * float(np.exp(rng.normal(0, 0.03))))
            self.add(pid, price, zip_code=f"2{i:04d}", lat=LAT + 0.05 + 0.001 * i, assessed=assessed,
                     list_price=price * float(np.exp(rng.normal(0, 0.02))))

    def add(self, pid, price, *, zip_code="23860", lat=LAT, lon=LON, assessed=None, list_price=None,
            year_built=1990, day=SALE_DAY, property_type="Single Family"):
        self.props.append({"id": pid, "property_type": property_type, "county_fips": "51001", "zip_code": zip_code,
                           "latitude": lat, "longitude": lon, "year_built": year_built})
        self.sales.append({"property_id": pid, "sale_date": day, "sale_price": price})
        if assessed is not None:
            self.tax.append({"property_id": pid, "year": day.year, "assessed_value": assessed})
        if list_price is not None:
            self.listings.append({"id": pid, "price": float(list_price), "listed_date": day - timedelta(days=40)})

    def build(self, con, duplicates: dict[str, str] | None = None) -> None:
        insert(con, "properties", self.props)
        insert(con, "sales", self.sales)
        insert(con, "tax_assessments", self.tax)
        insert(con, "listings_sale", self.listings)
        init_clean(con)
        copy_base(con, "properties")
        copy_base(con, "sales")
        duplicates = duplicates or {}
        con.execute("ALTER TABLE clean.properties ADD COLUMN county_fips_final VARCHAR")
        con.execute("UPDATE clean.properties SET county_fips_final = county_fips")
        con.execute("ALTER TABLE clean.properties ADD COLUMN flag_duplicate_record BOOLEAN")
        con.execute("ALTER TABLE clean.properties ADD COLUMN duplicate_of VARCHAR")
        con.execute("UPDATE clean.properties SET flag_duplicate_record = FALSE")
        for dup, kept in duplicates.items():
            con.execute("UPDATE clean.properties SET flag_duplicate_record = TRUE, duplicate_of = ? WHERE id = ?", [kept, dup])
        add_property_context(con)
        add_scope_and_price_flags(con)
        add_date_flags(con)
        add_resale_flags(con)
        add_duplicate_sale(con)
        pair_assessments(con)
        add_assessment_ratio_flag(con)
        add_groups(con)
        add_separate_sale_evidence(con)
        add_price_to_sum_of_assessments(con)
        add_multi_parcel_flag(con, D, K)


def flag(con) -> dict[str, bool | None]:
    return dict(con.execute("SELECT property_id, flag_multi_parcel FROM clean.sales").fetchall())


def test_bundled_deed_flagged(spatial_con):
    # A house and the lot next door, 40 m apart, on one $600k deed: each row carries the full price,
    # 2x each parcel's own assessment, and neither was listed on its own.
    s = Scenario()
    s.add("house", 600_000, assessed=300_000)
    s.add("lot", 600_000, lat=north(40), assessed=300_000)
    s.build(spatial_con)
    out = flag(spatial_con)
    assert out["house"] is True and out["lot"] is True


def test_portfolio_flagged_regardless_of_distance(spatial_con):
    # 14 parcels about 220 m apart in a line (2.9 km end to end): not "close", but 14 >= k.
    s = Scenario()
    for i in range(14):
        s.add(f"lot-{i}", 6_000_000, lat=north(220 * i))
    s.build(spatial_con)
    out = flag(spatial_con)
    assert all(out[f"lot-{i}"] is True for i in range(14))


def test_coincidence_not_flagged(spatial_con):
    # Two similar houses 3.6 km apart, each listed on its own and sold at its list price.
    s = Scenario()
    s.add("a", 475_000, assessed=430_000, list_price=475_000)
    s.add("b", 475_000, lat=north(3_600), assessed=432_000, list_price=475_000)
    s.build(spatial_con)
    out = flag(spatial_con)
    assert out["a"] is False and out["b"] is False


def test_builder_conflict_not_flagged(spatial_con):
    # Two new-build units 6 m apart, same day and price, but each had its own listing at that price and
    # sold at a normal ratio to its own assessment: separate market sales.
    s = Scenario()
    s.add("unit-103", 292_000, assessed=265_000, list_price=292_000)
    s.add("unit-104", 292_000, lat=north(6), assessed=266_000, list_price=292_000)
    s.build(spatial_con)
    out = flag(spatial_con)
    assert out["unit-103"] is False and out["unit-104"] is False


def test_conflict_partial_evidence_flagged(spatial_con):
    # Same as the builder case, but only one unit has evidence; the group stays flagged.
    s = Scenario()
    s.add("unit-103", 292_000, assessed=265_000, list_price=292_000)
    s.add("unit-104", 292_000, lat=north(6))
    s.build(spatial_con)
    out = flag(spatial_con)
    assert out["unit-103"] is True and out["unit-104"] is True


def test_duplicate_sales_excluded_from_groups(spatial_con):
    s = Scenario()
    s.add("kept", 500_000)
    s.add("twin", 500_000)
    s.build(spatial_con, duplicates={"twin": "kept"})
    out = flag(spatial_con)
    size = dict(spatial_con.execute("SELECT property_id, multi_parcel_group_size FROM clean.sales").fetchall())
    assert size["kept"] == 1 and out["kept"] is False
    assert size["twin"] is None and out["twin"] is None


def test_member_without_coords_is_not_close(spatial_con):
    s = Scenario()
    s.add("a", 500_000)
    s.add("b", 500_000, lat=None, lon=None)
    s.build(spatial_con)
    nn = spatial_con.execute("SELECT multi_parcel_max_nn_distance_m FROM clean.sales WHERE property_id = 'a'").fetchone()[0]
    out = flag(spatial_con)
    assert nn is None and out["a"] is False and out["b"] is False


def test_price_to_sum_of_assessments(spatial_con):
    s = Scenario()
    s.add("house", 600_000, assessed=400_000)
    s.add("lot", 600_000, lat=north(40), assessed=200_000)
    s.add("solo", 333_000, zip_code="29999", assessed=300_000)
    s.build(spatial_con)
    out = dict(spatial_con.execute("SELECT property_id, price_to_sum_of_assessments FROM clean.sales").fetchall())
    assert out["house"] == out["lot"] == 1.0
    assert out["solo"] is None  # not in a group


def test_price_to_sum_null_when_a_member_has_no_assessment(spatial_con):
    s = Scenario()
    s.add("house", 600_000, assessed=400_000)
    s.add("lot", 600_000, lat=north(40))
    s.build(spatial_con)
    out = dict(spatial_con.execute("SELECT property_id, price_to_sum_of_assessments FROM clean.sales").fetchall())
    assert out["house"] is None and out["lot"] is None


def test_ungrouped_sale_not_flagged_and_outside_population_null(spatial_con):
    s = Scenario()
    s.add("normal", 410_000, zip_code="29998")
    s.add("nominal", 1, zip_code="29997")
    s.build(spatial_con)
    out = flag(spatial_con)
    assert out["normal"] is False and out["nominal"] is None


def test_baseline_sampling_is_deterministic(spatial_con):
    s = Scenario()
    # Ungrouped sales sharing zips and dates at different prices: what the baseline pairs up.
    for i in range(30):
        day = SALE_DAY + timedelta(days=i % 3)
        s.add(f"x-{i}", 300_000 + i, zip_code=f"3000{i % 2}", lat=north(100 * i), day=day)
    s.build(spatial_con)
    first = baseline_pair_distances(spatial_con, n=10)
    second = baseline_pair_distances(spatial_con, n=10)
    assert len(first) == 6  # one pair per zip x date cell: 2 zips x 3 days
    assert np.array_equal(first, second)
    assert np.all(first > 0)


def test_derive_distance_cutoff_separates_close_pairs(spatial_con):
    from src.build.clean.multi_parcel import derive_distance_cutoff

    s = Scenario()
    rng = np.random.default_rng(5)
    # 60 bundled pairs about 20 m apart, each in its own zip; 60 zips x 2 ungrouped sales spread 1-10 km apart.
    for i in range(60):
        base = north(20_000 * (i % 10))
        s.add(f"b{i}a", 500_000 + i, zip_code=f"4{i:04d}", lat=base)
        s.add(f"b{i}b", 500_000 + i, zip_code=f"4{i:04d}", lat=base + 20 / M_PER_DEG_LAT)
        s.add(f"r{i}a", 300_000 + i, zip_code=f"5{i:04d}", lat=base)
        s.add(f"r{i}b", 310_000 + i, zip_code=f"5{i:04d}", lat=base + float(rng.uniform(1_000, 10_000)) / M_PER_DEG_LAT)
    s.build(spatial_con)
    cutoff = derive_distance_cutoff(spatial_con)
    assert 20 < cutoff <= 1_000
    stored = spatial_con.execute(
        "SELECT value, method FROM clean.rule_thresholds WHERE rule = 'flag_multi_parcel' AND name = 'D'"
    ).fetchall()
    assert stored[0][0] == cutoff
    # The log must say what the baseline is, not just "random pairs".
    assert "two ungrouped, different-price sales from the same zip and day, one pair per zip x day" in stored[0][1]


def test_derive_size_cutoff_finds_portfolio_size(spatial_con):
    from src.build.clean.multi_parcel import derive_size_cutoff

    s = Scenario()
    # One 14-parcel deal among ordinary sales spread over the month. The shuffle moves prices between
    # days within a zip x month, so it breaks groups only when the cell's sales fall on different days
    # (true of real zip-months); chance then almost never rebuilds 14 identical prices on one day.
    for i in range(14):
        s.add(f"lot-{i}", 6_000_000, lat=north(220 * i))
    for i in range(40):
        s.add(f"o{i}", 250_000 + 1_000 * i, lat=north(50 * i), day=SALE_DAY + timedelta(days=1 + i % 27))
    s.build(spatial_con)
    k = derive_size_cutoff(spatial_con, n_perm=50)
    assert 2 <= k <= 14
    stored = spatial_con.execute("SELECT value FROM clean.rule_thresholds WHERE rule = 'flag_multi_parcel' AND name = 'k'").fetchone()
    assert stored[0] == k


def test_size_cutoff_not_inflated_by_dominant_deal(spatial_con):
    from src.build.clean.multi_parcel import derive_size_cutoff

    # A 30-parcel deal is most of its zip's sales that month. Shuffling rows within the month would
    # mostly put the deal back on its day; counting each transaction once, chance can't rebuild it.
    s = Scenario()
    for i in range(30):
        s.add(f"deal-{i}", 9_000_000, lat=north(30 * i))
    for i in range(6):
        s.add(f"o{i}", 250_000 + 10_000 * i, lat=north(500 + 50 * i), day=SALE_DAY + timedelta(days=2 + 3 * i))
    s.build(spatial_con)
    assert derive_size_cutoff(spatial_con, n_perm=50) <= 5


def test_large_group_with_full_evidence_not_flagged(spatial_con):
    # 12 identical units (>= k) closing the same day at the same price, each listed on its own at that
    # price and each at a normal ratio to its own assessment: every row's price is that unit's price.
    s = Scenario()
    for i in range(12):
        s.add(f"unit-{i}", 292_000, lat=north(6 * i), assessed=265_000 + 100 * i, list_price=292_000)
    s.build(spatial_con)
    out = flag(spatial_con)
    assert all(out[f"unit-{i}"] is False for i in range(12))


def test_large_group_with_partial_evidence_flagged(spatial_con):
    s = Scenario()
    for i in range(12):
        listed = 292_000 if i < 11 else None  # one unit has no evidence
        assessed = 265_000 if i < 11 else None
        s.add(f"unit-{i}", 292_000, lat=north(300 * i), assessed=assessed, list_price=listed)
    s.build(spatial_con)
    out = flag(spatial_con)
    assert all(out[f"unit-{i}"] is True for i in range(12))


def test_flag_sensitivity_recorded(spatial_con):
    # Built with D = 200 m and k = 10. Each case is flagged at a different set of cutoffs:
    #   near pair, 40 m apart (one parcel is Land, out of scope): flagged at D/2, D and 2D
    #   mid pair, 300 m apart: only at 2D (400 m)
    #   nine parcels 1 km apart: only at k - 1 (9)
    s = Scenario()
    s.add("near-house", 410_000, zip_code="23001")
    s.add("near-lot", 410_000, zip_code="23001", lat=north(40), property_type="Land")
    s.add("mid-a", 420_000, zip_code="23002")
    s.add("mid-b", 420_000, zip_code="23002", lat=north(300))
    for i in range(9):
        s.add(f"nine-{i}", 430_000, zip_code="23003", lat=north(1_000 * i))
    s.build(spatial_con)
    notes = dict(spatial_con.execute(
        "SELECT topic, value FROM clean.build_notes WHERE topic LIKE 'flag_multi_parcel_sensitivity_%'"
    ).fetchall())
    by_d = json.loads(notes["flag_multi_parcel_sensitivity_D"])
    by_k = json.loads(notes["flag_multi_parcel_sensitivity_k"])
    assert by_d == {
        "D/2": {"value": D / 2, "sales": 2, "in_scope_sales": 1},
        "D": {"value": D, "sales": 2, "in_scope_sales": 1},
        "2D": {"value": 2 * D, "sales": 4, "in_scope_sales": 3},
    }
    assert by_k == {
        "k-1": {"value": K - 1, "sales": 11, "in_scope_sales": 10},
        "k": {"value": K, "sales": 2, "in_scope_sales": 1},
        "k+1": {"value": K + 1, "sales": 2, "in_scope_sales": 1},
    }
    # The middle setting is the flag itself.
    assert sum(flag(spatial_con).values()) == by_d["D"]["sales"] == by_k["k"]["sales"]


def test_chance_shuffle_does_not_depend_on_row_order():
    import duckdb

    from src.build.clean.multi_parcel import chance_group_sizes

    # One busy zip-month: 60 transactions over 5 days with 6 distinct prices, so where each price
    # lands (and which groups chance builds) depends on which transaction gets which random draw.
    rows = [("23860", SALE_DAY + timedelta(days=i % 5), 200_000 + 10_000 * (i % 6) + i) for i in range(60)]
    rows += [("23860", SALE_DAY + timedelta(days=i % 5), 200_000 + 10_000 * (i % 6)) for i in range(60)]

    def shuffled(order):
        c = duckdb.connect()
        c.execute("CREATE TEMP TABLE mp_population (zip_code VARCHAR, sale_date DATE, sale_price BIGINT)")
        c.executemany("INSERT INTO mp_population VALUES (?, ?, ?)", order)
        return chance_group_sizes(c, n_perm=20)

    # Same transactions and seed, inserted in a different order: the build must not change.
    assert shuffled(rows) == shuffled(rows[::-1])



def test_list_ratio_fences_use_study_window_sales_only(spatial_con):
    # Ungrouped listed sales from 2019 and 2025 that closed far from their asking price: in the data,
    # but outside 2020-2024, so they don't set the fences; the 40 background sales (2022) do.
    s = Scenario()
    for i, day in enumerate([date(2019, 12, 31), date(2025, 1, 1)] * 10):
        s.add(f"edge-{i}", 400_000 + i, zip_code=f"3{i:04d}", lat=LAT - 0.05 - 0.001 * i, day=day,
              list_price=(400_000 + i) / (0.6 if i % 2 else 1.6))
    s.build(spatial_con)
    background = np.array([r[0] for r in spatial_con.execute(
        "SELECT ln(sale_to_list_ratio) FROM clean.sales WHERE property_id LIKE 'bg-%'").fetchall()])
    lo, hi = iqr_fences(background, IQR_K)
    stored = {name: (value, n) for name, value, n in spatial_con.execute(
        "SELECT name, value, n FROM clean.rule_thresholds WHERE rule = 'separate_sale_list_ratio'").fetchall()}
    assert stored["lo"][1] == stored["hi"][1] == 40
    assert np.isclose(stored["lo"][0], lo) and np.isclose(stored["hi"][0], hi)
    method = spatial_con.execute(
        "SELECT any_value(method) FROM clean.rule_thresholds WHERE rule = 'separate_sale_list_ratio'").fetchall()[0][0]
    assert "2020-2024" in method


def test_list_ratio_sensitivity_recorded(spatial_con):
    # A house and the lot next door (40 m) on one deed, each listed and sold at a ratio between the
    # 1.5 x IQR and 3 x IQR upper fences: evidence at 3 (not flagged), none at 1.5 (flagged).
    s = Scenario()
    background = np.log([sale["sale_price"] / listing["price"] for sale, listing in zip(s.sales, s.listings)])
    lo_15, hi_15 = iqr_fences(background, 1.5)
    lo_30, hi_30 = iqr_fences(background, 3.0)
    ratio = float(np.exp((hi_15 + hi_30) / 2))
    s.add("house", 500_000, list_price=500_000 / ratio)
    s.add("lot", 500_000, lat=north(40), list_price=500_000 / ratio)
    s.build(spatial_con)
    note = json.loads(spatial_con.execute(
        "SELECT value FROM clean.build_notes WHERE topic = 'separate_sale_list_ratio_sensitivity'"
    ).fetchall()[0][0])
    assert note.keys() == {"1.5", "3.0"}
    assert np.isclose(note["1.5"]["lo"], lo_15) and np.isclose(note["1.5"]["hi"], hi_15)
    assert np.isclose(note["3.0"]["lo"], lo_30) and np.isclose(note["3.0"]["hi"], hi_30)
    assert {m: (v["sales"], v["in_scope_sales"]) for m, v in note.items()} == {"1.5": (2, 2), "3.0": (0, 0)}
    # The built setting is the flag itself.
    assert sum(flag(spatial_con).values()) == note["3.0"]["sales"]
