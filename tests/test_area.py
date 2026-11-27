import json
from datetime import date

import numpy as np
import pytest

from src.build.clean.area import (
    THIN_MIN, add_acs_reliability, add_listing_period, add_market_flags, add_rent_breaks, record_thin_cell_min,
    rent_changes_sql,
)
from src.build.clean.db import copy_base, init_clean
from tests.factories import insert


def setup(con, table: str, rows: list[dict]) -> None:
    insert(con, table, rows)
    init_clean(con)
    copy_base(con, table)


def test_listing_period(con):
    setup(con, "listings_sale", [{"id": "a", "listed_date": date(2019, 12, 31)},
                                 {"id": "b", "listed_date": date(2020, 1, 1)},
                                 {"id": "c", "listed_date": date(2024, 12, 31)},
                                 {"id": "d", "listed_date": date(2025, 1, 1)}])
    add_listing_period(con)
    out = dict(con.execute("SELECT id, period FROM clean.listings_sale").fetchall())
    assert out == {"a": "pre_2020", "b": "2020_2024", "c": "2020_2024", "d": "post_2024"}
    note = con.execute("SELECT value FROM clean.build_notes WHERE topic = 'listing_type_null_share'").fetchall()
    assert note == [("1.000",)]  # computed from the data: every listing here has no listing_type


def market_rows(n_star_like: int) -> list[dict]:
    """Rental all-bedroom rows for zips with 2..61 listings x 12 months. The average alternates up and
    down each month by a fixed log step: 0.30 in cells below n_star_like, 0.02 at or above it."""
    rows = []
    for z in range(60):
        listings = 2 + z
        step = 0.30 if listings < n_star_like else 0.02
        for m in range(12):
            rows.append({"zip_code": f"2{z:04d}", "kind": "rental", "month": date(2022, 1 + m, 1), "bedrooms": None,
                         "average": float(1_500 * np.exp(step * (m % 2))), "total_listings": listings})
    return rows


def test_thin_cell_min_is_the_convention(con):
    # Even where the data would show a plateau, n* is the stated convention, not derived.
    setup(con, "market_monthly", market_rows(n_star_like=12))
    assert record_thin_cell_min(con) == THIN_MIN == 30
    stored = con.execute("SELECT value, method FROM clean.rule_thresholds WHERE rule = 'flag_thin_cell' AND name = 'n_star'").fetchall()
    assert stored[0][0] == 30.0 and "convention" in stored[0][1]


def test_rent_noise_note_recorded(con):
    # The evidence behind the convention: median |month-to-month log change| by listing band.
    setup(con, "market_monthly", market_rows(n_star_like=12))
    record_thin_cell_min(con)
    note = json.loads(con.execute("SELECT value FROM clean.build_notes WHERE topic = 'rent_noise_by_listings'").fetchall()[0][0])
    assert note["5-9"] == pytest.approx(0.30) and note["30-99"] == pytest.approx(0.02)


def test_rent_change_skips_gaps(con):
    # March is missing: April's change is against nothing, not against February two months back.
    setup(con, "market_monthly", [
        {"zip_code": "20001", "kind": "rental", "month": date(2022, m, 1), "bedrooms": None, "average": avg,
         "total_listings": 20} for m, avg in [(1, 1000.0), (2, 1100.0), (4, 2000.0)]])
    changes = con.execute(rent_changes_sql()).df()
    assert changes["month"].dt.month.tolist() == [2]
    assert changes["abs_change"].iloc[0] == pytest.approx(np.log(1.1))

def test_thin_cell_flag_uses_n_star(con):
    setup(con, "market_monthly", [
        {"zip_code": "20001", "kind": "rental", "month": date(2022, 1, 1), "bedrooms": None, "average": 1500.0, "total_listings": 9},
        {"zip_code": "20002", "kind": "rental", "month": date(2022, 1, 1), "bedrooms": 2, "average": 1500.0, "total_listings": 10},
    ])
    add_market_flags(con, n_star=10)
    out = dict(con.execute("SELECT zip_code, flag_thin_cell FROM clean.market_monthly").fetchall())
    assert out == {"20001": True, "20002": False}


def test_sale_rows_window_flag(con):
    setup(con, "market_monthly", [
        {"zip_code": "20001", "kind": "sale", "month": date(2024, 1, 1), "bedrooms": None, "average": 4e5, "total_listings": 3},
        {"zip_code": "20001", "kind": "rental", "month": date(2024, 1, 1), "bedrooms": None, "average": 1500.0, "total_listings": 3},
    ])
    add_market_flags(con, n_star=10)
    out = dict(con.execute("SELECT kind, (flag_sale_stats_window, flag_thin_cell) FROM clean.market_monthly").fetchall())
    assert out == {"sale": (True, None), "rental": (None, True)}


def acs_row(variable: str, estimate, moe, note=None) -> dict:
    return {"vintage": 2024, "geo_level": "county", "geoid": "51001", "variable": variable,
            "estimate": estimate, "moe": moe, "estimate_note": note}


def reliability(con) -> dict[str, str]:
    return dict(con.execute("SELECT variable, reliability FROM clean.acs").fetchall())


@pytest.mark.parametrize("cv, level", [(0.11, "high"), (0.12, "medium"), (0.40, "medium"), (0.41, "low")])
def test_reliability_levels(con, cv, level):
    setup(con, "acs", [acs_row("v", 1000.0, cv * 1000.0 * 1.645)])
    add_acs_reliability(con)
    assert reliability(con) == {"v": level}
    assert con.execute("SELECT cv FROM clean.acs").fetchall()[0][0] == pytest.approx(cv)


def test_zero_estimate_is_undefined(con):
    setup(con, "acs", [acs_row("zero", 0.0, 12.0), acs_row("no_moe", 500.0, None)])
    add_acs_reliability(con)
    assert reliability(con) == {"zero": "undefined", "no_moe": "undefined"}


def test_null_estimate_is_missing(con):
    setup(con, "acs", [acs_row("v", None, None, note="-")])
    add_acs_reliability(con)
    assert reliability(con) == {"v": "missing"}


def test_top_coded(con):
    # "250,000+" and "1939-" are estimates at a published limit; "-" marks a missing estimate.
    setup(con, "acs", [acs_row("top", 250_000.0, None, note="250,000+"), acs_row("bottom", 1939.0, None, note="1939-"),
                       acs_row("missing", None, None, note="-"), acs_row("plain", 100.0, 5.0)])
    add_acs_reliability(con)
    out = dict(con.execute("SELECT variable, flag_top_coded FROM clean.acs").fetchall())
    assert out == {"top": True, "bottom": True, "missing": False, "plain": False}


def test_thin_cell_sensitivity_recorded(con):
    setup(con, "market_monthly", [
        {"zip_code": f"2000{i}", "kind": "rental", "month": date(2022, 1, 1), "bedrooms": None, "average": 1500.0,
         "total_listings": n} for i, n in enumerate([7, 8, 9, 10, 11, 12])])
    add_market_flags(con, n_star=10)
    note = con.execute("SELECT value FROM clean.build_notes WHERE topic = 'flag_thin_cell_sensitivity'").fetchall()
    assert json.loads(note[0][0]) == {"n*-2": {"value": 8, "rows": 1}, "n*": {"value": 10, "rows": 3},
                                      "n*+2": {"value": 12, "rows": 5}}



class Rents:
    """Made-up rental series. The background (40 zips, all bedrooms, 50 listings, 2022) wobbles by a
    fixed 0.02 log step each month and its listing count alternates 50/52, so its fences are about
    +/-0.14 for rent and +/-0.27 for listing count (band 30-99). Bedroom-split background wobbles
    by 0.005, giving fences of about +/-0.035."""

    def __init__(self, split_background=False):
        self.rows = []
        for z in range(40):
            self.series(f"3{z:04d}", [1_500 * np.exp(0.02 * (m % 2)) for m in range(12)], [50 + 2 * (m % 2) for m in range(12)])
            if split_background:
                self.series(f"3{z:04d}", [1_500 * np.exp(0.005 * (m % 2)) for m in range(12)], [50 + 2 * (m % 2) for m in range(12)],
                            bedrooms=2)

    def series(self, zip_code, averages, listings, *, bedrooms=None, year=2022, months=None):
        months = months or [date(year + (m // 12), 1 + m % 12, 1) for m in range(len(averages))]
        self.rows += [{"zip_code": zip_code, "kind": "rental", "month": mo, "bedrooms": bedrooms, "average": float(a),
                       "total_listings": n} for mo, a, n in zip(months, averages, listings)]
        return self

    def build(self, con):
        setup(con, "market_monthly", self.rows)
        add_rent_breaks(con)


def brk(con, zip_code, month, bedrooms=None):
    return con.execute("SELECT flag_rent_break, rent_break_signal FROM clean.market_monthly "
                       "WHERE zip_code = ? AND month = ? AND bedrooms IS NOT DISTINCT FROM ?",
                       [zip_code, month, bedrooms]).fetchall()[0]


def test_rent_jump_flagged(con):
    # The level steps up 33% in July and stays there: July is flagged, August (no change) is not.
    Rents().series("29999", [1_500] * 6 + [2_000] * 6, [50] * 12).build(con)
    assert brk(con, "29999", date(2022, 7, 1)) == (True, "rent")
    assert brk(con, "29999", date(2022, 8, 1)) == (False, None)
    assert brk(con, "29999", date(2022, 1, 1)) == (None, None)  # no previous month


def test_listing_jump_flagged_in_large_cells(con):
    # Listings quadruple with no rent change: the set of units behind the average changed.
    Rents().series("29999", [1_500] * 12, [50] * 6 + [200] * 6).build(con)
    assert brk(con, "29999", date(2022, 7, 1)) == (True, "listings")


def test_both_signals(con):
    Rents().series("29999", [1_500] * 6 + [2_000] * 6, [50] * 6 + [200] * 6).build(con)
    assert brk(con, "29999", date(2022, 7, 1)) == (True, "both")


def test_small_cells_not_judged(con):
    # Under 5 listings the rent isn't judged; under 30 the listing count isn't. Here 4 -> 40 listings
    # with a 33% rent jump: neither signal applies, because the smaller month has 4.
    Rents().series("29999", [1_500] * 6 + [2_000] * 6, [4] * 6 + [40] * 6).build(con)
    assert brk(con, "29999", date(2022, 7, 1)) == (None, None)


def test_band_without_enough_changes_not_judged(con):
    # 10 listings: band 10-29 has only this series' 11 changes, too few for fences, and nothing to
    # fall back on (a different band's noise says nothing about this one).
    Rents().series("29999", [1_500] * 6 + [2_000] * 6, [10] * 12).build(con)
    assert brk(con, "29999", date(2022, 7, 1)) == (None, None)


def test_gap_not_judged(con):
    # No March: April's change can't be pinned to a month.
    months = [date(2022, m, 1) for m in (1, 2, 4, 5)]
    Rents().series("29999", [1_500, 1_500, 2_000, 2_000], [50] * 4, months=months).build(con)
    assert brk(con, "29999", date(2022, 4, 1)) == (None, None)
    assert brk(con, "29999", date(2022, 5, 1)) == (False, None)


def test_series_types_get_their_own_fences(con):
    # The same 10% step: inside the all-bedroom fences (+/-0.14), outside the quieter split fences.
    r = Rents(split_background=True)
    r.series("29999", [1_500] * 6 + [1_658] * 6, [50] * 12)
    r.series("29999", [1_500] * 6 + [1_658] * 6, [50] * 12, bedrooms=2)
    r.build(con)
    assert brk(con, "29999", date(2022, 7, 1)) == (False, None)
    assert brk(con, "29999", date(2022, 7, 1), bedrooms=2) == (True, "rent")


def test_fences_come_from_the_study_window(con):
    # 2025 changes are judged with the 2020-2024 fences but don't set them: 40 wild 2025 series
    # would widen the fences past the 33% jump if they counted.
    r = Rents()
    for z in range(40):
        r.series(f"4{z:04d}", [1_500 * np.exp(0.5 * (m % 2)) for m in range(12)], [50] * 12, year=2025)
    r.series("29999", [1_500] * 6 + [2_000] * 6, [50] * 12, year=2025)
    r.build(con)
    assert brk(con, "29999", date(2025, 7, 1)) == (True, "rent")


def test_change_columns_stored(con):
    Rents().series("29999", [1_500] * 6 + [2_000] * 6, [50] * 6 + [200] * 6).build(con)
    rent, listings = con.execute("SELECT rent_change_log, listing_change_log FROM clean.market_monthly "
                                 "WHERE zip_code = '29999' AND month = DATE '2022-07-01'").fetchall()[0]
    assert rent == pytest.approx(np.log(2_000 / 1_500)) and listings == pytest.approx(np.log(4))


def test_rent_break_fences_and_note_recorded(con):
    Rents().series("29999", [1_500] * 6 + [2_000] * 6, [50] * 12).build(con)
    keys = {r[0] for r in con.execute("SELECT name || ':' || group_key FROM clean.rule_thresholds "
                                      "WHERE rule = 'flag_rent_break'").fetchall()}
    assert {"rent_lo:all|30-99", "rent_hi:all|30-99", "listings_lo:all|30-99", "listings_hi:all|30-99"} <= keys
    note = json.loads(con.execute("SELECT value FROM clean.build_notes WHERE topic = 'flag_rent_break_sensitivity'").fetchall()[0][0])
    assert set(note) == {"1.5xIQR, min 5", "3.0xIQR, min 3", "3.0xIQR, min 5", "3.0xIQR, min 10"}
    assert note["1.5xIQR, min 5"] >= note["3.0xIQR, min 5"] >= 1


def test_rent_under_5_listings_not_judged(con):
    # A 3-4 listing band with plenty of changes still isn't judged: a series this small repeats the
    # same listings, so its fences would flag noise.
    r = Rents()
    for z in range(40):
        r.series(f"5{z:04d}", [1_500 * np.exp(0.02 * (m % 2)) for m in range(12)], [4] * 12)
    r.series("29999", [1_500] * 6 + [2_000] * 6, [4] * 12).build(con)
    assert brk(con, "29999", date(2022, 7, 1)) == (None, None)


def test_listing_jump_under_30_not_judged(con):
    # 20 -> 80 listings with steady rent: the rent is judged (inside), the listing count isn't.
    r = Rents()
    for z in range(40):
        r.series(f"5{z:04d}", [1_500 * np.exp(0.02 * (m % 2)) for m in range(12)], [20 + (m % 2) for m in range(12)])
    r.series("29999", [1_500] * 12, [20] * 6 + [80] * 6).build(con)
    assert brk(con, "29999", date(2022, 7, 1)) == (False, None)
