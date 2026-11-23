from datetime import date

import numpy as np
import pytest

from src.build.clean.area import (
    add_acs_reliability, add_listing_period, add_market_flags, derive_thin_cell_min, rent_changes_sql,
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


def test_derive_thin_cell_min_finds_where_noise_settles(con):
    setup(con, "market_monthly", market_rows(n_star_like=12))
    n_star = derive_thin_cell_min(con)
    assert n_star == 12
    stored = con.execute("SELECT value FROM clean.rule_thresholds WHERE rule = 'flag_thin_cell' AND name = 'n_star'").fetchall()
    assert stored == [(12.0,)]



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
    import json
    assert json.loads(note[0][0]) == {"n*-2": {"value": 8, "rows": 1}, "n*": {"value": 10, "rows": 3},
                                      "n*+2": {"value": 12, "rows": 5}}


def test_thin_cell_method_says_when_no_plateau(con):
    # Noise keeps falling all the way to 30 listings: no smaller count qualifies, so n* is the
    # reference minimum, and the stored method must say so rather than imply a plateau was found.
    setup(con, "market_monthly", market_rows(n_star_like=40))
    assert derive_thin_cell_min(con) == 30
    method = con.execute("SELECT method FROM clean.rule_thresholds WHERE rule = 'flag_thin_cell'").fetchall()[0][0]
    assert "no smaller count qualified" in method
