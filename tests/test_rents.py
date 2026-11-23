from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.analysis.rents import add_segments, county_rent_growth, rent_series, zip_rent_growth
from tests.factories import clean_table, insert

CLEAN_MARKET = pa.schema([
    ("zip_code", pa.string()), ("kind", pa.string()), ("month", pa.date32()), ("bedrooms", pa.int32()),
    ("average", pa.float64()), ("total_listings", pa.int32()), ("flag_thin_cell", pa.bool_()),
    ("flag_rent_break", pa.bool_()),
])


def series(zip_code: str = "22201", n: int = 12, rate: float = 0.01, start: float = 2000.0, listings=50,
           breaks=(), jumps: dict | None = None, county: str = "51013", t0: int = 0) -> pd.DataFrame:
    """A zip's monthly rent growing at `rate` a month; `jumps` = {month index: log jump} for level shifts."""
    t = np.arange(t0, t0 + n)
    log_rent = np.log(start) + t * np.log1p(rate)
    for at, size in (jumps or {}).items():
        log_rent[t >= at] += size
    return pd.DataFrame({"zip_code": zip_code, "t": t, "log_rent": log_rent,
                         "listings": listings if np.ndim(listings) else np.full(n, listings),
                         "rent_break": np.isin(t, list(breaks)), "county_fips": county})


def test_rent_series_window_and_thin(con):
    insert(con, "zips", [{"zcta": "22201", "primary_county_fips": "51013"}])
    row = lambda m, **kw: {"zip_code": "22201", "kind": "rental", "month": m, "average": 2000.0,
                           "total_listings": 40, "flag_thin_cell": False, "flag_rent_break": False, **kw}
    clean_table(con, "market_monthly", CLEAN_MARKET, [
        row(date(2020, 4, 1)), row(date(2020, 5, 1), flag_rent_break=True), row(date(2024, 12, 1)),
        row(date(2020, 6, 1), flag_thin_cell=True), row(date(2020, 7, 1), bedrooms=2),
        row(date(2025, 1, 1)), row(date(2020, 8, 1), kind="sale"), row(date(2020, 3, 1)),
    ])
    s = rent_series(con)
    assert sorted(s.t) == [0, 1, 56]  # Apr 2020 = 0, May 2020 = 1, Dec 2024 = 56
    assert s.set_index("t").loc[1, "rent_break"] and s.county_fips.unique().tolist() == ["51013"]
    assert s.log_rent.iloc[0] == pytest.approx(np.log(2000.0)) and s.listings.iloc[0] == 40


def test_segment_starts_at_break_month():
    out = add_segments(series(n=10, breaks=[5]))
    assert out.segment.tolist() == [0] * 5 + [1] * 5


def test_trend_ignores_level_jump_at_break():
    s = series(n=24, rate=0.01, breaks=[12], jumps={12: np.log(1.2)})
    row = zip_rent_growth(s).iloc[0]
    assert row.rate == pytest.approx(np.log(1.01), abs=1e-9) and row.n_segments == 2
    assert row.growth == pytest.approx(1.01 ** 48 - 1)


def test_short_segment_contributes_nothing():  # Review Focus 4
    two_then_ten = series(n=12, breaks=[2])               # segments of 2 and 10 months
    assert zip_rent_growth(two_then_ten).iloc[0].n_segments == 1
    only_two = series(zip_code="22202", n=2)
    assert np.isnan(zip_rent_growth(only_two).iloc[0].rate)


def test_trend_is_weighted_by_listings():
    # flat rent, except one month 10% higher; that month carries almost all the listings at the end
    s = series(n=12, rate=0.0, listings=np.r_[np.full(11, 1), 10_000])
    s.loc[11, "log_rent"] += np.log(1.1)
    weighted = zip_rent_growth(s).iloc[0].rate
    unweighted = zip_rent_growth(s.assign(listings=1)).iloc[0].rate
    assert weighted > 2 * unweighted > 0


def test_endpoints_method_on_clean_series():
    assert zip_rent_growth(series(n=12, rate=0.01), method="endpoints").iloc[0].rate == pytest.approx(np.log(1.01))


def test_endpoints_needs_six_months():
    assert np.isnan(zip_rent_growth(series(n=5), method="endpoints").iloc[0].rate)


def test_zip_rate_weights_segments_by_listings():
    # segment 1 grows 1%/mo with 10 listings/mo, segment 2 grows 3%/mo with 30 listings/mo (same length)
    a = series(n=10, rate=0.01, listings=10)
    b = series(n=10, rate=0.03, listings=30, t0=10, start=3000.0)
    b["rent_break"] = b.t == 10
    rate = zip_rent_growth(pd.concat([a, b], ignore_index=True)).iloc[0].rate
    assert rate == pytest.approx(0.25 * np.log(1.01) + 0.75 * np.log(1.03), abs=1e-9)


def test_county_rent_growth_is_median_of_zips():
    zips = pd.DataFrame({"zip_code": ["a", "b", "c", "d"], "county_fips": ["51013"] * 3 + ["51059"],
                         "rate": [0.001, 0.002, 0.010, np.nan]})
    out = county_rent_growth(zips).set_index("county_fips")
    assert out.loc["51013", "rate"] == pytest.approx(0.002) and out.loc["51013", "n_zips"] == 3
    assert "51059" not in out.index  # a county whose only zip has no rate gets no row
