from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.analysis.rents import (
    RENT_MIN_MONTHS, add_segments, cluster, deseasonalize, parallel_analysis, seasonal_factors, signal_components,
    variance_shares, county_rent_growth, fill_matrix, rent_change_matrix, rent_series, rent_svd,
    zip_rent_growth,
)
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


# Rent-change matrix, SVD, clusters -------------------------------------------------------------

def test_change_from_missing_month_is_nan():  # Review Focus 5
    s = series(n=6, rate=0.01)
    s = s[s.t != 3]                                   # month 3 thin (missing)
    m = rent_change_matrix(s).loc["22201"]
    assert np.isnan(m[3]) and np.isnan(m[4])          # no change into or out of the missing month
    assert m[2] == pytest.approx(np.log(1.01)) and m[5] == pytest.approx(np.log(1.01))


def test_change_into_break_month_is_nan():
    m = rent_change_matrix(series(n=6, breaks=[3], jumps={3: 0.2})).loc["22201"]
    assert np.isnan(m[3]) and m[4] == pytest.approx(np.log(1.01))


def test_matrix_spans_every_month():
    assert list(rent_change_matrix(series(n=6)).columns) == list(range(1, 57))


def test_fill_keeps_zips_with_enough_months():
    m = pd.DataFrame([[0.01] * 9 + [np.nan], [0.01] * 3 + [np.nan] * 7], index=["A", "B"], columns=range(1, 11))
    assert list(fill_matrix(m, min_observed=0.5, fill="zero").index) == ["A"]


def test_zip_mean_fill():
    m = pd.DataFrame([[0.01, np.nan, 0.03]], index=["A"], columns=[1, 2, 3])
    assert fill_matrix(m, 0.5, "zip_mean").loc["A", 2] == pytest.approx(0.02)


def test_iterative_fill_recovers_a_matrix_of_its_rank():
    rng = np.random.default_rng(0)
    truth = np.outer(rng.normal(1, 0.3, 40), rng.normal(0.005, 0.01, 30)) \
        + np.outer(rng.normal(0, 0.3, 40), rng.normal(0, 0.01, 30))          # rank 2
    holes = rng.random(truth.shape) < 0.10
    m = pd.DataFrame(np.where(holes, np.nan, truth))
    filled = fill_matrix(m, 0.5, "iterative", rank=2).to_numpy()
    assert np.max(np.abs(filled - truth)[holes]) < 1e-3


def test_iterative_fill_with_too_high_a_rank_misses():
    # documents why the rank is a decision: extra components fit the gaps themselves
    rng = np.random.default_rng(0)
    truth = np.outer(rng.normal(1, 0.3, 40), rng.normal(0.005, 0.01, 30))
    holes = rng.random(truth.shape) < 0.10
    m = pd.DataFrame(np.where(holes, np.nan, truth))
    right = np.max(np.abs(fill_matrix(m, 0.5, "iterative", rank=1).to_numpy() - truth)[holes])
    too_high = np.max(np.abs(fill_matrix(m, 0.5, "iterative", rank=3).to_numpy() - truth)[holes])
    assert right < 1e-6 < too_high


def test_svd_first_component_is_shared_trend():
    rng = np.random.default_rng(1)
    common = rng.normal(0.004, 0.01, 56)
    loadings = rng.normal(1, 0.5, 100)
    m = pd.DataFrame(np.outer(loadings, common) + rng.normal(0, 0.0005, (100, 56)), columns=range(1, 57))
    scores, s, vt = rent_svd(m)
    assert s[0] ** 2 / np.sum(s ** 2) > 0.8 and scores.shape == (100, 56)
    assert abs(np.corrcoef(vt[0], common)[0, 1]) > 0.99


def test_cluster_picks_three_separated_blobs():
    rng = np.random.default_rng(2)
    blobs = np.vstack([rng.normal(c, 0.1, (30, 2)) for c in ((0, 0), (3, 0), (0, 3))])
    labels, sil = cluster(blobs, ks=[2, 3, 4, 5])
    assert max(sil, key=sil.get) == 3 and len(set(labels[3])) == 3


# Seasonal adjustment ----------------------------------------------------------------------------

SEASON = {1: 0.0, 2: 0.004, 3: 0.003, 4: 0.010, 5: 0.016, 6: 0.012, 7: 0.006, 8: 0.004, 9: -0.001, 10: -0.002,
          11: -0.001, 12: -0.002}  # extra monthly change by calendar month, roughly the pattern in the data


def seasonal_zips(n_zips: int = 30, trend: float = 0.004, seed: int = 0) -> pd.DataFrame:
    """Zips whose log rent rises `trend` a month plus the SEASON pattern, Apr 2020 (t=0) to Dec 2024 (t=56)."""
    rng = np.random.default_rng(seed)
    step = np.array([SEASON[(3 + t) % 12 + 1] - np.mean(list(SEASON.values())) for t in range(57)])
    level = np.cumsum(np.r_[0, step[1:]]) + trend * np.arange(57)
    frames = [series(zip_code=f"z{i}", n=57, rate=0.0, start=1500 + 50 * i).assign(
        log_rent=lambda d, lv=level: d.log_rent + lv + rng.normal(0, 0.0005, 57)) for i in range(n_zips)]
    return pd.concat(frames, ignore_index=True)


def test_seasonal_factors_recover_the_pattern():
    f = seasonal_factors(seasonal_zips())
    steps = f.diff().reindex(range(1, 13))
    steps[1] = f[1] - f[12]
    truth = pd.Series(SEASON) - np.mean(list(SEASON.values()))
    assert list(f.index) == list(range(1, 13)) and abs(f.mean()) < 1e-12
    assert np.corrcoef(steps.to_numpy(), truth.to_numpy())[0, 1] > 0.99


def test_deseasonalized_short_spring_segment_gives_the_trend():
    z = seasonal_zips(trend=0.004)
    spring = z[(z.zip_code == "z0") & z.t.between(0, 5)]              # Apr-Sep 2020: the rising season
    raw = zip_rent_growth(spring, min_months=6).iloc[0].rate
    adjusted = zip_rent_growth(deseasonalize(spring, seasonal_factors(z)), min_months=6).iloc[0].rate
    assert raw > 0.004 + 0.003                                       # the season inflates the raw slope
    assert adjusted == pytest.approx(0.004, abs=0.0005)


def test_deseasonalize_leaves_a_pure_trend_alone():
    z = series(n=57, rate=0.01)
    flat = pd.Series(0.0, index=range(1, 13))
    assert deseasonalize(z, flat).log_rent.tolist() == pytest.approx(z.log_rent.tolist())


def test_default_minimum_is_six_months():
    assert RENT_MIN_MONTHS == 6
    assert np.isnan(zip_rent_growth(series(n=5)).iloc[0].rate)


# Parallel analysis -----------------------------------------------------------------------------

def test_variance_shares_sum_to_one():
    x = np.random.default_rng(0).normal(size=(50, 10))
    assert variance_shares(x).sum() == pytest.approx(1.0)


def test_pure_noise_has_no_signal_components():
    x = np.random.default_rng(1).normal(size=(80, 20))
    assert signal_components(x, parallel_analysis(x, n_perm=100)) == 0


def test_one_shared_trend_is_one_signal_component():
    rng = np.random.default_rng(2)
    x = np.outer(rng.normal(0, 1, 80), rng.normal(0, 1, 20)) + rng.normal(0, 1, (80, 20))
    assert signal_components(x, parallel_analysis(x, n_perm=100)) == 1
