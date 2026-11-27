from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.analysis.rents import (
    RENT_MIN_MONTHS, add_segments, deseasonalize, parallel_analysis, seasonal_factors, signal_components,
    variance_shares, rent_change_matrix, rent_series, resample_cell_medians, sampling_null,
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


# Rent-change matrix ----------------------------------------------------------------------------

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


# A null for differenced sampling noise -------------------------------------------------------------

def sampled_cells(n_rows: int = 30, n_cols: int = 12, seed: int = 0, step: float = 0.0) -> pd.DataFrame:
    """Sales values per (row, col) cell: each row has its own spread and each cell its own size, and nothing is
    shared across rows except, optionally, a `step` that half the rows take in columns 4-7."""
    rng = np.random.default_rng(seed)
    sd, size = rng.uniform(0.2, 0.5, n_rows), rng.integers(30, 200, (n_rows, n_cols))
    parts = []
    for r in range(n_rows):
        for c in range(n_cols):
            shift = step if (r < n_rows // 2 and 4 <= c < 8) else 0.0
            parts.append(pd.DataFrame({"row": r, "col": c, "value": rng.normal(shift, sd[r], size[r, c])}))
    return pd.concat(parts, ignore_index=True)


def differenced_medians(cells: pd.DataFrame) -> np.ndarray:
    return np.diff(cells.groupby(["row", "col"]).value.median().unstack().to_numpy(), axis=1)


def test_shuffle_null_mistakes_differenced_noise_for_signal():
    # differencing makes each row's neighbouring columns move against each other, which shuffling columns destroys
    found = [signal_components(x, parallel_analysis(x, n_perm=60, seed=s))
             for s in range(8) for x in [differenced_medians(sampled_cells(seed=s))]]
    assert sum(k > 0 for k in found) >= 5


def test_sampling_null_finds_no_signal_in_differenced_noise():
    found = [signal_components(differenced_medians(c), sampling_null(c, n_sim=60, seed=s))
             for s in range(8) for c in [sampled_cells(seed=s)]]
    assert sum(k > 0 for k in found) <= 1


def test_sampling_null_detects_a_large_shared_step():
    found = [signal_components(differenced_medians(c), sampling_null(c, n_sim=60, seed=s))
             for s in range(4) for c in [sampled_cells(seed=s, step=0.3)]]
    assert all(k >= 1 for k in found)


def test_sampling_null_applies_the_same_transform():
    cells = sampled_cells(seed=1)
    rows_on_one_scale = lambda x: (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, ddof=1, keepdims=True)
    plain, scaled = sampling_null(cells, n_sim=40, seed=0), sampling_null(cells, rows_on_one_scale, n_sim=40, seed=0)
    assert not np.allclose(plain, scaled)
    assert scaled == pytest.approx(sampling_null(cells, rows_on_one_scale, n_sim=40, seed=0))  # reproducible


def test_resampled_medians_ignore_where_a_cell_is_centred():
    # the null keeps each cell's size and spread but not its centre: shifting a whole cell changes nothing
    cells = sampled_cells(seed=2)
    shifted = cells.assign(value=cells.value + np.where((cells.row == 3) & (cells.col == 5), 1.0, 0.0))
    a = resample_cell_medians(cells, np.random.default_rng(0))
    b = resample_cell_medians(shifted, np.random.default_rng(0))
    assert a.shape == (30, 12) and np.allclose(a, b)


def test_resampled_medians_spread_like_the_sampling_noise_of_a_median():
    # one cell of 400 draws from N(0, 1): a median of 400 has SD about 1.2533 / 20
    cells = pd.DataFrame({"row": 0, "col": 0, "value": np.random.default_rng(5).normal(0, 1, 400)})
    rng = np.random.default_rng(6)
    draws = [resample_cell_medians(cells, rng)[0, 0] for _ in range(400)]
    assert np.std(draws) == pytest.approx(1.2533 / 20, rel=0.2)


def test_resampled_medians_keep_each_rows_own_noise_level():
    # a quiet row (SD 0.1) and a noisy one (SD 1.0): their redrawn medians should differ in spread about tenfold
    rng = np.random.default_rng(7)
    cells = pd.concat([pd.DataFrame({"row": r, "col": c, "value": rng.normal(0, sd, 200)})
                       for r, sd in ((0, 0.1), (1, 1.0)) for c in range(10)], ignore_index=True)
    draws = np.array([resample_cell_medians(cells, rng) for _ in range(50)])
    ratio = draws[:, 1, :].std() / draws[:, 0, :].std()
    assert 6 < ratio < 16
