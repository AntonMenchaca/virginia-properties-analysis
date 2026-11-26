from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.analysis.eda import (
    ACS_FEATURES, acs_feature_cv, acs_features, bandwidths, count_modes, flag_removals, jitter_round_prices,
    lscv_bandwidth, market_sales, rent_points, robust_bw_factor, skew_table, zip_coverage,
)
from src.build.build_db import build_regions
from src.build.clean.rules import EXCLUSION_FLAGS
from tests.factories import clean_table, insert

# Only the clean columns the EDA reads; the clean build itself is tested elsewhere.
CLEAN_SALES = pa.schema([
    ("property_id", pa.string()), ("sale_date", pa.date32()), ("sale_price", pa.int64()),
    ("property_type", pa.string()), ("county_fips_final", pa.string()), ("zip_code", pa.string()),
    ("latitude", pa.float64()), ("longitude", pa.float64()), ("price_per_sqft", pa.float64()),
    ("period", pa.string()), ("is_market_sale", pa.bool_()),
    *[(flag, pa.bool_()) for flag in EXCLUSION_FLAGS],
])
CLEAN_PROPERTIES = pa.schema([("id", pa.string()), ("flag_sqft_implausible", pa.bool_())])
CLEAN_MARKET = pa.schema([
    ("zip_code", pa.string()), ("kind", pa.string()), ("month", pa.date32()), ("bedrooms", pa.int32()),
    ("average", pa.float64()), ("flag_thin_cell", pa.bool_()),
])


def sale(id_: str, **cols) -> dict:
    base = {"property_id": id_, "sale_date": date(2022, 6, 1), "sale_price": 400_000, "property_type": "Single Family",
            "county_fips_final": "51013", "zip_code": "22201", "price_per_sqft": 200.0, "period": "2020_2024",
            "is_market_sale": True, **{flag: False for flag in EXCLUSION_FLAGS}}
    return {**base, **cols}


@pytest.fixture
def eda_con(con):
    build_regions(con)
    insert(con, "zips", [{"zcta": "22201", "primary_county_fips": "51013"},
                         {"zcta": "24999", "primary_county_fips": "51001"}])
    clean_table(con, "sales", CLEAN_SALES, [
        sale("in"),
        sale("sqft_bad", price_per_sqft=50.0),
        sale("no_region", county_fips_final=None, sale_price=300_000),
        sale("no_sqft", price_per_sqft=None),
        sale("not_market", is_market_sale=False, flag_nominal_price=True),
        sale("two_flags", is_market_sale=False, flag_nominal_price=True, flag_multi_parcel=True),
        sale("pre", sale_date=date(2019, 6, 1), period="pre_2020"),
        sale("unjudged", is_market_sale=False, flag_out_of_scope_type=True, flag_ppsf_outlier=None),
    ])
    clean_table(con, "properties", CLEAN_PROPERTIES, [
        {"id": "in", "flag_sqft_implausible": False}, {"id": "sqft_bad", "flag_sqft_implausible": True},
        {"id": "no_region", "flag_sqft_implausible": None}, {"id": "no_sqft", "flag_sqft_implausible": None},
    ])
    clean_table(con, "market_monthly", CLEAN_MARKET, [
        {"zip_code": "22201", "kind": "rental", "month": date(2020, 4, 1), "average": 2000.0, "flag_thin_cell": False},
        {"zip_code": "22201", "kind": "rental", "month": date(2024, 12, 1), "average": 2100.0, "flag_thin_cell": False},
        {"zip_code": "22201", "kind": "rental", "month": date(2021, 1, 1), "average": 1900.0, "flag_thin_cell": True},
        {"zip_code": "22201", "kind": "rental", "month": date(2021, 1, 1), "bedrooms": 2, "average": 1800.0,
         "flag_thin_cell": False},
        {"zip_code": "22201", "kind": "sale", "month": date(2024, 6, 1), "average": 500_000.0, "flag_thin_cell": False},
        {"zip_code": "22201", "kind": "rental", "month": date(2025, 1, 1), "average": 2200.0, "flag_thin_cell": False},
    ])
    return con


def test_market_sales_population(eda_con):
    # Out: not market sales, a market sale before 2020, and a home whose square footage is implausible
    # (such records include whole apartment buildings sold as one "Condo").
    assert set(market_sales(eda_con).property_id) == {"in", "no_region", "no_sqft"}


def test_market_sales_region_and_year(eda_con):
    row = market_sales(eda_con).set_index("property_id").loc["in"]
    assert (row.region, row.pdc_name, row.year) == (
        "Northern Virginia", "Northern Virginia Regional Commission", 2022)


def test_market_sales_keeps_unmatched_county(eda_con):  # Review Focus 1
    row = market_sales(eda_con).set_index("property_id").loc["no_region"]
    assert pd.isna(row.region) and row.log_price == pytest.approx(np.log(300_000))


def test_market_sales_ppsf(eda_con):  # Review Focus 2
    df = market_sales(eda_con).set_index("property_id")
    assert df.loc["in", "log_ppsf"] == pytest.approx(np.log(200.0))
    # no square footage: the sale stays, with no price per sqft
    assert np.isnan(df.loc["no_sqft", "log_ppsf"]) and df.loc["no_sqft", "log_price"] == pytest.approx(np.log(400_000))
    # no properties-table verdict (NULL) is not a reason to drop the sale
    assert df.loc["no_region", "log_ppsf"] == pytest.approx(np.log(200.0))


def test_flag_removals_counts_only_flag(eda_con):
    t = flag_removals(eda_con).set_index("flag")
    assert list(t.index) == EXCLUSION_FLAGS
    # a sale with two TRUE flags counts in `flagged` for both, in `only_flag` for neither
    assert t.loc["flag_nominal_price", ["flagged", "only_flag"]].tolist() == [2, 1]
    assert t.loc["flag_multi_parcel", ["flagged", "only_flag"]].tolist() == [1, 0]
    # the pre-2020 sale isn't in the population; the unjudged one is
    assert t.loc["flag_ppsf_outlier", "not_judged"] == 1
    assert t.loc["flag_out_of_scope_type", ["flagged", "only_flag"]].tolist() == [1, 1]


def test_rent_points_window_and_cells(eda_con):  # Review Focus 5
    pts = rent_points(eda_con)
    # thin cell, bedroom split, sale row and a 2025 month are all excluded
    assert sorted(pts.month) == [pd.Timestamp("2020-04-01"), pd.Timestamp("2024-12-01")]
    assert pts.year.tolist() == [2020, 2024] and set(pts.region) == {"Northern Virginia"}
    assert pts.log_rent.tolist() == pytest.approx([np.log(2000), np.log(2100)])


def test_zip_coverage_includes_zips_without_sales(eda_con):
    cov = zip_coverage(eda_con, market_sales(eda_con)).set_index("zcta")
    assert cov.loc["24999", ["n_sales", "n_ppsf"]].tolist() == [0, 0]
    assert cov.loc["24999", "region"] == "Chesapeake Bay"
    assert cov.loc["22201", ["n_sales", "n_ppsf"]].tolist() == [3, 2]
    assert cov.loc["22201", "ppsf_share"] == pytest.approx(2 / 3)


# Two peaks 2 apart (sd 0.5): Scott and Silverman resolve both; 4x Scott blurs them into one.
BIMODAL = np.r_[np.random.default_rng(0).normal(0, 0.5, 2000), np.random.default_rng(1).normal(2, 0.5, 2000)]


def test_count_modes_ignores_tail_ripple():
    x = np.linspace(-5, 9, 512)
    d = np.exp(-x**2 / 0.5) + np.exp(-(x - 4)**2 / 0.5) + 1e-5 * np.sin(40 * x)
    assert count_modes(d) == 2


def test_bandwidths_find_two_modes_then_oversmooth():
    t = bandwidths(BIMODAL).set_index("rule")
    assert list(t.index) == ["scott", "silverman", "silverman robust", "scott x 0.25", "scott x 0.5", "scott x 1.0",
                             "scott x 2.0", "scott x 4.0"]
    assert t.loc["silverman robust", "n_modes"] == 2
    assert t.loc["scott", "n_modes"] == 2 and t.loc["silverman", "n_modes"] == 2
    assert t.loc["scott x 4.0", "n_modes"] == 1
    assert t.loc["scott x 2.0", "bw"] == pytest.approx(2 * t.loc["scott", "bw"])
    assert t.loc["scott x 1.0", "bw"] == pytest.approx(t.loc["scott", "bw"])
    # bw is in data units: Scott's factor n^(-1/5) times the sample sd
    assert t.loc["scott", "bw"] == pytest.approx(len(BIMODAL) ** -0.2 * BIMODAL.std(ddof=1))
    assert t.loc["scott", "main_mode"] == pytest.approx(0, abs=0.15) or t.loc["scott", "main_mode"] == pytest.approx(2, abs=0.15)


def test_bandwidths_drop_nans():
    t = bandwidths(np.r_[BIMODAL, np.nan]).set_index("rule")
    assert t.loc["scott", "bw"] == pytest.approx(len(BIMODAL) ** -0.2 * BIMODAL.std(ddof=1))


def test_bandwidths_rejects_degenerate_input():  # Review Focus 3
    with pytest.raises(ValueError, match="2 distinct"):
        bandwidths(np.array([5.0, 5.0, 5.0]))


def test_skew_table_log_removes_lognormal_skew():
    price = np.random.default_rng(2).lognormal(12.5, 0.6, 5000)
    df = pd.DataFrame({"g": "a", "sale_price": price, "log_price": np.log(price), "log_ppsf": np.log(price / 2000)})
    t = skew_table(df, "g")
    assert list(t.index) == ["a", "All"]
    row = t.loc["a"]
    assert row.n == 5000 and row.skew_price > 1 and abs(row.skew_log_price) < 0.1
    assert row.skew_ppsf > 1 and abs(row.skew_log_ppsf) < 0.1


CLEAN_ACS = pa.schema([
    ("vintage", pa.int32()), ("geo_level", pa.string()), ("geoid", pa.string()), ("variable", pa.string()),
    ("estimate", pa.float64()), ("moe", pa.float64()),
])


def acs(geoid: str, variable: str, estimate: float, moe: float | None, vintage: int = 2024) -> dict:
    return {"vintage": vintage, "geo_level": "zcta", "geoid": geoid, "variable": variable, "estimate": estimate,
            "moe": moe}


def owner(geoid: str, owners: float, owners_moe: float, occupied: float, occupied_moe: float) -> list[dict]:
    return [acs(geoid, "B25003_002", owners, owners_moe), acs(geoid, "B25003_001", occupied, occupied_moe)]


@pytest.fixture
def acs_con():
    c = duckdb.connect()
    clean_table(c, "acs", CLEAN_ACS, [
        *owner("22201", 40, 5, 100, 10),
        acs("22201", "B25077_001", 700_000, 20_000), acs("22201", "B25077_001", 500_000, 20_000, vintage=2019),
        acs("22201", "B25070_001", 100, 12), acs("22201", "B25070_011", 20, 6),
        *[acs("22201", f"B25070_{i:03d}", 10, 4) for i in range(7, 11)],
        *owner("24999", 0, 10, 0, 10),
        # inconsistent on purpose: a count over a zero total must give NaN, not inf
        *owner("24998", 5, 3, 0, 10),
        acs("23001", "B25077_001", 150_000, 150_000),     # CV 0.61
        *owner("30001", 20, 13, 100, 10),                  # share 0.2, CV 0.390: kept
        *owner("30002", 20, 14, 100, 10),                  # share 0.2, CV 0.421: masked
        *owner("30003", 50, 1, 100, 20),                   # radicand < 0: ratio formula
        # three categories estimated at 0: only the largest of their MOEs (25) counts
        acs("30004", "B25070_007", 0, 19), acs("30004", "B25070_008", 0, 19), acs("30004", "B25070_009", 10, 8),
        acs("30004", "B25070_010", 0, 25), acs("30004", "B25070_001", 100, 12), acs("30004", "B25070_011", 20, 6),
        acs("30005", "B25077_001", 2_000_001, None),     # top-coded, no published MOE
        *owner("30005", 0, 7, 100, 10),                    # share 0: CV undefined
    ])
    yield c
    c.close()


def share_cv(x, x_moe, y, y_moe) -> float:
    """Census proportion MOE, falling back to the ratio formula, as a CV."""
    p = x / y
    under = x_moe ** 2 - p ** 2 * y_moe ** 2
    moe = np.sqrt(under if under >= 0 else x_moe ** 2 + p ** 2 * y_moe ** 2) / y
    return moe / 1.645 / p


def test_acs_share_and_single_estimate(acs_con):
    f = acs_features(acs_con, 2024, "zcta")
    assert list(f.columns) == list(ACS_FEATURES)
    assert f.loc["22201", "owner_share"] == pytest.approx(0.4)
    assert f.loc["22201", "median_home_value"] == 700_000  # the 2019 vintage isn't mixed in
    assert acs_features(acs_con, 2019, "zcta").loc["22201", "median_home_value"] == 500_000


def test_acs_zero_denominator_is_nan(acs_con):  # Review Focus 4
    f = acs_features(acs_con, 2024, "zcta")
    assert np.isnan(f.loc["24999", "owner_share"]) and np.isnan(f.loc["24998", "owner_share"])


def test_acs_missing_input_is_nan(acs_con):
    # 22201 has no income estimate at all
    assert np.isnan(acs_features(acs_con, 2024, "zcta").loc["22201", "median_household_income"])


def test_rent_burden_denominator_excludes_not_computed(acs_con):
    # 100 renter households, 20 not computed, 40 at 30%+  ->  40 / 80
    assert acs_features(acs_con, 2024, "zcta").loc["22201", "rent_burden_30plus_share"] == pytest.approx(0.5)


def test_acs_single_estimate_cv(acs_con):
    cv = acs_feature_cv(acs_con, 2024, "zcta")
    assert cv.loc["22201", "median_home_value"] == pytest.approx(20_000 / 1.645 / 700_000)


def test_acs_proportion_cv(acs_con):
    assert acs_feature_cv(acs_con, 2024, "zcta").loc["22201", "owner_share"] == pytest.approx(share_cv(40, 5, 100, 10))


def test_acs_proportion_cv_falls_back_to_ratio_formula(acs_con):
    assert 1 ** 2 - 0.5 ** 2 * 20 ** 2 < 0  # the proportion formula would take a negative root here
    assert acs_feature_cv(acs_con, 2024, "zcta").loc["30003", "owner_share"] == pytest.approx(share_cv(50, 1, 100, 20))


def test_acs_sum_moe_counts_the_largest_zero_moe_once(acs_con):
    x_moe = np.sqrt(8 ** 2 + 25 ** 2)    # the nonzero term, plus only the largest zero-estimate MOE
    y_moe = np.sqrt(12 ** 2 + 6 ** 2)    # a subtracted term's MOE still adds in quadrature
    expected = share_cv(10, x_moe, 80, y_moe)
    assert acs_feature_cv(acs_con, 2024, "zcta").loc["30004", "rent_burden_30plus_share"] == pytest.approx(expected)


def test_acs_masks_features_above_the_cv_cutoff(acs_con):
    f = acs_features(acs_con, 2024, "zcta")
    assert f.loc["30001", "owner_share"] == pytest.approx(0.2)       # CV 0.390
    assert np.isnan(f.loc["30002", "owner_share"])                    # CV 0.421
    assert np.isnan(f.loc["23001", "median_home_value"])              # CV 0.61
    assert acs_features(acs_con, 2024, "zcta", max_cv=None).loc["23001", "median_home_value"] == 150_000


def test_acs_undefined_cv_is_kept(acs_con):
    # No published MOE, or an estimate of 0: the CV can't be computed, so the value stays (as "undefined"
    # reliability does in the cleaning layer).
    f = acs_features(acs_con, 2024, "zcta")
    assert f.loc["30005", "median_home_value"] == 2_000_001 and f.loc["30005", "owner_share"] == 0


def robust_bw(v: np.ndarray) -> float:
    """Silverman's (1986) rule of thumb, written out: 0.9 * min(sd, IQR / 1.34) * n^(-1/5)."""
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    return 0.9 * min(v.std(ddof=1), iqr / 1.34) * len(v) ** -0.2


def test_robust_bw_uses_iqr_when_tails_are_heavy():
    v = np.random.default_rng(3).standard_t(3, 5000)  # heavy tails inflate the sd, not the IQR
    assert robust_bw_factor(v) * v.std(ddof=1) == pytest.approx(robust_bw(v))
    assert robust_bw_factor(v) < 0.9 * len(v) ** -0.2  # narrower than 0.9 x Scott


def test_robust_bw_is_0_9_scott_for_normal_data():
    v = np.random.default_rng(4).normal(0, 1, 20_000)
    assert robust_bw_factor(v) / len(v) ** -0.2 == pytest.approx(0.9, abs=0.02)


def test_robust_bw_falls_back_to_sd_when_iqr_is_zero():
    # Most values identical (heaped): IQR 0 would give a zero width; Silverman's rule then uses the sd alone.
    v = np.r_[np.full(900, 5.0), np.random.default_rng(5).normal(5, 1, 100)]
    assert robust_bw_factor(v) == pytest.approx(0.9 * len(v) ** -0.2)


# Testing the bandwidth against rounded prices --------------------------------------------------------

def test_jitter_spreads_round_prices_over_their_rounding_step():
    prices = np.array([300_000, 301_000, 324_900, 312_345] * 2000)
    out = jitter_round_prices(prices, np.random.default_rng(0))
    on5k, on1k, ends900, other = out[0::4], out[1::4], out[2::4], out[3::4]
    assert on5k.min() >= 297_500 and on5k.max() <= 302_500 and on5k.std() > 1_000   # within half of $5,000
    assert on1k.min() >= 300_500 and on1k.max() <= 301_500 and on1k.std() > 200     # within half of $1,000
    assert ends900.min() >= 324_500 and ends900.max() <= 325_000 and ends900.std() > 100  # "$324,900" spread below $325k
    assert (other == 312_345).all()                                                 # unrounded prices untouched


def test_jitter_leaves_no_ties_at_round_prices():
    prices = np.full(1000, 250_000)
    assert np.unique(jitter_round_prices(prices, np.random.default_rng(1))).size == 1000


def test_lscv_bandwidth_is_near_the_normal_reference_on_smooth_data():
    x = np.random.default_rng(2).normal(0, 1, 2000)
    scott = 2000 ** -0.2  # Scott's width for unit sd
    assert 0.6 * scott < lscv_bandwidth(x) < 1.6 * scott


def test_lscv_bandwidth_collapses_on_heavily_tied_data():
    # half the values sit on a coarse grid: cross-validation rewards fitting those spikes
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 2000)
    x[:1000] = np.round(x[:1000] * 4) / 4
    assert lscv_bandwidth(x) < 0.1 * 2000 ** -0.2
