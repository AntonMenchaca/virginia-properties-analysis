from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.analysis.prices import (
    _design, _interval, between_county_sd, fit_hedonic, fit_repeat_sales, flag_price_outliers, median_growth,
    repeat_sale_pairs, shrunk_growth,
)
from src.build.build_db import build_regions
from tests.factories import clean_table

CLEAN_SALES = pa.schema([
    ("property_id", pa.string()), ("sale_date", pa.date32()), ("sale_price", pa.int64()),
    ("county_fips_final", pa.string()), ("zip_code", pa.string()), ("is_market_sale", pa.bool_()),
    ("attr_trust", pa.string()),
])
CLEAN_PROPERTIES = pa.schema([("id", pa.string()), ("flag_sqft_implausible", pa.bool_())])


def sale(pid: str, d: date, price: int, market: bool = True, trust: str = "confirmed") -> dict:
    return {"property_id": pid, "sale_date": d, "sale_price": price, "county_fips_final": "51013",
            "zip_code": "22201", "is_market_sale": market, "attr_trust": trust}


@pytest.fixture
def pairs_con(con):
    build_regions(con)
    clean_table(con, "sales", CLEAN_SALES, [
        sale("a", date(2015, 3, 1), 300_000), sale("a", date(2018, 6, 1), 350_000, market=False),
        sale("a", date(2021, 6, 1), 400_000), sale("a", date(2023, 6, 1), 450_000),
        sale("late", date(2019, 1, 1), 200_000), sale("late", date(2025, 2, 1), 260_000),
        sale("contra", date(2016, 1, 1), 200_000), sale("contra", date(2022, 1, 1), 300_000, trust="contradicted"),
        sale("badsqft", date(2016, 1, 1), 200_000), sale("badsqft", date(2022, 1, 1), 300_000),
        sale("flip", date(2021, 1, 1), 200_000), sale("flip", date(2021, 5, 1), 280_000),
    ])
    clean_table(con, "properties", CLEAN_PROPERTIES, [
        {"id": "a", "flag_sqft_implausible": False}, {"id": "late", "flag_sqft_implausible": False},
        {"id": "contra", "flag_sqft_implausible": False}, {"id": "badsqft", "flag_sqft_implausible": True},
        {"id": "flip", "flag_sqft_implausible": None},
    ])
    return con


def synthetic_pairs(rate: float, years, n: int, noise: float = 0.0, seed: int = 0, noise_sd=None) -> pd.DataFrame:
    """Pairs whose log price ratio is exactly the compounded `rate` over the years held, plus noise.
    `noise_sd(gap)` overrides `noise` with a per-pair standard deviation."""
    rng = np.random.default_rng(seed)
    years = np.array(list(years))
    y1, y2 = np.sort(rng.choice(years, size=(n, 2)), axis=1).T
    keep = y1 < y2
    y1, y2 = y1[keep], y2[keep]
    gap = (y2 - y1) + rng.uniform(-0.4, 0.4, len(y1))
    sd = noise if noise_sd is None else noise_sd(gap)
    log_ratio = (y2 - y1) * np.log1p(rate) + rng.normal(0, 1, len(y1)) * sd
    return pd.DataFrame({"y1": y1, "y2": y2, "gap_years": gap, "log_ratio": log_ratio})


# Pairs --------------------------------------------------------------------------------------

def test_pairs_are_consecutive_market_sales(pairs_con):
    p = repeat_sale_pairs(pairs_con)
    a = p[p.property_id == "a"].sort_values("y2")
    # the 2018 non-market sale is skipped: market sales pair with the previous market sale
    assert list(zip(a.y1, a.y2)) == [(2015, 2021), (2021, 2023)]
    assert a.log_ratio.iloc[0] == pytest.approx(np.log(400_000 / 300_000))
    assert a.region.iloc[0] == "Northern Virginia" and a.pdc_name.iloc[0] == "Northern Virginia Regional Commission"


def test_pairs_need_later_sale_in_window_trusted_and_plausible(pairs_con):
    # 2025 resale, a contradicted later sale, and an implausible-sqft home are all out; the flip fails the gap
    assert set(repeat_sale_pairs(pairs_con).property_id) == {"a"}


def test_pairs_drop_short_holds(pairs_con):
    assert "flip" in set(repeat_sale_pairs(pairs_con, min_gap_days=0).property_id)
    flip = repeat_sale_pairs(pairs_con, min_gap_days=0).set_index("property_id").loc["flip"]
    assert flip.gap_years == pytest.approx(120 / 365.25)


# Repeat-sales fit ---------------------------------------------------------------------------

def test_bmn_recovers_known_growth():
    fit = fit_repeat_sales(synthetic_pairs(0.05, range(2010, 2025), 3000), start_year=2010)
    g, se = fit.growth()
    assert g == pytest.approx(1.05 ** 4 - 1, abs=1e-9)


def test_bmn_noise_gives_se_and_covers_truth():
    g, se = fit_repeat_sales(synthetic_pairs(0.05, range(2010, 2025), 3000, noise=0.10, seed=1), start_year=2010).growth()
    assert se > 0 and abs(g - (1.05 ** 4 - 1)) < 3 * se


def test_index_is_zero_at_2020():
    fit = fit_repeat_sales(synthetic_pairs(0.05, range(2010, 2025), 3000, noise=0.1), start_year=2010)
    assert fit.log_index[2020] == 0
    assert fit.log_index[2024] == pytest.approx(4 * np.log(1.05), abs=0.03)


def test_fold_maps_early_first_sales_to_one_year():
    fit = fit_repeat_sales(synthetic_pairs(0.05, range(1995, 2025), 3000), start_year=2010, early="fold")
    assert min(fit.years) == 2009 and 1995 not in fit.years


def test_drop_removes_early_pairs():
    pairs = synthetic_pairs(0.05, range(1995, 2025), 3000)
    fit = fit_repeat_sales(pairs, start_year=2010, early="drop")
    assert fit.n_pairs == ((pairs.y1 >= 2010) & (pairs.y1 < pairs.y2)).sum()
    assert min(fit.years) == 2010


def test_empty_year_is_absent_not_singular():  # Review Focus 2
    pairs = synthetic_pairs(0.05, range(2010, 2025), 3000, noise=0.05)
    pairs = pairs[(pairs.y1 != 2013) & (pairs.y2 != 2013)]
    fit = fit_repeat_sales(pairs, start_year=2010)
    assert np.isnan(fit.log_index.get(2013, np.nan)) and np.isfinite(fit.growth()[0])


def test_disconnected_years_are_dropped():
    # pairs only among 1995-1997 can't be linked to 2020; they must be dropped, not break the fit
    main = synthetic_pairs(0.05, range(2010, 2025), 2000, noise=0.05)
    island = pd.DataFrame({"y1": [1995, 1996], "y2": [1997, 1997], "gap_years": [2.0, 1.0], "log_ratio": [0.1, 0.05]})
    fit = fit_repeat_sales(pd.concat([main, island]), start_year=1990, early="drop")
    assert 1995 not in fit.years and fit.n_pairs == len(main)


def test_case_shiller_weights_stay_positive():  # Review Focus 3
    # Variance is 0 below a 3-year hold and rises after: stage 2's line predicts negative variance at short holds.
    pairs = synthetic_pairs(0.05, range(2010, 2025), 4000, seed=2,
                            noise_sd=lambda gap: np.sqrt(np.clip(0.02 * (gap - 3), 0, None)))
    fit = fit_repeat_sales(pairs, start_year=2010, weighting="case_shiller")
    assert np.isfinite(fit.growth()[0]) and np.all(np.isfinite(fit.cov))


def test_case_shiller_matches_ols_when_homoscedastic():
    pairs = synthetic_pairs(0.05, range(2010, 2025), 4000, noise=0.1, seed=3)
    g_ols, se_ols = fit_repeat_sales(pairs, start_year=2010).growth()
    g_cs, _ = fit_repeat_sales(pairs, start_year=2010, weighting="case_shiller").growth()
    assert abs(g_cs - g_ols) < 0.5 * se_ols


def test_unidentified_growth_raises():
    with pytest.raises(ValueError, match="2024"):
        fit_repeat_sales(synthetic_pairs(0.05, range(2010, 2024), 2000), start_year=2010)


# Hedonic index -------------------------------------------------------------------------------

REGIONS = pd.DataFrame([
    ("51001", "A1 County", "PDC A", "R1"), ("51003", "A3 County", "PDC A", "R1"),
    ("51005", "B5 County", "PDC B", "R1"), ("51009", "B9 County", "PDC B", "R1"),
    ("51007", "C7 County", "PDC C", "R1"),
], columns=["county_fips", "county_name", "pdc_name", "region"])


def synthetic_sales(rate: float = 0.05, size_shift_2024: float = 0.0, n: int = 4000, seed: int = 0,
                    county: str = "51003", years=range(2020, 2025), noise: float = 0.05) -> pd.DataFrame:
    """Sales whose log price is (year - 2020) * ln(1 + rate) + 0.8 * log_sqft + a zip effect + noise. The other
    features are random and don't affect price. In 2024, homes are `size_shift_2024` larger in log sqft."""
    rng = np.random.default_rng(seed)
    year = rng.choice(list(years), n)
    zip_code = rng.choice(["z1", "z2", "z3", "z4", "z5"], n)
    zip_effect = pd.Series({"z1": 0.0, "z2": 0.2, "z3": -0.1, "z4": 0.4, "z5": 0.1})[zip_code].to_numpy()
    log_sqft = rng.normal(7.4, 0.3, n) + np.where(year == 2024, size_shift_2024, 0.0)
    log_price = (year - 2020) * np.log1p(rate) + 0.8 * log_sqft + zip_effect + rng.normal(0, noise, n)
    row = REGIONS.set_index("county_fips").loc[county]
    return pd.DataFrame({
        "property_id": [f"{county}-{i}" for i in range(n)], "year": year, "county_fips": county,
        "pdc_name": row.pdc_name, "region": row.region, "zip_code": zip_code,
        "property_type": rng.choice(["Single Family", "Condo", "Townhouse"], n),
        "log_price": log_price, "log_sqft": log_sqft, "log_lot": rng.normal(8.5, 0.5, n),
        "bedrooms": rng.integers(1, 7, n), "bathrooms": rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0], n),
        "age": rng.integers(0, 100, n),
    })


def test_hedonic_recovers_growth_despite_composition_shift():
    df = synthetic_sales(rate=0.05, size_shift_2024=0.30, n=8000)
    years_only = fit_hedonic(df, "years").growth()[0]
    full = fit_hedonic(df, "full").growth()[0]
    assert full == pytest.approx(1.05 ** 4 - 1, abs=0.01)
    assert years_only > full + 0.10  # a years-only fit (like a median) is fooled by the bigger 2024 homes


def test_size_control_alone_removes_the_composition_bias():
    # zip effects stay in the residual here, so judge by the fit's own SE
    g, se = fit_hedonic(synthetic_sales(size_shift_2024=0.30, n=8000, seed=4), "size").growth()
    assert se > 0 and abs(g - (1.05 ** 4 - 1)) < 3 * se


def test_zip_effects_absorbed_match_dummies():
    df = synthetic_sales(n=600, seed=5, noise=0.1)
    absorbed = fit_hedonic(df, "full")
    # the same model with explicit zip dummies, fitted by plain least squares
    X = pd.get_dummies(df.year, prefix="y", dtype=float).drop(columns="y_2020")
    feats = _design(df, "features").drop(columns="const")
    X = pd.concat([X, feats, pd.get_dummies(df.zip_code, dtype=float)], axis=1)
    beta, *_ = np.linalg.lstsq(X.to_numpy(), df.log_price.to_numpy(), rcond=None)
    assert absorbed.log_index[2024] == pytest.approx(beta[list(X.columns).index("y_2024")], abs=1e-9)


def test_hc1_se_is_positive_and_near_classical_when_homoscedastic():
    df = synthetic_sales(n=6000, seed=6, noise=0.1)
    fit = fit_hedonic(df, "full")  # zip effects absorbed, so the residual is the 0.1 noise
    g, se = fit.growth()
    # classical SE of the 2024 dummy ~ sigma * sqrt(1/n_2020 + 1/n_2024)
    n20, n24 = (df.year == 2020).sum(), (df.year == 2024).sum()
    classical = 0.1 * np.sqrt(1 / n20 + 1 / n24) * (1 + g)
    assert se > 0 and se == pytest.approx(classical, rel=0.15)


def test_hedonic_raises_without_2024_sales():
    with pytest.raises(ValueError, match="2024"):
        fit_hedonic(synthetic_sales(years=range(2020, 2024)))


# County sales for the growth tests -----------------------------------------------------------

@pytest.fixture
def county_sales():
    return pd.concat([
        synthetic_sales(county="51001", n=100, seed=10),
        synthetic_sales(county="51003", n=2000, seed=11, rate=0.08),
        synthetic_sales(county="51005", n=1500, seed=12, years=range(2020, 2024)),  # no 2024 sales
        synthetic_sales(county="51009", n=1500, seed=13),
        synthetic_sales(county="51007", n=100, seed=14),
    ], ignore_index=True)


def test_interval_is_growth_plus_minus_1_96_se_in_log_space():
    lo, hi = _interval(0.40, 0.028)
    se_log = 0.028 / 1.40
    assert lo == pytest.approx(1.40 * np.exp(-1.96 * se_log) - 1) and hi == pytest.approx(1.40 * np.exp(1.96 * se_log) - 1)


# Median baseline -------------------------------------------------------------------------------

def median_sales(county: str, n_2020: int, n_2024: int, shift: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    row = REGIONS.set_index("county_fips").loc[county]
    lp = np.r_[rng.normal(5.0, 0.3, n_2020), rng.normal(5.0 + shift, 0.3, n_2024)]
    return pd.DataFrame({"year": [2020] * n_2020 + [2024] * n_2024, "county_fips": county, "pdc_name": row.pdc_name,
                         "region": row.region, "log_ppsf": lp, "log_price": lp + 7.4})


def test_median_growth_known_shift():
    sales = median_sales("51003", 2000, 2000, 0.3, seed=20)
    row = median_growth(sales, REGIONS, min_sales=30, n_boot=300).set_index("county_fips").loc["51003"]
    assert row.source == "county" and row.ci_lo < np.exp(0.3) - 1 < row.ci_hi
    assert row.growth_price == pytest.approx(row.growth_ppsf)


def test_median_growth_falls_back_when_a_year_is_thin():
    sales = pd.concat([median_sales("51001", 10, 500, 0.2, seed=21), median_sales("51003", 800, 800, 0.2, seed=22)])
    out = median_growth(sales, REGIONS, min_sales=30, n_boot=200).set_index("county_fips")
    assert out.loc["51001", "source"] == "PDC" and out.loc["51003", "source"] == "county"


def test_missing_lot_size_is_kept_with_an_indicator():
    # 60% of these homes have no lot size (like condos); they stay in, and growth is still recovered
    df = synthetic_sales(n=6000, seed=30)
    df.loc[df.index[: int(0.6 * len(df))], "log_lot"] = np.nan
    fit = fit_hedonic(df, "full")
    assert fit.n == len(df) and fit.growth()[0] == pytest.approx(1.05 ** 4 - 1, abs=0.01)
    assert "lot_missing" in _design(df, "features").columns


def test_pairs_later_years_can_extend_past_the_window(pairs_con):
    # the "late" home resold in 2025: out by default, in when later sales may run to 2026
    assert "late" not in set(repeat_sale_pairs(pairs_con).property_id)
    assert "late" in set(repeat_sale_pairs(pairs_con, later_years=(2020, 2026)).property_id)


def test_hedonic_reports_control_coefficients():
    fit = fit_hedonic(synthetic_sales(n=6000, seed=40, noise=0.05), "full")
    assert fit.coef["log_sqft"] == pytest.approx(0.8, abs=0.02)   # the size elasticity built into the data
    assert not any(name.startswith("y20") for name in fit.coef.index)


def test_hedonic_raises_when_too_few_sales_for_its_terms():
    # 8 sales can't support 4 year terms + ~17 controls + zip effects: an exact fit, with an SE of 0, is not an estimate
    df = synthetic_sales(n=10, seed=50).assign(year=[2020, 2021, 2022, 2023, 2024] * 2)  # every year present
    with pytest.raises(ValueError, match="too few sales"):
        fit_hedonic(df, "full")


# Standard errors with zip-level correlation ------------------------------------------------------

def zip_shock_sales(n: int, n_zips: int, shock: float, seed: int) -> pd.DataFrame:
    """synthetic_sales plus a shock shared by every sale in the same zip and year (local market moves)."""
    rng = np.random.default_rng([seed, 1])  # a separate stream: reusing `seed` would tie each zip to one year
    df = synthetic_sales(n=n, seed=seed, noise=0.05)
    df["zip_code"] = rng.choice([f"z{i}" for i in range(n_zips)], n)
    shocks = {(z, y): rng.normal(0, shock) for z in df.zip_code.unique() for y in range(2020, 2025)}
    df["log_price"] += [shocks[(z, y)] for z, y in zip(df.zip_code, df.year)]
    return df


def monte_carlo(se_method: str, n_sims: int = 60, n_zips: int = 20, **kw) -> tuple[float, float]:
    """Empirical SD of the growth estimate across simulations, and the mean SE the method reports."""
    est, ses = [], []
    for s in range(n_sims):
        g, se = fit_hedonic(zip_shock_sales(n=2000, n_zips=n_zips, shock=0.05, seed=100 + s), "full",
                            se=se_method, **kw).growth()
        est.append(g)
        ses.append(se)
    return float(np.std(est, ddof=1)), float(np.mean(ses))


def test_hc1_understates_se_when_zips_share_shocks():
    sd, se = monte_carlo("hc1")
    assert se < 0.75 * sd  # 60 simulations pin the SD to about 9%


def test_cluster_se_matches_the_spread_of_estimates():
    sd, se = monte_carlo("cluster")
    assert 0.75 * sd < se < 1.3 * sd


def test_cluster_se_never_falls_below_hc1_with_few_zips():
    # with 2 zips and no zip shocks, CR1 is far too small (zip effects absorb most of each zip's score sum)
    df = zip_shock_sales(n=2000, n_zips=2, shock=0.0, seed=5)
    assert fit_hedonic(df, se="cluster").growth()[1] >= fit_hedonic(df, se="hc1").growth()[1]


def test_cluster_se_falls_back_to_hc1_for_a_single_zip():
    df = zip_shock_sales(n=1500, n_zips=1, shock=0.05, seed=7)
    assert fit_hedonic(df, se="cluster").growth() == fit_hedonic(df, se="hc1").growth()


# Price outliers -----------------------------------------------------------------------------

def test_flags_sales_priced_far_from_what_the_model_predicts():
    df = synthetic_sales(n=4000, noise=0.05)
    low, high = df.index[:40], df.index[40:60]
    df.loc[low, "log_price"] -= 1.5   # sold at about 22% of what the home's features predict
    df.loc[high, "log_price"] += 1.5
    flag = flag_price_outliers(df)
    assert flag[low].all() and flag[high].all()
    assert flag.drop(low.union(high)).mean() < 0.01


def test_a_fast_growing_pdc_is_not_flagged_for_being_fast():
    # 10% of sales are in a PDC growing 25% a year; the rest grow 5%. Against one statewide path, the fast PDC's
    # 2024 sales would all sit far above the prediction.
    slow = synthetic_sales(rate=0.05, n=4500, seed=1, county="51003", noise=0.05)
    fast = synthetic_sales(rate=0.25, n=500, seed=2, county="51005", noise=0.05)
    fast["zip_code"] = "f" + fast.zip_code
    df = pd.concat([slow, fast], ignore_index=True)
    assert slow.pdc_name.iloc[0] != fast.pdc_name.iloc[0]
    flag = flag_price_outliers(df)
    assert flag[df.county_fips == "51005"].mean() < 0.02


def test_dropping_flagged_sales_recovers_growth_when_distressed_sales_fade():
    # a fifth of 2020's sales are distressed (30% of value) and none of 2024's: the raw fit reads that as growth
    df = synthetic_sales(rate=0.05, n=6000, noise=0.05)
    rng = np.random.default_rng(3)
    distressed = (df.year == 2020) & (rng.random(len(df)) < 0.20)
    df.loc[distressed, "log_price"] += np.log(0.30)
    true = 1.05 ** 4 - 1
    assert fit_hedonic(df).growth()[0] > true + 0.15
    flag = flag_price_outliers(df)
    assert flag[distressed].mean() > 0.95
    assert fit_hedonic(df[~flag]).growth()[0] == pytest.approx(true, abs=0.02)


def test_many_outliers_do_not_hide_each_other():
    # 15% of sales at half value: a plain standard deviation would grow to 0.25 and put them inside 3 SD
    df = synthetic_sales(n=4000, noise=0.05)
    half = np.random.default_rng(4).random(len(df)) < 0.15
    df.loc[half, "log_price"] += np.log(0.5)
    flag = flag_price_outliers(df)
    assert flag[half].mean() > 0.99 and flag[~half].mean() < 0.02


def test_outlier_threshold_is_adjustable():
    df = synthetic_sales(n=4000, noise=0.05)
    assert flag_price_outliers(df, k=2.0).sum() > flag_price_outliers(df, k=4.0).sum()


# Shrinkage toward the PDC ---------------------------------------------------------------------

class StubFit:
    """A fit that reports a given log growth and its standard error."""
    def __init__(self, rows: pd.DataFrame):
        if rows.empty:
            raise ValueError("no sales")
        self.b, self.s = rows.b.iloc[0], rows.s.iloc[0]

    def growth(self) -> tuple[float, float]:
        return float(np.expm1(self.b)), float(self.s * np.exp(self.b))


def simulated_counties(n_pdcs: int = 40, per_pdc: int = 8, tau: float = 0.03, seed: int = 0):
    """Counties whose true log growth is their PDC's centre plus N(0, tau), each estimated with its own noise.
    Returns (one row per county: the estimate `b`, its SE `s` and the truth, regions)."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pdcs):
        centre = rng.normal(0.35, 0.08)
        for c in range(per_pdc):
            s = rng.uniform(0.005, 0.10)
            truth = centre + rng.normal(0, tau)
            rows.append({"county_fips": f"{p:02d}{c:03d}", "county_name": f"C{p}-{c}", "pdc_name": f"PDC {p}",
                         "region": f"R{p % 4}", "truth": truth, "centre_truth": centre, "b": truth + rng.normal(0, s),
                         "s": s})
    data = pd.DataFrame(rows)
    return data, data[["county_fips", "county_name", "pdc_name", "region"]]


def test_between_county_sd_recovers_the_true_spread():
    data, _ = simulated_counties(tau=0.03)
    assert between_county_sd(data.b, data.s, data.pdc_name) == pytest.approx(0.03, abs=0.008)


def test_between_county_sd_is_zero_when_counties_agree():
    data, _ = simulated_counties()
    same = data.centre_truth  # every county in a PDC reports exactly the same figure
    assert between_county_sd(same, data.s, data.pdc_name) == 0.0


def test_shrunk_figures_beat_own_estimates_and_pdc_centres():
    data, regions = simulated_counties()
    out = shrunk_growth(data, regions, fit=StubFit).set_index("county_fips")
    truth = np.expm1(data.set_index("county_fips").truth)
    rmse = lambda col: float(np.sqrt(((out[col] - truth) ** 2).mean()))
    assert rmse("growth") < 0.9 * rmse("own") and rmse("growth") < 0.9 * rmse("pdc_growth")


def test_shrunk_intervals_cover_the_truth():
    data, regions = simulated_counties(n_pdcs=80)
    out = shrunk_growth(data, regions, fit=StubFit).set_index("county_fips")
    truth = np.expm1(data.set_index("county_fips").truth)
    assert 0.92 < ((out.ci_lo <= truth) & (truth <= out.ci_hi)).mean() < 0.98


def test_precise_county_keeps_its_own_figure_and_a_noisy_one_takes_the_centre():
    data, regions = simulated_counties()
    data.loc[0, ["b", "s"]] = [0.90, 0.001]   # far from its PDC, but measured almost exactly
    data.loc[1, ["b", "s"]] = [0.90, 0.60]    # as far, but nearly pure noise
    out = shrunk_growth(data, regions, fit=StubFit)
    assert out.weight[0] > 0.99 and out.growth[0] == pytest.approx(np.expm1(0.90), abs=0.005)
    assert out.weight[1] < 0.02 and out.growth[1] == pytest.approx(out.pdc_growth[1], abs=0.01)


def test_weight_is_spread_squared_over_spread_squared_plus_se_squared():
    data, regions = simulated_counties()
    out = shrunk_growth(data, regions, fit=StubFit, tau=0.04)
    assert out.weight.to_numpy() == pytest.approx(0.04 ** 2 / (0.04 ** 2 + data.s.to_numpy() ** 2))
    assert out.attrs["tau"] == 0.04


def test_pdc_centre_is_the_precision_weighted_mean():
    regions = REGIONS[REGIONS.pdc_name == "PDC A"]
    data = pd.DataFrame({"county_fips": ["51001", "51003"], "b": [0.10, 0.30], "s": [0.01, 0.03]})
    out = shrunk_growth(data, regions, fit=StubFit, tau=0.0)  # no real differences: everything pools
    centre = (0.10 / 0.01 ** 2 + 0.30 / 0.03 ** 2) / (1 / 0.01 ** 2 + 1 / 0.03 ** 2)
    assert (out.weight == 0).all()
    assert out.growth.to_numpy() == pytest.approx(np.expm1(centre)) and out.pdc_growth.to_numpy() == pytest.approx(np.expm1(centre))


def test_county_without_an_estimate_gets_its_pdc_centre_with_a_wider_interval():
    data, regions = simulated_counties()
    missing = data.county_fips[0]
    out = shrunk_growth(data[data.county_fips != missing], regions, fit=StubFit).set_index("county_fips")
    row, sibling = out.loc[missing], out.loc[data.county_fips[1]]
    assert np.isnan(row.own) and row.weight == 0 and row.growth == pytest.approx(row.pdc_growth)
    # it could be anywhere in its PDC's spread: at least +/- 1.96 tau around the centre
    assert np.log1p(row.ci_hi) - np.log1p(row.growth) > 1.96 * out.attrs["tau"]
    assert row.pdc_growth == pytest.approx(sibling.pdc_growth)


def test_single_county_pdc_keeps_its_own_figure_and_interval():
    regions = REGIONS[REGIONS.pdc_name.isin(["PDC A", "PDC C"])]
    data = pd.DataFrame({"county_fips": ["51001", "51003", "51007"], "b": [0.20, 0.30, 0.50], "s": [0.02, 0.02, 0.05]})
    row = shrunk_growth(data, regions, fit=StubFit, tau=0.03).set_index("county_fips").loc["51007"]
    assert row.growth == pytest.approx(np.expm1(0.50))
    assert row.ci_lo == pytest.approx(np.expm1(0.50 - 1.96 * 0.05)) and row.ci_hi == pytest.approx(np.expm1(0.50 + 1.96 * 0.05))


def test_pdc_with_no_estimates_takes_its_regions_centre():
    data = pd.DataFrame({"county_fips": ["51001", "51003"], "b": [0.20, 0.30], "s": [0.02, 0.02]})
    out = shrunk_growth(data, REGIONS, fit=StubFit, tau=0.03).set_index("county_fips")  # PDC B and C have no rows
    assert out.loc["51005", "centre_from"] == "region" and out.loc["51001", "centre_from"] == "PDC"
    assert out.loc["51005", "growth"] == pytest.approx(np.expm1(0.25))


def test_shrunk_growth_works_with_the_hedonic_fit(county_sales):
    out = shrunk_growth(county_sales, REGIONS, fit=fit_hedonic).set_index("county_fips")
    assert list(out.index) == list(REGIONS.county_fips) and out.growth.notna().all()
    assert out.loc["51003", "n"] == 2000 and out.loc["51003", "own"] == pytest.approx(1.08 ** 4 - 1, abs=0.02)
    assert np.isnan(out.loc["51005", "own"])  # no 2024 sales: its growth isn't identified


def test_shrunk_growth_works_with_a_repeat_sales_fit():
    pairs = synthetic_pairs(0.05, range(2010, 2025), 3000, noise=0.05)
    pairs = pairs.assign(county_fips="51003", pdc_name="PDC A", region="R1")
    out = shrunk_growth(pairs, REGIONS, fit=lambda d: fit_repeat_sales(d, start_year=2010), tau=0.03)
    assert out.set_index("county_fips").loc["51003", "own"] == pytest.approx(1.05 ** 4 - 1, abs=0.02)
