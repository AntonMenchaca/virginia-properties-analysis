from datetime import date
from itertools import combinations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import duckdb

from src.analysis.drivers import (
    BLOCKS, NEIGHBORHOOD_FEATURES, PRICE_VARIABLES, block_r2, fill_missing, fit_pca, fit_stage1, fit_stage2,
    flexible_growth, local_level_smooth,
    location_split, meta_regression, project, residual_tau, shapley_shares, varimax, wls,
)
from src.analysis.eda import ACS_FEATURES, acs_features
from src.analysis.prices import _design, _robust_cov, fit_hedonic, hedonic_sample
from src.build.build_db import build_regions
from tests.factories import clean_table
from tests.test_eda import CLEAN_ACS, acs


# Shapley shares ---------------------------------------------------------------------------------

def test_shapley_orthogonal_blocks_equal_own():
    r2 = {frozenset(): 0.0, frozenset("a"): 0.3, frozenset("b"): 0.2, frozenset("ab"): 0.5}
    s = shapley_shares(r2)
    assert s.loc["a", "shapley"] == pytest.approx(0.3) and s.loc["b", "shapley"] == pytest.approx(0.2)
    assert s.loc["a", "own"] == pytest.approx(0.3) and s.loc["a", "shared"] == pytest.approx(0.0)


def test_shapley_duplicate_blocks_split_evenly():
    # two blocks carrying the same information: each gets half, neither adds anything on its own
    r2 = {frozenset(): 0.0, frozenset("a"): 0.5, frozenset("b"): 0.5, frozenset("ab"): 0.5}
    s = shapley_shares(r2).sort_index()
    assert s.shapley.tolist() == pytest.approx([0.25, 0.25])
    assert s.own.tolist() == pytest.approx([0.0, 0.0]) and s.shared.tolist() == pytest.approx([0.25, 0.25])


def test_shapley_three_blocks_sum_to_full_r2():
    rng = np.random.default_rng(0)
    blocks = "abc"
    gain = dict(zip(blocks, rng.uniform(0.05, 0.3, 3)))
    # a monotone r2 with overlap: each extra block adds its gain, shrunk by how many blocks are already in
    r2 = {frozenset(s): sum(gain[b] for b in s) * (1 - 0.15 * max(len(s) - 1, 0))
          for k in range(4) for s in combinations(blocks, k)}
    s = shapley_shares(r2)
    assert s.shapley.sum() == pytest.approx(r2[frozenset(blocks)])
    assert (s.shapley - s.own - s.shared).abs().max() == pytest.approx(0.0)


# Stage 1 ------------------------------------------------------------------------------------------

def stage1_sales(n_zips: int = 40, per_zip: int = 300, seed: int = 0, noise: float = 0.05,
                 types=("Single Family", "Condo", "Townhouse")) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Sales whose log price is 0.8 * log_sqft + a zip effect + a month effect + noise; the other features are
    random and don't affect price. Returns the sales, the true zip effects and the true month effects."""
    rng = np.random.default_rng(seed)
    n = n_zips * per_zip
    zips = [f"2{i:04d}" for i in range(n_zips)]
    true_zip = pd.Series(rng.normal(0, 0.3, n_zips), index=zips)
    months = pd.date_range("2020-01-01", "2024-12-01", freq="MS").date
    true_month = pd.Series(np.cumsum(rng.normal(0.005, 0.01, len(months))), index=months)
    zip_code = np.repeat(zips, per_zip)
    sale_month = rng.choice(months, n)
    log_sqft = rng.normal(7.4, 0.3, n)
    log_price = (0.8 * log_sqft + true_zip[zip_code].to_numpy() + true_month[sale_month].to_numpy()
                 + rng.normal(0, noise, n))
    df = pd.DataFrame({
        "property_id": [f"p{i}" for i in range(n)], "sale_month": sale_month,
        "year": [m.year for m in sale_month], "county_fips": "51003", "pdc_name": "Thomas Jefferson",
        "region": "Central Virginia", "zip_code": zip_code, "property_type": rng.choice(list(types), n),
        "log_price": log_price, "log_sqft": log_sqft, "log_lot": rng.normal(8.5, 0.5, n),
        "bedrooms": rng.integers(1, 7, n), "bathrooms": rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0], n),
        "age": rng.integers(0, 100, n), "attr_trust": "confirmed",
    })
    return df, true_zip, true_month


def test_stage1_recovers_house_zip_and_month():
    df, true_zip, true_month = stage1_sales()
    fit = fit_stage1(df)
    assert fit.coef["log_sqft"] == pytest.approx(0.8, abs=0.01)
    z = fit.zip_effects.set_index("zip_code")
    assert np.corrcoef(z.effect, true_zip[z.index])[0, 1] > 0.99
    assert np.average(z.effect, weights=z.n) == pytest.approx(0.0, abs=1e-9)
    # month effects are relative to the first month
    rel = true_month - true_month.iloc[0]
    assert fit.time_effects.iloc[0] == 0.0
    assert np.abs(fit.time_effects - rel[fit.time_effects.index]).max() < 0.02
    assert fit.n == len(df) and fit.blocks == frozenset(BLOCKS)


def test_stage1_year_effects():
    df, _, _ = stage1_sales(seed=1)
    fit = fit_stage1(df, time="year")
    assert list(fit.time_effects.index) == [2020, 2021, 2022, 2023, 2024]


def test_stage1_r2_uses_total_variance_with_absorbed_zips():
    df, _, _ = stage1_sales(seed=2)
    y = df.log_price
    between_share = 1 - ((y - y.groupby(df.zip_code).transform("mean")) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    fit = fit_stage1(df, blocks={"location"})
    assert fit.r2 == pytest.approx(between_share)
    assert fit.coef.empty and fit.time_effects.empty


def test_stage1_without_location_has_no_zip_effects():
    df, _, _ = stage1_sales(seed=3)
    fit = fit_stage1(df, blocks={"house", "time"})
    assert fit.zip_effects is None and "log_sqft" in fit.coef.index


def test_zip_effect_se_nan_for_single_sale():
    df, _, _ = stage1_sales(seed=4)
    lone = df.iloc[[0]].assign(zip_code="99999", property_id="lone")
    z = fit_stage1(pd.concat([df, lone], ignore_index=True)).zip_effects.set_index("zip_code")
    assert z.loc["99999", "n"] == 1 and np.isnan(z.loc["99999", "se"])
    assert (z.drop(index="99999").se > 0).all()


def test_zip_effect_se_nan_when_residuals_have_no_spread():
    # two identical sales in their own zip: both residuals are 0, and an SE of 0 would mean an infinite weight
    df, _, _ = stage1_sales(seed=4)
    twins = df.iloc[[0, 0]].assign(zip_code="99998", property_id=["t1", "t2"])
    z = fit_stage1(pd.concat([df, twins], ignore_index=True)).zip_effects.set_index("zip_code")
    assert z.loc["99998", "n"] == 2 and np.isnan(z.loc["99998", "se"])


def test_zip_effect_se_is_residual_sd_over_root_n():
    df, _, _ = stage1_sales(seed=5, noise=0.1)
    fit = fit_stage1(df)
    z = fit.zip_effects.set_index("zip_code")
    first = z.index[0]
    resid = fit.resid[df.zip_code == first]
    assert z.loc[first, "se"] == pytest.approx(resid.std(ddof=1) / np.sqrt(len(resid)))


def test_stage1_drops_absent_property_type_columns():
    df, _, _ = stage1_sales(seed=6, types=("Single Family",))
    fit = fit_stage1(df)
    assert not any(c.startswith("type_") for c in fit.coef.index)


def test_house_se_never_below_hc1():
    df, _, _ = stage1_sales(seed=7)
    fit = fit_stage1(df, blocks={"house", "location"})
    X = _design(df, "features").drop(columns="const")
    X = X.loc[:, X.abs().sum() > 0]
    X = X - X.groupby(df.zip_code.to_numpy()).transform("mean")
    X = X.loc[:, X.abs().sum() > 1e-12]
    hc1, _ = _robust_cov(X.to_numpy(float), fit.resid.to_numpy(), df.zip_code.to_numpy(), df.zip_code.nunique())
    hc1_se = pd.Series(np.sqrt(np.diag(hc1)), index=X.columns)
    assert (fit.se[hc1_se.index] >= hc1_se - 1e-12).all()


def test_stage1_rejects_unknown_block_or_time():
    df, _, _ = stage1_sales(n_zips=5, per_zip=50)
    with pytest.raises(ValueError):
        fit_stage1(df, blocks={"house", "weather"})
    with pytest.raises(ValueError):
        fit_stage1(df, time="week")


def test_block_r2_covers_all_subsets_and_is_monotone():
    df, _, _ = stage1_sales(n_zips=20, per_zip=200, seed=8)
    r2 = block_r2(df)
    assert len(r2) == 8 and r2[frozenset()] == 0.0
    full = r2[frozenset(BLOCKS)]
    assert all(v <= full + 1e-12 for v in r2.values())
    assert shapley_shares(r2).shapley.sum() == pytest.approx(full)


# hedonic_sample columns ---------------------------------------------------------------------------

SALES = pa.schema([
    ("property_id", pa.string()), ("sale_date", pa.date32()), ("sale_price", pa.int64()),
    ("county_fips_final", pa.string()), ("zip_code", pa.string()), ("is_market_sale", pa.bool_()),
    ("attr_trust", pa.string()), ("period", pa.string()), ("property_type", pa.string()),
])
PROPERTIES = pa.schema([
    ("id", pa.string()), ("flag_sqft_implausible", pa.bool_()), ("square_footage", pa.int64()),
    ("lot_size", pa.int64()), ("bedrooms", pa.int64()), ("bathrooms", pa.float64()), ("year_built", pa.int64()),
    ("latitude", pa.float64()), ("longitude", pa.float64()), ("formatted_address", pa.string()),
])


def test_hedonic_sample_has_month_and_trust(con):
    build_regions(con)
    clean_table(con, "sales", SALES, [
        {"property_id": "a", "sale_date": date(2022, 7, 19), "sale_price": 300_000, "county_fips_final": "51013",
         "zip_code": "22201", "is_market_sale": True, "attr_trust": "confirmed", "period": "2020_2024",
         "property_type": "Single Family"},
    ])
    clean_table(con, "properties", PROPERTIES, [
        {"id": "a", "flag_sqft_implausible": False, "square_footage": 1500, "lot_size": 5000, "bedrooms": 3,
         "bathrooms": 2.0, "year_built": 1990, "latitude": 38.88, "longitude": -77.1,
         "formatted_address": "1 Test St, Arlington, VA 22201"},
    ])
    s = hedonic_sample(con)
    assert pd.Timestamp(s.loc[0, "sale_month"]) == pd.Timestamp(2022, 7, 1) and s.loc[0, "attr_trust"] == "confirmed"
    assert (s.loc[0, "latitude"], s.loc[0, "longitude"]) == (38.88, -77.1)
    assert s.loc[0, "formatted_address"] == "1 Test St, Arlington, VA 22201"


# Neighborhood features ----------------------------------------------------------------------------

def test_no_price_variable_in_neighborhood_features():
    used = {v.lstrip("-") for num, den in NEIGHBORHOOD_FEATURES.values() for v in num + (den or [])}
    assert not used & PRICE_VARIABLES
    assert {"B25077_001", "B25064_001", "B25071_001", "B25070_001", "B25070_011"} <= PRICE_VARIABLES


@pytest.fixture
def hood_con():
    c = duckdb.connect()
    counts = {"B25024_001": 100, "B25024_002": 50, "B25024_003": 30, "B25024_004": 5, "B25024_005": 5,
              "B25024_006": 2, "B25024_007": 2, "B25024_008": 2, "B25024_009": 2, "B25024_010": 2,
              "B08303_001": 200, "B08303_011": 10, "B08303_012": 6, "B08303_013": 4,
              "B23025_001": 1000, "B23025_002": 600, "B25001_001": 500}
    clean_table(c, "acs", CLEAN_ACS, [acs("22201", v, e, 1) for v, e in counts.items()])
    yield c
    c.close()


def test_new_shares_computed(hood_con):
    f = acs_features(hood_con, 2024, "zcta", max_cv=None, features=NEIGHBORHOOD_FEATURES).loc["22201"]
    assert f.attached_share == pytest.approx(0.30) and f.small_multi_share == pytest.approx(0.10)
    assert f.large_multi_share == pytest.approx(0.08) and f.mobile_home_share == pytest.approx(0.02)
    assert f.commute_45plus_share == pytest.approx(0.10) and f.commute_60plus_share == pytest.approx(0.05)
    assert f.labor_force_share == pytest.approx(0.60) and f.housing_units == 500


def test_acs_features_default_unchanged(hood_con):
    assert list(acs_features(hood_con, 2024, "zcta").columns) == list(ACS_FEATURES)


def test_fill_missing():
    f = pd.DataFrame({"x": [1.0, np.nan, 3.0, np.nan, 10.0], "y": [1.0, 2.0, 3.0, 4.0, 5.0]})
    g = pd.Series(["A", "A", "A", "B", "C"])
    assert fill_missing(f, g, "drop").index.tolist() == [0, 2, 4]
    filled = fill_missing(f, g, "group_median")
    assert filled.loc[1, "x"] == 2.0          # group A's median
    assert filled.loc[3, "x"] == 3.0          # group B has no x: the column median
    with pytest.raises(ValueError):
        fill_missing(f, g, "mean")


# PCA ----------------------------------------------------------------------------------------------

def two_factor(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f1, f2 = rng.normal(size=n), rng.normal(size=n)
    cols = {f"a{i}": f1 * w + rng.normal(0, 0.1, n) for i, w in enumerate((1.0, 0.8, -0.9))}
    cols |= {f"b{i}": 5 + f2 * w + rng.normal(0, 0.1, n) for i, w in enumerate((2.0, 1.5, 1.0))}
    return pd.DataFrame(cols)


def test_pca_recovers_two_factors():
    p = fit_pca(two_factor(), 2)
    assert p.explained.sum() > 0.9 and list(p.loadings.columns) == ["PC1", "PC2"]


def test_pca_scores_unit_sd_and_project_matches():
    X = two_factor()
    for rotate in (False, True):
        p = fit_pca(X, 2, rotate=rotate)
        s = project(X, p)
        assert s.std(ddof=0).tolist() == pytest.approx([1.0, 1.0])
        assert abs(np.corrcoef(s.PC1, s.PC2)[0, 1]) < 1e-8


def test_pca_rotation_keeps_total_explained():
    X = two_factor()
    assert fit_pca(X, 2, rotate=True).explained.sum() == pytest.approx(fit_pca(X, 2).explained.sum())


def test_pca_rotated_loadings_have_simple_structure():
    L = fit_pca(two_factor(), 2, rotate=True).loadings.abs()
    # each a-feature loads on one component, each b-feature on the other
    assert L.loc[["a0", "a1", "a2"]].idxmax(axis=1).nunique() == 1
    assert L.loc[["b0", "b1", "b2"]].idxmax(axis=1).nunique() == 1
    assert L.loc["a0"].idxmax() != L.loc["b0"].idxmax()


def test_pca_sign_convention_stable():
    X = two_factor()
    a, b = fit_pca(X, 2), fit_pca(X.sample(frac=1, random_state=1), 2)  # row-shuffled copy
    pd.testing.assert_frame_equal(a.loadings, b.loadings, atol=1e-8)
    for pc in a.loadings:  # each component's largest-|loading| feature is positive
        assert a.loadings[pc].loc[a.loadings[pc].abs().idxmax()] > 0


def test_varimax_recovers_simple_structure():
    simple = np.array([[0.9, 0], [0.8, 0], [0.7, 0], [0, 0.9], [0, 0.8], [0, 0.7]])
    t = np.radians(30)
    rotated = simple @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    got = varimax(rotated)
    assert np.allclose(np.sort(np.abs(got), axis=1), np.sort(np.abs(simple), axis=1), atol=1e-3)


def test_pca_loadings_are_feature_score_correlations():
    X = two_factor()
    for rotate in (False, True):
        p = fit_pca(X, 2, rotate=rotate)
        s = project(X, p)
        corr = pd.DataFrame({pc: [np.corrcoef(X[f], s[pc])[0, 1] for f in X] for pc in s}, index=X.columns)
        pd.testing.assert_frame_equal(p.loadings, corr, atol=1e-8)


def test_pca_rotated_components_ordered_by_variance():
    # random group structures with correlated factors: varimax returns the components out of variance order in
    # about a fifth of them (often with 3 components); fit_pca must reorder
    for seed in range(40):
        rng = np.random.default_rng(seed)
        p, k = rng.integers(4, 9), rng.integers(2, 4)
        F = rng.normal(size=(500, k))
        F[:, 1:] += rng.uniform(0, 1) * F[:, [0]]
        W = np.zeros((p, k))
        W[np.arange(p), rng.integers(0, k, p)] = rng.uniform(0.3, 1.5, p)
        X = pd.DataFrame(F @ W.T + rng.normal(0, 0.4, (500, p)), columns=[f"x{i}" for i in range(p)])
        e = fit_pca(X, int(k), rotate=True).explained
        assert np.all(np.diff(e) <= 1e-12), seed



# Weighted fits and stage 2 ------------------------------------------------------------------------

def test_wls_matches_ols_with_equal_weights():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"const": 1.0, "x": rng.normal(size=200)})
    y = pd.Series(1 + 2 * X.x + rng.normal(0, 0.5, 200))
    f = wls(y, X, pd.Series(np.ones(200)))
    beta, *_ = np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)
    assert f.coef.to_numpy() == pytest.approx(beta) and f.n == 200
    assert f.r2 == pytest.approx(1 - np.sum(f.resid ** 2) / np.sum((y - y.mean()) ** 2))


def test_wls_weights_change_the_fit():
    # two groups with different lines; heavy weight on group b pulls the fit to b's line
    X = pd.DataFrame({"const": 1.0, "x": np.tile([0.0, 1.0], 50)})
    y = pd.Series(np.where(np.arange(100) < 50, 1 + X.x, 3 + 3 * X.x))
    w = pd.Series(np.where(np.arange(100) < 50, 1e-6, 1.0))
    assert wls(y, X, w).coef["x"] == pytest.approx(3.0, abs=1e-3)


def test_wls_cluster_se_not_below_hc1():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"const": 1.0, "x": rng.normal(size=300)})
    y = pd.Series(1 + 0.5 * X.x + rng.normal(0, 1, 300))
    w = pd.Series(rng.uniform(0.5, 2, 300))
    clusters = pd.Series(np.repeat(np.arange(30), 10))
    f = wls(y, X, w, clusters)
    sw = np.sqrt(w.to_numpy())
    hc1, _ = _robust_cov(X.to_numpy() * sw[:, None], f.resid.to_numpy() * sw, clusters.to_numpy(), 0)
    assert (f.se.to_numpy() >= np.sqrt(np.diag(hc1)) - 1e-12).all()


def meta_data(n: int, tau: float, seed: int, noise_scale: float = 1.0) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    se = rng.uniform(0.02, 0.2, n)
    y = 1 + 2 * x + rng.normal(0, tau, n) + rng.normal(0, 1, n) * se * noise_scale if tau else \
        1 + 2 * x + rng.normal(0, 1, n) * se * noise_scale
    return pd.Series(y), pd.Series(se), pd.DataFrame({"const": 1.0, "x": x})


def test_residual_tau_recovers_known_spread():
    y, se, X = meta_data(800, 0.1, seed=2)
    assert residual_tau(y, se, X) == pytest.approx(0.1, rel=0.15)


def test_residual_tau_zero_when_noise_explains_scatter():
    y, se, X = meta_data(800, 0.0, seed=3, noise_scale=0.5)  # scatter smaller than the stated SEs
    assert residual_tau(y, se, X) == 0.0


def zip_table(n_zips: int = 600, n_pdcs: int = 20, seed: int = 0, tau: float = 0.05) -> pd.DataFrame:
    """Zips whose effect is 0.2 * PC1 + 0 * PC2 + a PDC effect + true spread tau + estimation noise se."""
    rng = np.random.default_rng(seed)
    pdc = rng.integers(0, n_pdcs, n_zips)
    pdc_effect = rng.normal(0, 0.1, n_pdcs)
    se = rng.uniform(0.01, 0.1, n_zips)
    pc1, pc2 = rng.normal(size=n_zips), rng.normal(size=n_zips)
    effect = 0.2 * pc1 + pdc_effect[pdc] + rng.normal(0, tau, n_zips) + rng.normal(0, 1, n_zips) * se
    return pd.DataFrame({"zip_code": [f"2{i:04d}" for i in range(n_zips)], "effect": effect, "se": se,
                         "n": np.round(0.5 / se ** 2).astype(int), "pdc_name": [f"P{p}" for p in pdc],
                         "county_fips": [f"51{p:02d}{rng.integers(0, 3)}" for p in pdc], "PC1": pc1, "PC2": pc2})


def test_stage2_recovers_component_effect():
    f = fit_stage2(zip_table(), ["PC1", "PC2"])
    assert f.fit.coef["PC1"] == pytest.approx(0.2, abs=0.02) and abs(f.fit.coef["PC2"]) < 3 * f.fit.se["PC2"]
    assert f.tau == pytest.approx(0.05, rel=0.3) and f.n_dropped == 0 and f.fit.n == 600
    assert not any(c.startswith("P") and c not in ("PC1", "PC2") for c in fit_stage2(zip_table(), ["PC1"], group=None).fit.coef.index)


def test_stage2_drops_zips_without_se():
    z = zip_table()
    z.loc[[0, 1], "se"] = np.nan
    z.loc[2, "PC1"] = np.nan
    f = fit_stage2(z, ["PC1"])
    assert f.n_dropped == 3 and f.fit.n == 597 and np.isfinite(f.fit.coef).all()


def test_location_split_sums_to_one():
    for weight in ("sales", "precision"):
        s = location_split(zip_table(), ["PC1"], weight=weight)
        assert set(s.index) == {"neighborhood", "group", "local"}
        assert s.shapley.sum() == pytest.approx(1.0)
        assert s.loc["neighborhood", "shapley"] > 0.3  # PC1 carries most of the spread here
    with pytest.raises(ValueError):
        location_split(zip_table(), ["PC1"], weight="area")


def test_wls_r2_is_weighted():
    # group a lies exactly on a line, group b is noise; with b weighted ~0 the fit explains everything
    rng = np.random.default_rng(4)
    x = rng.normal(size=200)
    noisy = np.arange(200) >= 100
    y = pd.Series(np.where(noisy, rng.normal(0, 5, 200), 1 + 2 * x))
    X = pd.DataFrame({"const": 1.0, "x": x})
    assert wls(y, X, pd.Series(np.where(noisy, 1e-9, 1.0))).r2 == pytest.approx(1.0, abs=1e-6)
    assert wls(y, X, pd.Series(np.ones(200))).r2 < 0.5


def test_residual_tau_uses_each_estimates_own_se():
    # very uneven SEs: an equation that ignored them would misstate the spread badly
    rng = np.random.default_rng(5)
    n = 3000
    x, se = rng.normal(size=n), rng.uniform(0.01, 0.5, n)
    y = pd.Series(1 + 2 * x + rng.normal(0, 0.1, n) + rng.normal(0, 1, n) * se)
    assert residual_tau(y, pd.Series(se), pd.DataFrame({"const": 1.0, "x": x})) == pytest.approx(0.1, rel=0.2)


def test_residual_tau_counts_parameters():
    # 150 groups of 3: a third of the degrees of freedom go to group effects, and must not be counted as spread
    rng = np.random.default_rng(6)
    g = np.repeat(np.arange(150), 3)
    se = rng.uniform(0.01, 0.03, len(g))
    y = pd.Series(rng.normal(0, 1, 150)[g] + rng.normal(0, 0.1, len(g)) + rng.normal(0, 1, len(g)) * se)
    X = pd.get_dummies(pd.Series(g), prefix="g", dtype=float)
    assert residual_tau(y, pd.Series(se), X) == pytest.approx(0.1, rel=0.15)


def test_stage2_weights_include_tau():
    z = zip_table(tau=0.08)
    f = fit_stage2(z, ["PC1"])
    X = pd.concat([pd.DataFrame({"const": 1.0}, index=z.index), z[["PC1"]],
                   pd.get_dummies(z.pdc_name, prefix="pdc_name", drop_first=True, dtype=float)], axis=1)
    expected = wls(z.effect, X, 1 / (z.se ** 2 + f.tau ** 2), z.county_fips)
    assert f.tau > 0.05
    pd.testing.assert_series_equal(f.fit.coef, expected.coef)


def test_location_split_sales_weights_use_sales():
    # equal sales everywhere: the sales-weighted split equals the unweighted one, whatever the SEs
    z = zip_table().assign(n=100)
    s = location_split(z, ["PC1"], weight="sales")
    y = z.effect.to_numpy()

    def r2(cols):
        X = np.column_stack([np.ones(len(z)), *cols])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return 1 - np.sum((y - X @ b) ** 2) / np.sum((y - y.mean()) ** 2)

    dummies = list(pd.get_dummies(z.pdc_name, drop_first=True, dtype=float).to_numpy().T)
    both = r2([z.PC1.to_numpy(), *dummies])
    assert s.loc["local", "shapley"] == pytest.approx(1 - both)
    hood = 0.5 * (r2([z.PC1.to_numpy()]) + both - r2(dummies))
    assert s.loc["neighborhood", "shapley"] == pytest.approx(hood)



# Growth meta-regression ---------------------------------------------------------------------------

def county_table(seed: int, slopes=(0.05, -0.03), tau: float = 0.03, n: int = 130) -> pd.DataFrame:
    """Counties whose true log growth is 0.35 + slopes . (x1, x2) + spread tau, estimated with noise own_se.
    `own` and `own_se` are in growth units, as prices.shrunk_growth reports them."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    se_log = rng.uniform(0.01, 0.2, n)
    log_g = 0.35 + slopes[0] * x1 + slopes[1] * x2 + rng.normal(0, tau, n) + rng.normal(0, 1, n) * se_log
    own = np.expm1(log_g)
    return pd.DataFrame({"county_fips": [f"51{i:03d}" for i in range(n)],
                         "pdc_name": [f"P{i % 21}" for i in range(n)], "own": own, "own_se": se_log * (1 + own),
                         "growth": rng.uniform(-5, 5, n), "x1": x1, "x2": x2})


def test_meta_regression_recovers_slopes():
    f = meta_regression(county_table(seed=0), ["x1", "x2"])
    assert abs(f.fit.coef["x1"] - 0.05) < 2 * f.fit.se["x1"] and abs(f.fit.coef["x2"] + 0.03) < 2 * f.fit.se["x2"]
    assert f.n == 130 and list(f.fit.coef.index) == ["const", "x1", "x2"]


def test_meta_regression_interval_coverage():
    covered = 0
    for seed in range(200):
        f = meta_regression(county_table(seed=100 + seed), ["x1", "x2"])
        covered += abs(f.fit.coef["x1"] - 0.05) <= 1.96 * f.fit.se["x1"]
    assert 0.90 <= covered / 200 <= 0.99


def test_meta_regression_uses_own_not_shrunk():
    c = county_table(seed=1)
    a = meta_regression(c, ["x1"])
    b = meta_regression(c.assign(growth=0.0), ["x1"])
    pd.testing.assert_series_equal(a.fit.coef, b.fit.coef)


def test_meta_regression_converts_to_log_growth():
    # no noise and no spread: the log-scale slopes come back exactly
    c = county_table(seed=2, tau=0.0)
    c["own"] = np.expm1(0.35 + 0.05 * c.x1 - 0.03 * c.x2)
    f = meta_regression(c, ["x1", "x2"])
    assert f.fit.coef["x1"] == pytest.approx(0.05, abs=1e-10) and f.tau == 0.0


def test_meta_regression_drops_missing_rows():
    c = county_table(seed=3)
    c.loc[[0, 1], "own"] = np.nan
    c.loc[2, "x1"] = np.nan
    assert meta_regression(c, ["x1", "x2"]).n == 127


def test_meta_regression_weighting_beats_equal_weights():
    # SEs from 0.01 to 0.2: precision weights should give a visibly less variable slope than equal weights
    weighted, equal = [], []
    for seed in range(60):
        c = county_table(seed=500 + seed)
        weighted.append(meta_regression(c, ["x1"]).fit.coef["x1"])
        X = pd.DataFrame({"const": 1.0, "x1": c.x1})
        equal.append(wls(np.log1p(c.own), X, pd.Series(np.ones(len(c)))).coef["x1"])
    assert np.std(weighted) < 0.8 * np.std(equal)



# Robustness helpers -------------------------------------------------------------------------------

def flex_sales(n: int = 20000, seed: int = 0, growth: float = 0.30, new_premium: float = 0.30,
               age_step: float = -0.25, slope_2024: float = 0.8, min_age_2024: int = 10,
               centre: float = 7.4, size_shift_2024: float = 0.0) -> pd.DataFrame:
    """Sales in 8 zips: log price = year effect (2020 -> 2024 log growth ln(1 + growth), linear in between) +
    slope x (log_sqft - centre) (slope 0.8, or slope_2024 in 2024) + log(1 + new_premium) for homes under 10 +
    log(1 + age_step) for homes 50+ + zip + noise. By default 2024 sells no homes under 10 (ages 10-100 against
    0-100), so an age effect fitted with the wrong shape leaks into growth. 2024's homes are size_shift_2024
    larger in log sqft."""
    rng = np.random.default_rng(seed)
    year = rng.integers(2020, 2025, n)
    zip_code = rng.choice([f"z{i}" for i in range(8)], n)
    age = np.where(year == 2024, rng.integers(min_age_2024, 101, n), rng.integers(0, 101, n))
    log_sqft = rng.normal(7.4, 0.3, n) + np.where(year == 2024, size_shift_2024, 0.0)
    slope = np.where(year == 2024, slope_2024, 0.8)
    zip_effect = pd.Series(rng.normal(0, 0.2, 8), index=[f"z{i}" for i in range(8)])[zip_code].to_numpy()
    log_price = ((year - 2020) / 4 * np.log1p(growth) + slope * (log_sqft - centre) + np.log1p(new_premium) * (age < 10)
                 + np.log1p(age_step) * (age >= 50) + zip_effect + rng.normal(0, 0.05, n))
    return pd.DataFrame({"year": year, "zip_code": zip_code, "property_type": "Single Family", "log_price": log_price,
                         "log_sqft": log_sqft, "log_lot": rng.normal(8.5, 0.5, n), "bedrooms": rng.integers(1, 7, n),
                         "bathrooms": rng.choice([1.0, 2.0, 3.0], n), "age": age})


def test_flexible_growth_fixes_misspecified_age():
    df = flex_sales()
    g, se = flexible_growth(df)
    assert abs(g - 0.30) < 2 * se
    assert abs(fit_hedonic(df, "full").growth()[0] - 0.30) > 2 * se  # age + age^2 can't fit the step


def test_flexible_growth_year_slopes_for_2020_house():
    # the size slope falls from 0.8 to 0.6 in 2024: the 2020 average house's change is the year term plus
    # (0.6 - 0.8) x its log sqft above the pivot (7.0, below the typical home, so the slope change matters)
    df = flex_sales(seed=1, new_premium=0.0, age_step=0.0, slope_2024=0.6, min_age_2024=0, centre=7.0,
                    size_shift_2024=-0.2)
    true = np.expm1(np.log1p(0.30) - 0.2 * (df.loc[df.year == 2020, "log_sqft"].mean() - 7.0))
    g, se = flexible_growth(df, year_slopes=True)
    assert abs(g - true) < 2 * se
    assert abs(flexible_growth(df)[0] - true) > 2 * se  # one slope misreads it once 2024's homes are smaller


def test_flexible_growth_year_slopes_needs_every_2020_age_bin_in_2024():
    # 2024 sold no homes under 10: their 2024 effect isn't identified, so neither is the average 2020 home's
    with pytest.raises(ValueError, match="age"):
        flexible_growth(flex_sales(seed=2), year_slopes=True)


def test_flexible_growth_raises_without_2024():
    with pytest.raises(ValueError, match="2024"):
        flexible_growth(flex_sales().query("year < 2024"))


def random_walk(n: int = 60, q: float = 0.0004, noise: float = 0.02, seed: int = 0):
    rng = np.random.default_rng(seed)
    truth = np.cumsum(rng.normal(0.005, np.sqrt(q), n))
    y = pd.Series(truth + rng.normal(0, noise, n))
    return truth, y, pd.Series(np.full(n, noise))


def test_local_level_smooth_beats_raw():
    wins = 0
    for seed in range(20):
        truth, y, se = random_walk(seed=seed)
        s = local_level_smooth(y, se)
        assert list(s.columns) == ["level", "level_se"] and (s.level_se > 0).all()
        wins += np.sqrt(np.mean((s.level - truth) ** 2)) < np.sqrt(np.mean((y - truth) ** 2))
    assert wins >= 18


def test_local_level_flat_truth():
    _, y, se = random_walk(q=0.0, seed=1)
    y = y - np.arange(len(y)) * 0.005  # remove the drift: a constant level plus noise
    s = local_level_smooth(y, se)
    assert np.ptp(s.level) < 0.25 * np.ptp(y)


def test_local_level_handles_a_missing_month_and_a_known_base():
    truth, y, se = random_walk(seed=2)
    y[30], se[0], y[0] = np.nan, 0.0, truth[0]  # a month with no estimate; the base month known exactly
    s = local_level_smooth(y, se)
    assert np.isfinite(s.level).all() and s.level[0] == pytest.approx(truth[0]) and s.level_se[0] == pytest.approx(0)


def test_flexible_growth_se_never_below_hc1(monkeypatch):
    import src.analysis.drivers as drivers
    original = drivers._robust_cov
    df = flex_sales(seed=3)
    monkeypatch.setattr(drivers, "_robust_cov", lambda *a: (original(*a)[0], None))  # HC1 only
    se_hc1 = flexible_growth(df)[1]
    monkeypatch.setattr(drivers, "_robust_cov", lambda *a: (original(*a)[0], original(*a)[0] / 4))  # CR1 smaller
    assert flexible_growth(df)[1] == pytest.approx(se_hc1)


def test_local_level_smoother_uses_both_sides():
    # an interior month is informed by months on both sides, the last month only by earlier ones
    truth, y, se = random_walk(seed=4)
    s = local_level_smooth(y, se)
    assert s.level_se.iloc[30] < 0.9 * s.level_se.iloc[-1]


def test_stage1_house_cov_for_combined_effects():
    # the age curve needs cov(age, age2): cov covers the house terms, is symmetric, and its diagonal is the
    # clustered variance, which the reported SE never undercuts
    df, _, _ = stage1_sales(seed=9)
    fit = fit_stage1(df)
    assert list(fit.cov.index) == list(fit.coef.index) == list(fit.cov.columns)
    assert np.allclose(fit.cov, fit.cov.T)
    assert (np.sqrt(np.diag(fit.cov)) <= fit.se.to_numpy() + 1e-12).all()
    assert fit.cov.loc["age", "age2"] != 0
    assert fit_stage1(df, blocks={"location"}).cov.empty


def test_stage1_effect_centre_restores_zip_levels():
    # predictions need the constant the zip effects were centred on: house part + centre + effect = zip mean
    df, _, _ = stage1_sales(seed=10)
    fit = fit_stage1(df, blocks={"house", "location"})
    X = _design(df, "features").drop(columns="const")[fit.coef.index]
    u = df.log_price - X.to_numpy() @ fit.coef.to_numpy()
    z = fit.zip_effects.set_index("zip_code")
    assert np.allclose(z.effect + fit.effect_centre, u.groupby(df.zip_code).mean()[z.index])
    assert np.isnan(fit_stage1(df, blocks={"house", "time"}).effect_centre)



def test_hedonic_sample_is_ordered(con):
    # DuckDB's parallel scans return rows in any order; downstream folds and LightGBM bins depend on order
    build_regions(con)
    rows = [{"property_id": pid, "sale_date": date(2022, m, 1), "sale_price": 300_000, "county_fips_final": "51013",
             "zip_code": "22201", "is_market_sale": True, "attr_trust": "confirmed", "period": "2020_2024",
             "property_type": "Single Family"} for pid, m in (("c", 5), ("a", 9), ("b", 1), ("a", 2))]
    clean_table(con, "sales", SALES, rows)
    clean_table(con, "properties", PROPERTIES, [
        {"id": pid, "flag_sqft_implausible": False, "square_footage": 1500, "lot_size": 5000, "bedrooms": 3,
         "bathrooms": 2.0, "year_built": 1990} for pid in "abc"])
    s = hedonic_sample(con)
    assert list(zip(s.property_id, pd.to_datetime(s.sale_month).dt.month)) == [("a", 2), ("a", 9), ("b", 1), ("c", 5)]
