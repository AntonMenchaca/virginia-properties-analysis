from datetime import date
from itertools import combinations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.analysis.drivers import BLOCKS, block_r2, fit_stage1, shapley_shares
from src.analysis.prices import _design, _robust_cov, hedonic_sample
from src.build.build_db import build_regions
from tests.factories import clean_table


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
         "bathrooms": 2.0, "year_built": 1990},
    ])
    s = hedonic_sample(con)
    assert pd.Timestamp(s.loc[0, "sale_month"]) == pd.Timestamp(2022, 7, 1) and s.loc[0, "attr_trust"] == "confirmed"
