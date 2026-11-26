import numpy as np
import pandas as pd
import pytest

from src.analysis.drivers import fit_stage1
from src.analysis.model import (
    INDEX_COLUMNS, Baseline, crossfit_index, fit_baseline, forecast_index, index_lookup, pdc_index, predict_baseline,
    target, zip_effect_for,
)

MONTHS = pd.date_range("2020-01-01", "2024-12-01", freq="MS")


def market_sales(per_pdc: dict[str, int], seed: int = 0, noise: float = 0.05, months=MONTHS,
                 regions: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Sales in several PDCs, each with its own true monthly market path. log price = path(PDC, month) +
    0.8 * log_sqft + zip effect + noise; other features random. Returns the sales and each PDC's true path."""
    rng = np.random.default_rng(seed)
    regions = regions or {}
    frames, paths = [], {}
    for p, n in per_pdc.items():
        path = pd.Series(np.cumsum(rng.normal(0.006, 0.01, len(months))), index=months)
        paths[p] = path
        zips = [f"{p}-z{i}" for i in range(8)]
        zip_effect = pd.Series(rng.normal(0, 0.2, len(zips)), index=zips)
        month = rng.choice(months, n)
        z = rng.choice(zips, n)
        log_sqft = rng.normal(7.4, 0.3, n)
        frames.append(pd.DataFrame({
            "pdc_name": p, "region": regions.get(p, "R1"), "zip_code": z, "sale_month": month,
            "year": pd.DatetimeIndex(month).year, "property_type": "Single Family",
            "log_price": path[month].to_numpy() + 0.8 * log_sqft + zip_effect[z].to_numpy() + rng.normal(0, noise, n),
            "log_sqft": log_sqft, "log_lot": rng.normal(8.5, 0.5, n), "bedrooms": rng.integers(1, 7, n),
            "bathrooms": rng.choice([1.0, 2.0, 3.0], n), "age": rng.integers(0, 100, n),
        }))
    return pd.concat(frames, ignore_index=True), paths


def test_pdc_index_recovers_true_path():
    sales, paths = market_sales({"A": 3000, "B": 3000})
    idx = pdc_index(sales, min_sales=500)
    assert list(idx.columns) == INDEX_COLUMNS and set(idx.source) == {"PDC"}
    for p, true in paths.items():
        lv = idx[idx.pdc_name == p].set_index("sale_month").level.reindex(MONTHS)
        # compared up to a constant: the first month's own noise shifts the whole path, and a constant per PDC
        # washes out of the time-adjusted price (the zip effects absorb it)
        assert np.abs((lv - lv.mean()) - (true - true.mean())).max() < 0.02


def test_thin_pdc_falls_back_to_region():
    sales, _ = market_sales({"A": 3000, "thin": 200})
    idx = pdc_index(sales, min_sales=500)
    assert (idx[idx.pdc_name == "thin"].source == "region").all()
    assert (idx[idx.pdc_name == "A"].source == "PDC").all()


def test_target_subtracts_the_sales_month_level():
    sales, _ = market_sales({"A": 2000})
    idx = pdc_index(sales, min_sales=500)
    lv = index_lookup(sales, idx)
    assert lv.notna().all() and lv.index.equals(sales.index)
    pd.testing.assert_series_equal(target(sales, idx), sales.log_price - lv, check_names=False)


def split(sales):
    test = sales.year == 2024
    return sales[~test], sales[test]


def test_crossfit_index_excludes_own_price():
    sales, _ = market_sales({"A": 4000}, seed=1)
    train, test = split(sales)
    base = crossfit_index(train, test, min_sales=500, k=5, seed=0)
    one = test.index[0]
    bumped = test.copy()
    bumped.loc[one, "log_price"] += 5.0
    after = crossfit_index(train, bumped, min_sales=500, k=5, seed=0)
    assert after[one] == pytest.approx(base[one], abs=1e-12)  # its own fold never saw its price
    same_month = test.index[(test.sale_month == test.loc[one, "sale_month"]) & (test.index != one)]
    assert (after[same_month] - base[same_month]).abs().max() > 1e-6  # other folds did


def test_crossfit_index_month_without_other_fold_sales():  # Review Focus 3
    sales, _ = market_sales({"A": 4000}, seed=2)
    train, test = split(sales)
    dec = test.sale_month == pd.Timestamp("2024-12-01")
    test = pd.concat([test[~dec], test[dec].iloc[:1]])  # one December sale: no other fold has December
    vals = crossfit_index(train, test, min_sales=500, k=5, seed=0)
    assert np.isfinite(vals).all()


def test_forecast_level_and_drift():
    months = pd.date_range("2020-01-01", "2023-12-01", freq="MS")
    idx = pd.DataFrame({"pdc_name": "A", "sale_month": months, "level": 0.01 * np.arange(len(months)),
                        "level_se": 0.001, "source": "PDC"})
    ahead = list(pd.date_range("2024-01-01", "2024-12-01", freq="MS"))
    last = 0.01 * (len(months) - 1)
    lvl = forecast_index(idx, ahead, "level").set_index("sale_month").level
    assert np.allclose(lvl, last)
    drift = forecast_index(idx, ahead, "drift").set_index("sale_month").level
    assert np.allclose(drift, last + 0.01 * np.arange(1, 13))
    with pytest.raises(ValueError):
        forecast_index(idx, ahead, "trend")


def test_forecast_drift_uses_the_last_12_months():
    months = pd.date_range("2020-01-01", "2023-12-01", freq="MS")
    level = np.r_[0.05 * np.arange(36), 0.05 * 35 + 0.01 * np.arange(1, 13)]  # steep early, gentle last year
    idx = pd.DataFrame({"pdc_name": "A", "sale_month": months, "level": level, "level_se": 0.001, "source": "PDC"})
    drift = forecast_index(idx, [pd.Timestamp("2024-01-01")], "drift").level.iloc[0]
    assert drift == pytest.approx(level[-1] + 0.01)



# The regression predictor ------------------------------------------------------------------------

def zip_world(seed: int = 0, n_zips: int = 120, noise: float = 0.1):
    """Zips in 6 PDCs with two components; a zip's effect = 0.2 * PC1 + PDC effect + spread 0.05. Sales:
    y* = 0.8 * log_sqft + zip effect + noise, with zip sizes from 3 to ~300 (one zip of 3,000)."""
    rng = np.random.default_rng(seed)
    zips = pd.DataFrame({"zip_code": [f"2{i:04d}" for i in range(n_zips)], "pdc_name": [f"P{i % 6}" for i in range(n_zips)],
                         "county_fips": [f"51{i % 12:03d}" for i in range(n_zips)],
                         "PC1": rng.normal(size=n_zips), "PC2": rng.normal(size=n_zips)})
    pdc_eff = pd.Series(rng.normal(0, 0.1, 6), index=[f"P{i}" for i in range(6)])
    zips["true"] = 0.2 * zips.PC1 + zips.pdc_name.map(pdc_eff) + rng.normal(0, 0.05, n_zips)
    sizes = np.r_[3, 3000, rng.integers(20, 300, n_zips - 2)]
    rows = []
    for (_, z), n in zip(zips.iterrows(), sizes):
        log_sqft = rng.normal(7.4, 0.3, n)
        rows.append(pd.DataFrame({"zip_code": z.zip_code, "pdc_name": z.pdc_name, "property_type": "Single Family",
                                  "log_sqft": log_sqft, "log_lot": rng.normal(8.5, 0.5, n), "bedrooms": rng.integers(1, 7, n),
                                  "bathrooms": rng.choice([1.0, 2.0, 3.0], n), "age": rng.integers(0, 100, n),
                                  "y_star": 0.8 * log_sqft + z.true + rng.normal(0, noise, n)}))
    return pd.concat(rows, ignore_index=True), zips


def test_baseline_recovers_synthetic_prices():
    sales, zips = zip_world()
    train = sales.sample(frac=0.8, random_state=0)
    test = sales.drop(train.index)
    m = fit_baseline(train, train.y_star, zips, ["PC1", "PC2"])
    assert isinstance(m, Baseline) and m.coef["log_sqft"] == pytest.approx(0.8, abs=0.02)
    rmse = np.sqrt(np.mean((predict_baseline(m, test, zips) - test.y_star) ** 2))
    assert rmse < 1.2 * 0.1


def test_zip_effects_shrink_toward_stage2():
    sales, zips = zip_world(seed=1)
    m = fit_baseline(sales, sales.y_star, zips, ["PC1", "PC2"])
    raw = fit_stage1(sales.assign(log_price=sales.y_star), blocks={"house", "location"}).zip_effects.set_index("zip_code").effect
    small, big = zips.zip_code[0], zips.zip_code[1]   # 3 sales and 3,000 sales
    s2 = zip_effect_for(m, zips.set_index("zip_code").loc[[small, big]].reset_index(), zips, use_own=False)
    assert abs(m.zip_effect[small] - s2.iloc[0]) < abs(raw[small] - s2.iloc[0])
    assert abs(m.zip_effect[big] - raw[big]) < 0.01


def test_predict_unseen_zip_uses_stage2():  # Review Focus 1
    sales, zips = zip_world(seed=2)
    unseen = zips.zip_code.iloc[-1]
    m = fit_baseline(sales[sales.zip_code != unseen], sales.y_star[sales.zip_code != unseen], zips, ["PC1", "PC2"])
    z = zips.set_index("zip_code").loc[unseen]
    c = m.stage2.fit.coef
    expected = c["const"] + c["PC1"] * z.PC1 + c["PC2"] * z.PC2 + c.get(f"pdc_name_{z.pdc_name}", 0.0)
    got = zip_effect_for(m, sales[sales.zip_code == unseen].head(1), zips)
    assert got.iloc[0] == pytest.approx(expected)


def test_predict_missing_components_uses_pdc_mean():
    sales, zips = zip_world(seed=3)
    target_zip = zips.zip_code.iloc[-1]
    zips_gap = zips.copy()
    zips_gap.loc[zips_gap.zip_code == target_zip, "PC1"] = np.nan
    keep = sales.zip_code != target_zip
    m = fit_baseline(sales[keep], sales.y_star[keep], zips_gap, ["PC1", "PC2"])
    pdc = zips.set_index("zip_code").pdc_name[target_zip]
    got = zip_effect_for(m, sales[~keep].head(1), zips_gap)
    assert got.iloc[0] == pytest.approx(m.pdc_effect[pdc])


def test_predict_aligns_design_columns():  # Review Focus 2
    sales, zips = zip_world(seed=4)
    sales["property_type"] = np.where(np.arange(len(sales)) % 2 == 0, "Condo", "Single Family")
    m = fit_baseline(sales, sales.y_star, zips, ["PC1", "PC2"])
    test = sales.head(40).copy()
    test["property_type"] = ["Manufactured"] * 20 + ["Single Family"] * 20   # a type training never saw
    assert np.isfinite(predict_baseline(m, test, zips)).all()
    # rows predicted alone (only single-family homes, so get_dummies sees no condo) match the same rows in a mix
    sf_only = test.iloc[20:]
    pd.testing.assert_series_equal(predict_baseline(m, sf_only, zips), predict_baseline(m, test, zips).iloc[20:])
