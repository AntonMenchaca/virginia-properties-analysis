import numpy as np
import pandas as pd
import pytest

from src.analysis.drivers import fit_stage1
from src.analysis.model import (
    CATEGORICALS, INDEX_COLUMNS, Baseline, crossfit_index, fit_baseline, fit_lgbm, forecast_index, index_lookup,
    MIN_CELL, PII_COLUMNS, aggregate_errors, check_no_pii, flag_training_outliers, lgbm_contributions, lgbm_features, metrics, paired_bootstrap, pdc_index,
    predict_baseline, price_bands, shap_by_area, shap_curves, target, write_export, zip_effect_for,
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
            "property_id": [f"{p}-{i}" for i in range(n)],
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



# LightGBM, metrics, the bootstrap and price bands -------------------------------------------------

def test_metrics_known_values():
    y = pd.Series([12.0, 12.0, 12.0, 12.0])
    r = np.array([0.1, -0.1, 0.2, -0.2])
    m = metrics(y, y + r)
    assert m["rmse"] == pytest.approx(np.sqrt(0.025)) and m["n"] == 4
    assert m["mdape"] == pytest.approx(np.median(np.abs(np.expm1(r))))


def lgbm_sales(n: int = 2000, seed: int = 0, counties=("A", "B")) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    zips = [f"z{i}" for i in range(10)]
    sales = pd.DataFrame({"zip_code": rng.choice(zips, n), "pdc_name": "P1", "county_fips": rng.choice(list(counties), n),
                          "property_type": "Single Family", "log_sqft": rng.normal(7.4, 0.3, n),
                          "log_lot": rng.normal(8.5, 0.5, n), "bedrooms": rng.integers(1, 7, n),
                          "bathrooms": rng.choice([1.0, 2.0, 3.0], n), "age": rng.integers(0, 100, n),
                          "latitude": rng.uniform(36.5, 39.5, n), "longitude": rng.uniform(-83, -76, n)})
    hood = pd.DataFrame({"PC1": rng.normal(size=10)}, index=pd.Index(zips, name="zip_code"))
    return sales, hood


def test_lgbm_learns_a_step_better_than_mean():
    sales, hood = lgbm_sales()
    y = pd.Series(np.where(sales.latitude > 38, 0.5, 0.0) + np.random.default_rng(1).normal(0, 0.05, len(sales)),
                  index=sales.index)
    X, cats = lgbm_features(sales, hood)
    assert set(CATEGORICALS) <= set(cats) and "PC1" in X and "latitude" in X
    fit_rows, val_rows = X.index[:1500], X.index[1500:]
    booster = fit_lgbm(X.loc[fit_rows], y[fit_rows], {"learning_rate": 0.1, "num_leaves": 15, "verbose": -1},
                       X.loc[val_rows], y[val_rows])
    pred = booster.predict(X.loc[val_rows], num_iteration=booster.best_iteration)
    assert np.sqrt(np.mean((pred - y[val_rows]) ** 2)) < 0.5 * y.std()


def test_lgbm_features_unseen_category():  # Review Focus 4
    train, hood = lgbm_sales(counties=("A", "B"))
    test, _ = lgbm_sales(n=50, seed=2, counties=("C",))
    _, cats = lgbm_features(train, hood)
    Xt, _ = lgbm_features(test, hood, cats)
    assert isinstance(Xt.county_fips.dtype, pd.CategoricalDtype)
    assert list(Xt.county_fips.cat.categories) == ["A", "B"] and Xt.county_fips.isna().all()


def test_paired_bootstrap_known_difference():
    rng = np.random.default_rng(3)
    n = 20000
    y = pd.Series(rng.normal(12, 0.5, n))
    a, b = y + rng.normal(0, 0.20, n), y + rng.normal(0, 0.25, n)
    clusters = pd.Series(rng.integers(0, 2000, n))
    bt = paired_bootstrap(y, a, b, clusters, n_boot=300, seed=0)
    lo, hi = bt.loc["rmse_diff", ["lo", "hi"]]
    assert lo < 0.05 < hi and lo > 0
    assert set(bt.index) == {"rmse_a", "rmse_b", "rmse_diff", "rmse_ratio", "mdape_a", "mdape_b", "mdape_diff"}


def test_paired_bootstrap_resamples_clusters():  # Review Focus 5
    rng = np.random.default_rng(4)
    sizes = np.r_[1, 2000, rng.integers(1, 50, 300)]
    clusters = pd.Series(np.repeat(np.arange(len(sizes)), sizes))
    y = pd.Series(np.zeros(len(clusters)))
    shift = rng.normal(0, 0.2, len(sizes))[clusters.to_numpy()]  # errors shared within a cluster
    a, b = y + shift + rng.normal(0, 0.05, len(y)), y + rng.normal(0, 0.05, len(y))
    clustered = paired_bootstrap(y, a, b, clusters, n_boot=300, seed=0)
    rows = paired_bootstrap(y, a, b, pd.Series(np.arange(len(y))), n_boot=300, seed=0)
    width = lambda t: t.loc["rmse_diff", "hi"] - t.loc["rmse_diff", "lo"]
    assert width(clustered) > 2 * width(rows)
    pd.testing.assert_frame_equal(clustered, paired_bootstrap(y, a, b, clusters, n_boot=300, seed=0))


def test_price_bands_use_training_edges():
    train = pd.Series(np.log(np.linspace(100_000, 500_000, 1000)))
    bands = price_bands(train, pd.Series(np.log([90_000, 310_000, 2_000_000])))  # 310k: the 52.5th percentile
    assert list(bands) == ["Q1 (lowest)", "Q3", "Q5 (highest)"]
    # a test year priced entirely above training stays in the top band (test-year quantiles would spread it)
    high = price_bands(train, pd.Series(np.log(np.linspace(600_000, 900_000, 50))))
    assert set(high) == {"Q5 (highest)"}



# Exports and the PII guard -----------------------------------------------------------------------

def test_check_no_pii_rejects_names():
    with pytest.raises(ValueError, match="Owner_Name"):
        check_no_pii(pd.DataFrame({"zip_code": ["22201"], "Owner_Name": ["X"]}))
    check_no_pii(pd.DataFrame({"formatted_address": ["1 Test St"], "latitude": [38.9]}))  # not PII here
    assert "mls_number" in PII_COLUMNS


def test_aggregate_errors_values_and_low_n():
    r_big = np.tile([0.1, -0.1, 0.2], 4)            # 12 sales
    r_small = np.array([0.3, -0.3, 0.0])             # 3 sales
    pred = pd.DataFrame({"zip_code": ["a"] * 12 + ["b"] * 3, "actual": 12.0,
                         "predicted": 12.0 + np.r_[r_big, r_small]})
    out = aggregate_errors(pred, ["zip_code"]).set_index("zip_code")
    assert out.loc["a", "n"] == 12 and out.loc["a", "rmse"] == pytest.approx(np.sqrt(np.mean(r_big ** 2)))
    assert out.loc["a", "mean_residual"] == pytest.approx(r_big.mean())
    assert out.loc["b", "mdape"] == pytest.approx(np.median(np.abs(np.expm1(r_small))))
    assert (not out.loc["a", "low_n"]) and out.loc["b", "low_n"] and MIN_CELL == 10


def test_low_n_boundary_is_strict():
    pred = pd.DataFrame({"zip_code": ["a"] * MIN_CELL, "actual": 1.0, "predicted": 1.0})
    assert not aggregate_errors(pred, ["zip_code"]).low_n.iloc[0]   # exactly MIN_CELL sales is enough


def test_shap_by_area_and_curves():
    shap_vals = pd.DataFrame({"size": [0.1, 0.3, -0.2, 0.0], "age": [-0.1, -0.1, 0.2, 0.2]})
    area = pd.Series(["x", "x", "y", "y"])
    by = shap_by_area(shap_vals, area).set_index(["feature", "area"])
    assert by.loc[("size", "x"), "mean_shap"] == pytest.approx(0.2)
    assert by.loc[("age", "y"), "mean_abs_shap"] == pytest.approx(0.2) and by.loc[("age", "y"), "n"] == 2
    assert by.loc[("size", "y"), "mean_shap"] == pytest.approx(-0.1) and by.loc[("size", "y"), "mean_abs_shap"] == pytest.approx(0.1)
    values = pd.DataFrame({"size": np.linspace(6, 9, 200), "age": np.linspace(0, 100, 200)})
    sv = pd.DataFrame({"size": values["size"] - 7.5, "age": -values["age"] / 100})
    curves = shap_curves(values, sv, pd.Series(["R"] * 200), n_bins=10)
    size = curves[curves.feature == "size"]
    assert size.n.sum() == 200 and size.bin_mid.is_monotonic_increasing
    assert size.mean_shap.is_monotonic_increasing and {"low_n"} <= set(curves.columns)


def test_write_export_refuses_pii(tmp_path):
    with pytest.raises(ValueError):
        write_export(pd.DataFrame({"email": ["a@b.c"]}), "bad", tmp_path)
    assert not (tmp_path / "bad.parquet").exists()
    path = write_export(pd.DataFrame({"zip_code": ["22201"], "rmse": [0.2]}), "ok", tmp_path)
    assert path == tmp_path / "ok.parquet" and pd.read_parquet(path).rmse.iloc[0] == 0.2



def test_flag_training_outliers_without_2024():
    # training years only (no 2024 sales): 40 sales priced 60% below their prediction are flagged
    sales, _ = market_sales({"A": 3000, "B": 3000}, seed=5)
    train = sales[sales.year <= 2023].copy()
    bad = train.index[:40]
    train.loc[bad, "log_price"] += np.log(0.4)
    flag = flag_training_outliers(train)
    assert flag.index.equals(train.index) and flag[bad].all()
    assert flag.drop(bad).mean() < 0.01


def test_fit_lgbm_is_reproducible():
    # the notebook must give the same model every run: multithreaded LightGBM isn't, unless made deterministic
    sales, hood = lgbm_sales(n=6000, seed=7)
    y = pd.Series(np.where(sales.latitude > 38, 0.5, 0.0) + 0.3 * sales.log_sqft
                  + np.random.default_rng(8).normal(0, 0.1, len(sales)), index=sales.index)
    X, _ = lgbm_features(sales, hood)
    params = {"learning_rate": 0.1, "num_leaves": 63, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1}
    a = fit_lgbm(X, y, params, num_boost_round=200).predict(X)
    b = fit_lgbm(X, y, params, num_boost_round=200).predict(X)
    assert np.array_equal(a, b)



def test_crossfit_index_ignores_row_order():
    # folds come from each sale's identity, not its row position, so shuffling the test rows changes nothing
    sales, _ = market_sales({"A": 3000}, seed=6)
    train, test = split(sales)
    a = crossfit_index(train, test, min_sales=500)
    b = crossfit_index(train, test.sample(frac=1, random_state=3), min_sales=500)
    pd.testing.assert_series_equal(a, b.reindex(a.index))



def test_lgbm_contributions_add_up_to_predictions():
    sales, hood = lgbm_sales(n=1500, seed=9)
    y = pd.Series(np.where(sales.latitude > 38, 0.5, 0.0) + 0.3 * sales.log_sqft, index=sales.index)
    X, _ = lgbm_features(sales, hood)
    booster = fit_lgbm(X, y, {"learning_rate": 0.1, "num_leaves": 15}, num_boost_round=50)
    c = lgbm_contributions(booster, X)
    assert list(c.columns) == [*X.columns, "base"] and c.index.equals(X.index)
    assert np.allclose(c.sum(axis=1), booster.predict(X))
    assert c.latitude.abs().mean() > c.bedrooms.abs().mean()   # the step lives in latitude


def test_crossfit_index_keeps_trainings_index_choice():
    # a PDC just under min_sales in training but over it once test sales are added must keep its region's index
    # in the 2024 term, as the training target did; otherwise the two are on different scales
    sales, _ = market_sales({"A": 3000, "B": 1400}, seed=8)
    train, test = split(sales)
    min_sales = int((train.pdc_name == "B").sum()) + 50   # B misses on training alone, passes with test sales
    assert (pd.concat([train, test]).pdc_name == "B").sum() >= min_sales
    vals = crossfit_index(train, test, min_sales=min_sales)
    b = test.pdc_name == "B"
    region_only = crossfit_index(train.assign(pdc_name="R"), test.assign(pdc_name="R"), min_sales=0)
    assert np.allclose(vals[b], region_only[b])          # B's term comes from the region index, as in training
