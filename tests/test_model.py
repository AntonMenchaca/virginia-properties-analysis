import numpy as np
import pandas as pd
import pytest

from src.analysis.model import INDEX_COLUMNS, crossfit_index, forecast_index, index_lookup, pdc_index, target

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
