from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.analysis.prices import fit_repeat_sales, repeat_sale_pairs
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
