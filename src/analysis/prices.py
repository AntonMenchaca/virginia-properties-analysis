"""Price growth for Phase 6 (notebooks/06_price_growth.ipynb): repeat-sale pairs and the repeat-sales index.

A repeat-sales index compares each home with itself: the log ratio of its later price over its earlier
price is modeled as the market's change between the two sale years (Bailey, Muth and Nourse 1963). Holding
the home fixed is what keeps the index from being fooled by which homes happened to sell.
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

BASE_YEAR = 2020  # the index is 1 (log 0) in 2020
WINDOW = (2020, 2024)  # later sales must fall in the study window


def repeat_sale_pairs(con: duckdb.DuckDBPyConnection, min_gap_days: int = 183) -> pd.DataFrame:
    """Consecutive pairs of a property's market sales, whose later sale is in 2020-2024, isn't contradicted
    (`attr_trust`: a remodel between the sales would look like growth), and comes at least `min_gap_days`
    after the earlier one. Non-market sales are filtered out before pairing, so a market sale pairs with the
    previous market sale. Homes with implausible square footage are left out. County, PDC, region and zip
    come from the later sale."""
    return con.execute("""
        WITH m AS (
            SELECT s.property_id, s.sale_date, s.sale_price, s.attr_trust, s.county_fips_final, s.zip_code
            FROM clean.sales s
            LEFT JOIN clean.properties p ON p.id = s.property_id
            WHERE s.is_market_sale AND NOT coalesce(p.flag_sqft_implausible, FALSE)
        ),
        o AS (
            SELECT *, lag(sale_date) OVER w AS d1, lag(sale_price) OVER w AS p1
            FROM m WINDOW w AS (PARTITION BY property_id ORDER BY sale_date)
        )
        SELECT o.property_id, o.county_fips_final AS county_fips, r.pdc_name, r.region, o.zip_code,
               o.d1, o.sale_date AS d2, year(o.d1) AS y1, year(o.sale_date) AS y2,
               datediff('day', o.d1, o.sale_date) / 365.25 AS gap_years, ln(o.sale_price / o.p1) AS log_ratio
        FROM o LEFT JOIN main.county_region r ON r.county_fips = o.county_fips_final
        WHERE o.d1 IS NOT NULL AND year(o.sale_date) BETWEEN ? AND ?
          AND coalesce(o.attr_trust, '') <> 'contradicted'
          AND datediff('day', o.d1, o.sale_date) >= ?
        ORDER BY o.property_id, o.sale_date
    """, [*WINDOW, min_gap_days]).df()


@dataclass
class RepeatSalesFit:
    years: list[int]          # index years; start_year - 1 stands for "before start_year" when folded
    log_index: pd.Series      # by year, 0 in 2020
    cov: np.ndarray           # covariance of log_index, rows/columns in `years` order (2020's are 0)
    n_pairs: int
    weighting: str

    def growth(self, y0: int = BASE_YEAR, y1: int = WINDOW[1]) -> tuple[float, float]:
        """Growth from y0 to y1 as exp(difference in log index) - 1, and its standard error (delta method)."""
        i0, i1 = self.years.index(y0), self.years.index(y1)
        diff = self.log_index[y1] - self.log_index[y0]
        var = self.cov[i1, i1] + self.cov[i0, i0] - 2 * self.cov[i0, i1]
        return float(np.expm1(diff)), float(np.exp(diff) * np.sqrt(var))


def _component_with_base(y1: np.ndarray, y2: np.ndarray) -> set[int]:
    """Years linked to the base year through chains of pairs; other years can't be placed on its index."""
    links: dict[int, set[int]] = {}
    for a, b in zip(y1, y2):
        links.setdefault(a, set()).add(b)
        links.setdefault(b, set()).add(a)
    seen, todo = {BASE_YEAR}, [BASE_YEAR] if BASE_YEAR in links else []
    while todo:
        for nxt in links[todo.pop()] - seen:
            seen.add(nxt)
            todo.append(nxt)
    return seen if BASE_YEAR in links else set()


def fit_repeat_sales(pairs: pd.DataFrame, start_year: int, early: str = "fold",
                     weighting: str = "ols") -> RepeatSalesFit:
    """Bailey-Muth-Nourse index: log_ratio = sum_t gamma_t (D_t,later - D_t,earlier), with gamma_2020 = 0.

    early: "fold" puts first sales before start_year into one "before" year (start_year - 1); "drop" drops them.
    weighting: "ols", or "case_shiller", which down-weights pairs by an error variance that grows with the
    holding period (fitted from the OLS residuals; floored so no weight is negative or infinite).
    Raises ValueError when 2020 and 2024 can't both be placed on the index.
    """
    if early not in ("fold", "drop") or weighting not in ("ols", "case_shiller"):
        raise ValueError(f"unknown early={early!r} or weighting={weighting!r}")
    p = pairs[["y1", "y2", "gap_years", "log_ratio"]].copy()
    if early == "drop":
        p = p[p.y1 >= start_year]
    else:
        p[["y1", "y2"]] = p[["y1", "y2"]].clip(lower=start_year - 1)
    p = p[p.y1 != p.y2]  # same-year pairs say nothing about the index, only add noise
    linked = _component_with_base(p.y1.to_numpy(), p.y2.to_numpy())
    p = p[p.y1.isin(linked) & p.y2.isin(linked)]
    if not {BASE_YEAR, WINDOW[1]} <= linked:
        raise ValueError(f"growth {BASE_YEAR}-{WINDOW[1]} isn't identified: no chain of pairs links both years")

    years = sorted(linked)
    free = [y for y in years if y != BASE_YEAR]
    col = {y: i for i, y in enumerate(free)}
    X = np.zeros((len(p), len(free)))
    rows = np.arange(len(p))
    for arr, sign in ((p.y2.to_numpy(), 1.0), (p.y1.to_numpy(), -1.0)):
        mask = arr != BASE_YEAR
        X[rows[mask], [col[y] for y in arr[mask]]] = sign
    y = p.log_ratio.to_numpy()
    n, k = X.shape

    def wls(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        resid = y - X @ beta
        sigma2 = np.sum(w * resid ** 2) / (n - k)
        cov = sigma2 * np.linalg.inv((X * w[:, None]).T @ X)
        return beta, cov, resid

    beta, cov, resid = wls(np.ones(n))
    if weighting == "case_shiller":
        gap = p.gap_years.to_numpy()
        A = np.column_stack([np.ones(n), gap])
        coef, *_ = np.linalg.lstsq(A, resid ** 2, rcond=None)
        floor = 0.01 * np.mean(resid ** 2)
        beta, cov, _ = wls(1.0 / np.maximum(A @ coef, floor))

    full_cov = np.zeros((len(years), len(years)))
    idx = [years.index(yr) for yr in free]
    full_cov[np.ix_(idx, idx)] = cov
    log_index = pd.Series({yr: (0.0 if yr == BASE_YEAR else beta[col[yr]]) for yr in years})
    return RepeatSalesFit(years, log_index, full_cov, int(n), weighting)
