"""Price growth for Phase 6 (notebooks/06_price_growth.ipynb): repeat-sale pairs and the repeat-sales index.

A repeat-sales index compares each home with itself: the log ratio of its later price over its earlier
price is modeled as the market's change between the two sale years (Bailey, Muth and Nourse 1963). Holding
the home fixed is what keeps the index from being fooled by which homes happened to sell.
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import brentq

BASE_YEAR = 2020  # the index is 1 (log 0) in 2020
WINDOW = (2020, 2024)  # later sales must fall in the study window


def repeat_sale_pairs(con: duckdb.DuckDBPyConnection, min_gap_days: int = 183,
                      later_years: tuple[int, int] = WINDOW) -> pd.DataFrame:
    """Consecutive pairs of a property's market sales, whose later sale is in `later_years` (2020-2024 by
    default; wider only for sensitivity checks), isn't contradicted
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
    """, [*later_years, min_gap_days]).df()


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


# Hedonic index ----------------------------------------------------------------------------------
# log price = sum_y gamma_y [sale year = y] + controls; gamma_2024 is the 2020->2024 change in log price with
# the home's observed features held fixed. Used as the headline because RentCast's sale histories are too
# uneven across years for repeat sales (see the notebook).

CONTROLS = ("years", "size", "features", "full")
BED_BINS, BED_LABELS = [-1, 1, 2, 3, 4, np.inf], ["0-1", "2", "3", "4", "5+"]
BATH_BINS, BATH_LABELS = [-1, 1, 2, 3, np.inf], ["<=1", "1.5-2", "2.5-3", "3.5+"]


def hedonic_sample(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
     
    """2020-2024 market sales whose attributes aren't contradicted and that have square footage, beds, baths and
    year built. Lot size may be missing (it is for 59% of condos): requiring it would drop most condos, so
    the model uses a missing-lot indicator instead."""
    return con.execute("""
        SELECT s.property_id, year(s.sale_date) AS year, date_trunc('month', s.sale_date)::DATE AS sale_month,
               s.attr_trust, s.county_fips_final AS county_fips, r.pdc_name, r.region,
               s.zip_code, s.property_type, ln(s.sale_price) AS log_price, ln(p.square_footage) AS log_sqft,
               CASE WHEN p.lot_size > 0 THEN ln(p.lot_size) END AS log_lot, p.bedrooms, p.bathrooms,
               least(greatest(year(s.sale_date) - p.year_built, 0), 150) AS age,
               p.latitude, p.longitude, p.formatted_address
        FROM clean.sales s
        JOIN clean.properties p ON p.id = s.property_id
        LEFT JOIN main.county_region r ON r.county_fips = s.county_fips_final
        WHERE s.is_market_sale AND s.period = '2020_2024' AND NOT coalesce(p.flag_sqft_implausible, FALSE)
          AND coalesce(s.attr_trust, '') <> 'contradicted'
          AND p.square_footage > 0
          AND p.bedrooms IS NOT NULL AND p.bathrooms IS NOT NULL AND p.year_built IS NOT NULL
        ORDER BY s.property_id, s.sale_date  -- a fixed order: folds and LightGBM's bins depend on row order
    """).df()


def _design(df: pd.DataFrame, controls: str) -> pd.DataFrame:
    """Control columns for a controls level ("years" has none), plus a constant. Zip effects ("full") are
    absorbed separately, by demeaning."""
    cols = {"const": np.ones(len(df))}
    if controls in ("size", "features", "full"):
        cols["log_sqft"] = df.log_sqft.to_numpy()
    out = pd.DataFrame(cols, index=df.index)
    if controls in ("features", "full"):
        # missing lot size: log_lot 0 plus an indicator, so those sales still inform every other coefficient
        out["lot_missing"] = df.log_lot.isna().astype(float)
        out["log_lot"] = df.log_lot.fillna(0.0)
        out["age"] = df.age
        out["age2"] = df.age.astype(float) ** 2 / 100
        beds = pd.cut(df.bedrooms, BED_BINS, labels=BED_LABELS)
        baths = pd.cut(df.bathrooms, BATH_BINS, labels=BATH_LABELS)
        dummies = [pd.get_dummies(beds, prefix="bed", dtype=float), pd.get_dummies(baths, prefix="bath", dtype=float),
                   pd.get_dummies(df.property_type, prefix="type", dtype=float)]
        # drop one level of each so the constant isn't collinear with them
        out = pd.concat([out, *[d.iloc[:, 1:] for d in dummies]], axis=1)
    return out


@dataclass
class HedonicFit:
    years: list[int]
    log_index: pd.Series      # by year, 0 in 2020
    cov: np.ndarray           # robust covariance of log_index, in `years` order (2020's row and column are 0)
    n: int
    r2: float
    controls: str
    coef: pd.Series           # the control coefficients (everything but the year terms)
    resid: pd.Series          # each sale's log price minus the fitted value, indexed like the input

    def growth(self, y0: int = BASE_YEAR, y1: int = WINDOW[1]) -> tuple[float, float]:
        return RepeatSalesFit.growth(self, y0, y1)  # same delta-method formula


SE_METHODS = ("hc1", "cluster")


def _robust_cov(Xa: np.ndarray, resid: np.ndarray, clusters: np.ndarray,
                n_absorbed: int) -> tuple[np.ndarray, np.ndarray | None]:
    """HC1 and CR1 (clustered) covariances of a least-squares fit, CR1 None with fewer than 2 clusters.
    `n_absorbed` fixed effects were removed by demeaning: they count against HC1's degrees of freedom, but not
    CR1's when nested in the clusters."""
    n, k = Xa.shape
    bread = np.linalg.pinv(Xa.T @ Xa)
    meat = (Xa * resid[:, None] ** 2).T @ Xa
    hc1 = bread @ meat @ bread * n / (n - k - n_absorbed)
    scores = pd.DataFrame(Xa * resid[:, None]).groupby(clusters).sum().to_numpy()
    g = scores.shape[0]
    if g < 2:
        return hc1, None
    cr1 = bread @ (scores.T @ scores) @ bread * (g / (g - 1)) * ((n - 1) / (n - k))
    return hc1, cr1


def fit_hedonic(df: pd.DataFrame, controls: str = "full", se: str = "cluster") -> HedonicFit:
    """Time-dummy hedonic index for the sales in `df` (2020 = 0). Raises ValueError if 2020 or 2024 has no sales.

    se: "hc1" (heteroscedasticity-robust, treats sales as independent) or "cluster" (CR1, clustered by zip, since
    sales in the same zip share local shocks; never below HC1, because with only a few zips CR1 runs too small,
    and with one zip it falls back to HC1)."""
    if controls not in CONTROLS:
        raise ValueError(f"controls must be one of {CONTROLS}")
    if se not in SE_METHODS:
        raise ValueError(f"se must be one of {SE_METHODS}")
    years = sorted(df.year.unique())
    if BASE_YEAR not in years or WINDOW[1] not in years:
        raise ValueError(f"growth {BASE_YEAR}-{WINDOW[1]} isn't identified: no sales in one of those years")
    free = [y for y in years if y != BASE_YEAR]
    yd = pd.DataFrame({f"y{y}": (df.year == y).astype(float) for y in free}, index=df.index)
    X = pd.concat([yd, _design(df, "features" if controls == "full" else controls)], axis=1)
    y = df.log_price.astype(float)
    n_absorbed = 0
    if controls == "full":
        # zip fixed effects, absorbed: demean y and every column within zip (the constant drops out)
        X = X.drop(columns="const")
        X = X - X.groupby(df.zip_code.to_numpy()).transform("mean")
        y = y - y.groupby(df.zip_code.to_numpy()).transform("mean")
        n_absorbed = df.zip_code.nunique()
    X = X.loc[:, X.abs().sum() > 1e-12]  # a level absent from this group leaves an all-zero column
    Xa, ya = X.to_numpy(dtype=float), y.to_numpy(dtype=float)
    n, k = Xa.shape
    if n - k - n_absorbed < 1:
        # more terms than sales: the fit is exact and its standard error meaningless
        raise ValueError(f"too few sales ({n}) for {k + n_absorbed} terms")
    beta, *_ = np.linalg.lstsq(Xa, ya, rcond=None)
    resid = ya - Xa @ beta
    cov_all, cr1 = _robust_cov(Xa, resid, df.zip_code.to_numpy(), n_absorbed)
    yi = [list(X.columns).index(f"y{yr}") for yr in free]
    if se == "cluster" and cr1 is not None:
        end = list(X.columns).index(f"y{WINDOW[1]}")  # the term that carries the growth estimate
        if cr1[end, end] > cov_all[end, end]:
            cov_all = cr1
    full_cov = np.zeros((len(years), len(years)))
    pos = [years.index(yr) for yr in free]
    full_cov[np.ix_(pos, pos)] = cov_all[np.ix_(yi, yi)]
    log_index = pd.Series({yr: (0.0 if yr == BASE_YEAR else beta[list(X.columns).index(f"y{yr}")]) for yr in years})
    r2 = 1 - np.sum(resid ** 2) / np.sum((ya - ya.mean()) ** 2)
    coef = pd.Series(beta, index=X.columns).drop(index=[f"y{yr}" for yr in free])
    return HedonicFit(years, log_index, full_cov, int(n), float(r2), controls, coef, pd.Series(resid, index=df.index))


OUTLIER_K = 3.0


def flag_price_outliers(df: pd.DataFrame, k: float = OUTLIER_K) -> pd.Series:
    """True for sales priced far from what their attributes and zip predict (distressed or otherwise not
    like-for-like sales). Where their share changes between years, the index reads the change as price growth.

    The residual of the full model is centred on the median residual of the sale's PDC and year, so a place isn't
    judged against the statewide path, and a median isn't pulled by the outliers themselves. A sale is flagged
    when that is more than `k` robust standard deviations (1.4826 x the median absolute deviation) from zero."""
    resid = fit_hedonic(df, "full", se="hc1").resid
    centred = resid - resid.groupby([df.pdc_name.to_numpy(), df.year.to_numpy()]).transform("median")
    spread = 1.4826 * (centred - centred.median()).abs().median()
    return (centred.abs() > k * spread).rename("price_outlier")


# County growth: each county's estimate pulled toward its PDC ------------------------------------

def _interval(g: float, se: float) -> tuple[float, float]:
    """95% interval built in log space, so it's asymmetric in percent."""
    se_log = se / (1 + g)
    return (1 + g) * np.exp(-1.96 * se_log) - 1, (1 + g) * np.exp(1.96 * se_log) - 1


def between_county_sd(est, se, groups) -> float:
    """How much places truly differ within a group, beyond the noise in their estimates (Paule-Mandel): the
    spread tau at which each estimate's squared gap from its group's precision-weighted centre, divided by its
    variance (se^2 + tau^2), adds up to the degrees of freedom. 0 when noise alone explains the scatter."""
    b, s2, g = pd.Series(np.asarray(est, float)), pd.Series(np.asarray(se, float)) ** 2, pd.Series(np.asarray(groups))
    dof = len(b) - g.nunique()

    def excess(t2: float) -> float:
        w = 1 / (s2 + t2)
        centre = (w * b).groupby(g).sum() / w.groupby(g).sum()
        return float((w * (b - g.map(centre)) ** 2).sum()) - dof

    if dof <= 0 or excess(0.0) <= 0:
        return 0.0
    hi = float(b.var())
    while excess(hi) > 0:
        hi *= 2
    return float(np.sqrt(brentq(excess, 0.0, hi)))


def shrunk_growth(data: pd.DataFrame, regions: pd.DataFrame, fit, tau: float | None = None) -> pd.DataFrame:
    """2020->2024 growth for every county in `regions`: its own estimate pulled toward its PDC's centre, by more
    the noisier it is. `fit(rows)` returns an object with .growth() or raises ValueError.

    Working in log growth: counties in a PDC are taken to differ from the PDC's centre by a spread `tau`
    (estimated across all PDCs with between_county_sd unless given). The centre is the precision-weighted mean
    of the PDC's county estimates. A county's figure is centre + weight x (own - centre), with
    weight = tau^2 / (tau^2 + se^2); its interval adds the uncertainty of the centre. A county with no estimate
    gets the centre, with an interval as wide as the spread allows. A PDC with no estimates at all uses its
    region's centre (`centre_from` says which)."""
    rows = []
    for r in regions.itertuples():
        d = data[data.county_fips == r.county_fips]
        g = se = np.nan
        if len(d):
            try:
                g, se = fit(d).growth()
            except ValueError:
                pass
        rows.append({"county_fips": r.county_fips, "county_name": r.county_name, "pdc_name": r.pdc_name,
                     "region": r.region, "n": len(d), "own": g, "own_se": se})
    t = pd.DataFrame(rows)
    b, s2, has = np.log1p(t.own), (t.own_se / (1 + t.own)) ** 2, t.own.notna()
    if tau is None:
        tau = between_county_sd(b[has], np.sqrt(s2[has]), t.pdc_name[has])
    precision = 1 / (s2 + tau ** 2)

    def centre(level: str) -> tuple[pd.Series, pd.Series]:
        total = precision.groupby(t[level]).sum()  # 0 where the group has no estimates
        mean = (precision * b).groupby(t[level]).sum() / total.where(total > 0)
        return t[level].map(mean), t[level].map(1 / total.where(total > 0))

    (pdc_c, pdc_v), (reg_c, reg_v) = centre("pdc_name"), centre("region")
    c, v = pdc_c.fillna(reg_c), pdc_v.fillna(reg_v)
    weight = (tau ** 2 / (tau ** 2 + s2)).where(has, 0.0)
    post = c + weight * (b - c).where(has, 0.0)
    sd = np.sqrt((weight * s2 + (1 - weight) ** 2 * v).where(has, tau ** 2 + v))
    out = t.assign(pdc_growth=np.expm1(c), centre_from=np.where(pdc_c.notna(), "PDC", np.where(reg_c.notna(), "region", None)),
                   weight=weight, growth=np.expm1(post), ci_lo=np.expm1(post - 1.96 * sd), ci_hi=np.expm1(post + 1.96 * sd))
    out.attrs["tau"] = tau
    return out


def median_growth(sales: pd.DataFrame, regions: pd.DataFrame, min_sales: int, n_boot: int = 1000,
                  seed: int = 0) -> pd.DataFrame:
    """Baseline: growth of the median log price per sqft (and log price) from 2020 to 2024, with a percentile
    bootstrap interval. Falls back to the PDC, then the region, when 2020 or 2024 has fewer than `min_sales`."""
    rng = np.random.default_rng(seed)
    cache: dict[tuple[str, str], dict | None] = {}

    def attempt(level: str, key: str) -> dict | None:
        if (level, key) not in cache:
            rows = sales[sales[level] == key]
            a, b = rows.loc[rows.year == BASE_YEAR, "log_ppsf"].dropna().to_numpy(), \
                rows.loc[rows.year == WINDOW[1], "log_ppsf"].dropna().to_numpy()
            result = None
            if min(len(a), len(b)) >= min_sales:
                boots = [np.median(rng.choice(b, len(b))) - np.median(rng.choice(a, len(a))) for _ in range(n_boot)]
                pa_, pb = rows.loc[rows.year == BASE_YEAR, "log_price"], rows.loc[rows.year == WINDOW[1], "log_price"]
                result = {"growth_ppsf": np.expm1(np.median(b) - np.median(a)),
                          "ci_lo": np.expm1(np.percentile(boots, 2.5)), "ci_hi": np.expm1(np.percentile(boots, 97.5)),
                          "growth_price": np.expm1(pb.median() - pa_.median())}
            cache[(level, key)] = result
        return cache[(level, key)]

    out = []
    for r in regions.itertuples():
        for source, level, key in (("county", "county_fips", r.county_fips), ("PDC", "pdc_name", r.pdc_name),
                                   ("region", "region", r.region)):
            got = attempt(level, key)
            if got:
                break
        own = sales[sales.county_fips == r.county_fips]
        out.append({"county_fips": r.county_fips, "county_name": r.county_name, "pdc_name": r.pdc_name,
                    "region": r.region, "n_2020": int((own.year == BASE_YEAR).sum()),
                    "n_2024": int((own.year == WINDOW[1]).sum()),
                    **(got or {"growth_ppsf": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "growth_price": np.nan}),
                    "source": source if got else None})
    return pd.DataFrame(out)
