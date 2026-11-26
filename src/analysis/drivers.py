"""What drives prices, for Phase 7 (notebooks/07_drivers.ipynb).

Two stages. Stage 1, one row per sale: log price = house features + zip effect + sale-month effect. Its R² is
split between those three blocks (house, location, time) by Shapley values, which average each block's added R²
over every order the blocks could enter, so overlap between blocks (bigger homes in cheaper places) is shared
rather than credited to whichever block comes first. Stage 2 (one row per zip) then explains the zip effects
with neighborhood traits from the ACS, at the level where the ACS actually varies.
"""

from dataclasses import dataclass
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.analysis.eda import _vars
from src.analysis.prices import _design, _robust_cov

BLOCKS = ("house", "location", "time")
TIME_COLUMNS = {"month": "sale_month", "year": "year"}


@dataclass
class Stage1Fit:
    blocks: frozenset[str]
    r2: float                       # share of the variance of log price about its mean
    n: int
    coef: pd.Series                 # house terms only (empty without "house")
    se: pd.Series                   # zip-clustered, never below HC1
    time_effects: pd.Series         # by month or year, the first period 0 (empty without "time")
    time_se: pd.Series
    zip_effects: pd.DataFrame | None  # zip_code, effect (sales-weighted mean 0), se, n; None without "location"
    resid: pd.Series


def _time_dummies(df: pd.DataFrame, time: str) -> tuple[pd.DataFrame, list]:
    col = df[TIME_COLUMNS[time]]
    periods = sorted(col.unique())
    d = pd.get_dummies(pd.Categorical(col, categories=periods), dtype=float)
    d.index, d.columns = df.index, [f"t_{p}" for p in periods]
    return d.iloc[:, 1:], periods  # the first period is the base


def fit_stage1(df: pd.DataFrame, blocks=BLOCKS, time: str = "month") -> Stage1Fit:
    """Least squares of log price on the chosen blocks: "house" (the hedonic features), "location" (zip effects,
    absorbed by demeaning within zip) and "time" (sale-month or sale-year effects).

    A zip's effect is the zip mean of log price minus the house and time terms; its standard error is the
    within-zip residual SD over the root of its sales, NaN with one sale or no spread (a zip is a single
    cluster, so no clustered SE exists for its own effect)."""
    blocks = frozenset(blocks)
    if not blocks <= set(BLOCKS):
        raise ValueError(f"unknown blocks {sorted(blocks - set(BLOCKS))}")
    if time not in TIME_COLUMNS:
        raise ValueError(f"time must be one of {list(TIME_COLUMNS)}")
    parts, house_cols, periods = [], [], []
    if "house" in blocks:
        h = _design(df, "features").drop(columns="const")
        parts.append(h)
        house_cols = list(h.columns)
    if "time" in blocks:
        t, periods = _time_dummies(df, time)
        parts.append(t)
    X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)
    y = df.log_price.astype(float)
    zips = df.zip_code.to_numpy()
    if "location" in blocks:
        Xd = X - X.groupby(zips).transform("mean")
        yd = y - y.groupby(zips).transform("mean")
        n_absorbed = df.zip_code.nunique()
    else:
        Xd, yd, n_absorbed = X.assign(const=1.0), y, 0
    Xd = Xd.loc[:, Xd.abs().sum() > 1e-12]  # absent levels, and columns the zip effects absorb entirely

    Xa, ya = Xd.to_numpy(dtype=float), yd.to_numpy(dtype=float)
    if Xa.shape[1]:
        beta, *_ = np.linalg.lstsq(Xa, ya, rcond=None)
        resid = ya - Xa @ beta
        hc1, cr1 = _robust_cov(Xa, resid, zips, n_absorbed)
        var = np.diag(hc1) if cr1 is None else np.maximum(np.diag(cr1), np.diag(hc1))
    else:
        beta, resid, var = np.array([]), ya, np.array([])
    b, se = pd.Series(beta, index=Xd.columns), pd.Series(np.sqrt(var), index=Xd.columns)
    r2 = 1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)

    kept_house = [c for c in house_cols if c in b.index]
    time_effects = time_se = pd.Series(dtype=float)
    if periods:
        names = [f"t_{p}" for p in periods]
        time_effects = pd.Series([0.0] + [b.get(c, np.nan) for c in names[1:]], index=periods)
        time_se = pd.Series([0.0] + [se.get(c, np.nan) for c in names[1:]], index=periods)

    zip_effects = None
    if "location" in blocks:
        fitted = X[b.index].to_numpy(float) @ beta if len(b) else 0.0
        u = pd.Series(y.to_numpy() - fitted, index=df.index)
        r = pd.Series(resid, index=df.index)
        g = pd.DataFrame({"effect": u.groupby(zips).mean(), "n": u.groupby(zips).size(),
                          "sd": r.groupby(zips).std(ddof=1)})
        g["effect"] -= np.average(g.effect, weights=g.n)
        g["se"] = (g.sd / np.sqrt(g.n)).where((g.n >= 2) & (g.sd > 0))
        zip_effects = g.rename_axis("zip_code").reset_index()[["zip_code", "effect", "se", "n"]]

    return Stage1Fit(blocks, float(r2), len(df), b[kept_house], se[kept_house], time_effects, time_se,
                     zip_effects, pd.Series(resid, index=df.index))


def block_r2(df: pd.DataFrame, time: str = "month") -> dict[frozenset[str], float]:
    """Stage 1's R² for every subset of BLOCKS (the empty set explains nothing)."""
    return {frozenset(s): (fit_stage1(df, s, time).r2 if s else 0.0)
            for k in range(len(BLOCKS) + 1) for s in combinations(BLOCKS, k)}


def shapley_shares(r2: dict[frozenset[str], float]) -> pd.DataFrame:
    """Each block's Shapley share of the full R² (its added R² averaged over every order of entry), its own
    contribution (what the full model loses without it) and the shared part (Shapley minus own). The Shapley
    shares add up to the full R². `r2` must hold every subset of the blocks in its largest key."""
    full = max(r2, key=len)
    p = len(full)
    rows = {}
    for j in sorted(full):
        others = sorted(full - {j})
        value = sum(factorial(k) * factorial(p - k - 1) / factorial(p)
                    * (r2[frozenset(s) | {j}] - r2[frozenset(s)])
                    for k in range(p) for s in combinations(others, k))
        own = r2[full] - r2[full - {j}]
        rows[j] = {"shapley": value, "own": own, "shared": value - own}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("block")


# Neighborhood traits from the ACS, and their principal components ---------------------------------

# ACS estimates that are prices or rents: as stage 2 features they would "explain" a zip's price level with its
# own price level.
PRICE_VARIABLES = frozenset({"B25077_001", "B25064_001", "B25071_001", *_vars("B25070", 1, 11)})

# Candidate features in eda.ACS_FEATURES' format (numerators; denominator or None). The notebook settles the list.
NEIGHBORHOOD_FEATURES: dict[str, tuple[list[str], list[str] | None]] = {
    "median_household_income": (["B19013_001"], None),
    "median_age": (["B01002_001"], None),
    "median_year_built": (["B25035_001"], None),
    "population": (["B01003_001"], None),
    "housing_units": (["B25001_001"], None),
    "owner_share": (["B25003_002"], ["B25003_001"]),
    "bachelors_plus_share": (_vars("B15003", 22, 25), ["B15003_001"]),
    "unemployment_rate": (["B23025_005"], ["B23025_003"]),
    "labor_force_share": (["B23025_002"], ["B23025_001"]),
    "commute_45plus_share": (_vars("B08303", 11, 13), ["B08303_001"]),
    "commute_60plus_share": (_vars("B08303", 12, 13), ["B08303_001"]),
    "detached_share": (["B25024_002"], ["B25024_001"]),
    "attached_share": (["B25024_003"], ["B25024_001"]),
    "small_multi_share": (_vars("B25024", 4, 5), ["B25024_001"]),    # 2-4 units
    "large_multi_share": (_vars("B25024", 6, 9), ["B25024_001"]),    # 5+ units
    "mobile_home_share": (["B25024_010"], ["B25024_001"]),
}

FILL_METHODS = ("drop", "group_median")


def fill_missing(features: pd.DataFrame, groups: pd.Series, how: str) -> pd.DataFrame:
    """"drop": leave out rows with any missing feature. "group_median": fill a gap with the median of the row's
    group (e.g. its PDC), else with the column median when the whole group lacks the feature."""
    if how not in FILL_METHODS:
        raise ValueError(f"how must be one of {FILL_METHODS}")
    if how == "drop":
        return features.dropna()
    g = np.asarray(groups)
    return features.fillna(features.groupby(g).transform("median")).fillna(features.median())


def varimax(loadings: np.ndarray, max_iter: int = 500, tol: float = 1e-8) -> np.ndarray:
    """Kaiser's varimax: the orthogonal rotation of the loadings that makes each column's squared loadings as
    spread out as possible, so each feature loads mainly on one component (easier to name). It converges
    linearly; at a relative tolerance of 1e-6 loadings can still be ~1e-3 off the optimum, hence 1e-8."""
    p, k = loadings.shape
    rotation, total = np.eye(k), 0.0
    for _ in range(max_iter):
        lr = loadings @ rotation
        u, s, vh = np.linalg.svd(loadings.T @ (lr ** 3 - lr @ np.diag(np.sum(lr ** 2, axis=0)) / p))
        rotation, previous, total = u @ vh, total, float(np.sum(s))
        if previous and total < previous * (1 + tol):
            break
    return loadings @ rotation


@dataclass
class PCAResult:
    mean: pd.Series
    sd: pd.Series
    loadings: pd.DataFrame   # features x PC1..PCk: correlation of each standardized feature with each component
    weights: pd.DataFrame    # features x PC1..PCk: standardized features @ weights = unit-SD scores
    explained: np.ndarray    # share of the standardized variance each component carries (after rotation, if any)


def fit_pca(X: pd.DataFrame, k: int, rotate: bool = False) -> PCAResult:
    """Principal components of the standardized columns of X (population SD), keeping k. rotate=True applies
    varimax to the loadings and reorders the rotated components by the variance they carry. Signs are fixed so
    each component's largest-magnitude loading is positive, so a component means the same thing in every fit."""
    mean, sd = X.mean(), X.std(ddof=0)
    Z = ((X - mean) / sd).to_numpy(float)
    _, s, vt = np.linalg.svd(Z, full_matrices=False)
    eig = s ** 2 / len(Z)
    v = vt[:k].T
    loadings = v * np.sqrt(eig[:k])
    weights = v / np.sqrt(eig[:k])
    if rotate:
        rotated = varimax(loadings)
        rotation = np.linalg.lstsq(loadings, rotated, rcond=None)[0]
        loadings, weights = rotated, weights @ rotation
        order = np.argsort(-np.sum(loadings ** 2, axis=0))
        loadings, weights = loadings[:, order], weights[:, order]
    signs = np.sign(loadings[np.argmax(np.abs(loadings), axis=0), np.arange(k)])
    loadings, weights = loadings * signs, weights * signs
    names = [f"PC{i + 1}" for i in range(k)]
    return PCAResult(mean, sd, pd.DataFrame(loadings, index=X.columns, columns=names),
                     pd.DataFrame(weights, index=X.columns, columns=names),
                     np.sum(loadings ** 2, axis=0) / X.shape[1])


def project(X: pd.DataFrame, pca: PCAResult) -> pd.DataFrame:
    """Component scores for any rows with the same features (e.g. counties, on a fit to zips)."""
    Z = (X[pca.mean.index] - pca.mean) / pca.sd
    return Z @ pca.weights


# Weighted least squares, and stage 2: zip effects on neighborhood components ----------------------

@dataclass
class WLSFit:
    coef: pd.Series
    se: pd.Series     # clustered (CR1) when clusters are given, never below HC1
    resid: pd.Series  # y minus the fit, unweighted
    r2: float         # weighted
    n: int


def wls(y: pd.Series, X: pd.DataFrame, w: pd.Series, clusters: pd.Series | None = None) -> WLSFit:
    """Weighted least squares (X carries its own constant). Robust SEs from the square-root-weighted model."""
    ya, Xa, wa = np.asarray(y, float), X.to_numpy(float), np.asarray(w, float)
    sw = np.sqrt(wa)
    beta, *_ = np.linalg.lstsq(Xa * sw[:, None], ya * sw, rcond=None)
    resid = ya - Xa @ beta
    groups = np.arange(len(ya)) if clusters is None else np.asarray(clusters)
    hc1, cr1 = _robust_cov(Xa * sw[:, None], resid * sw, groups, 0)
    var = np.diag(hc1) if clusters is None or cr1 is None else np.maximum(np.diag(cr1), np.diag(hc1))
    centre = np.average(ya, weights=wa)
    r2 = 1 - np.sum(wa * resid ** 2) / np.sum(wa * (ya - centre) ** 2)
    index = y.index if isinstance(y, pd.Series) else None
    return WLSFit(pd.Series(beta, index=X.columns), pd.Series(np.sqrt(var), index=X.columns),
                  pd.Series(resid, index=index), float(r2), len(ya))


def residual_tau(y, se, X: pd.DataFrame) -> float:
    """How much the units truly differ beyond what X explains and beyond the noise in each estimate
    (Paule-Mandel with covariates): the tau at which sum(w * r^2) equals the residual degrees of freedom, with
    w = 1 / (se^2 + tau^2) and r the weighted fit's residuals at that tau. 0 when noise explains the scatter."""
    ya, s2, Xa = np.asarray(y, float), np.asarray(se, float) ** 2, X.to_numpy(float)
    dof = len(ya) - Xa.shape[1]

    def excess(t2: float) -> float:
        w = 1 / (s2 + t2)
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(Xa * sw[:, None], ya * sw, rcond=None)
        return float(np.sum(w * (ya - Xa @ beta) ** 2)) - dof

    if dof <= 0 or excess(0.0) <= 0:
        return 0.0
    hi = float(np.var(ya))
    while excess(hi) > 0:
        hi *= 2
    return float(np.sqrt(brentq(excess, 0.0, hi)))


@dataclass
class Stage2Fit:
    fit: WLSFit
    tau: float          # true spread of zip effects beyond the components and groups
    n_dropped: int      # zips left out: no SE (one sale, no spread) or a missing component
    components: list[str]
    group: str | None


def _stage2_design(d: pd.DataFrame, components: list[str], group: str | None) -> pd.DataFrame:
    parts = [pd.DataFrame({"const": 1.0}, index=d.index), d[components]]
    if group:
        parts.append(pd.get_dummies(d[group], prefix=group, drop_first=True, dtype=float))
    return pd.concat(parts, axis=1)


def _stage2_rows(zips: pd.DataFrame, components: list[str]) -> pd.DataFrame:
    return zips.dropna(subset=["effect", "se", *components])


def fit_stage2(zips: pd.DataFrame, components: list[str], group: str | None = "pdc_name",
               cluster: str | None = "county_fips") -> Stage2Fit:
    """Zip effects (from stage 1) on neighborhood components plus group effects (PDC by default), weighted by
    1 / (se^2 + tau^2): a noisy zip counts for less, but no zip counts for more than the true spread allows.
    SEs are clustered by `cluster` (neighbouring zips share local conditions)."""
    d = _stage2_rows(zips, components)
    X = _stage2_design(d, components, group)
    tau = residual_tau(d.effect, d.se, X)
    fit = wls(d.effect, X, 1 / (d.se ** 2 + tau ** 2), d[cluster] if cluster else None)
    return Stage2Fit(fit, tau, len(zips) - len(d), list(components), group)


LOCATION_WEIGHTS = ("sales", "precision")


def location_split(zips: pd.DataFrame, components: list[str], group: str = "pdc_name",
                   weight: str = "sales") -> pd.DataFrame:
    """Splits the spread of zip effects into "neighborhood" (the components), "group" (e.g. the PDC) by Shapley
    values, plus "local": what neither explains (1 - R² of both). Rows sum to 1. weight "sales" weights each zip
    by its sales, so the split describes sales' location effects; "precision" uses stage 2's weights."""
    if weight not in LOCATION_WEIGHTS:
        raise ValueError(f"weight must be one of {LOCATION_WEIGHTS}")
    d = _stage2_rows(zips, components)
    if weight == "sales":
        w = d.n.astype(float)
    else:
        w = 1 / (d.se ** 2 + fit_stage2(zips, components, group, cluster=None).tau ** 2)
    designs = {frozenset(): None, frozenset({"neighborhood"}): _stage2_design(d, components, None),
               frozenset({"group"}): _stage2_design(d, [], group),
               frozenset({"neighborhood", "group"}): _stage2_design(d, components, group)}
    r2 = {k: (wls(d.effect, X, w).r2 if X is not None else 0.0) for k, X in designs.items()}
    out = shapley_shares(r2)
    local = 1 - r2[frozenset({"neighborhood", "group"})]
    out.loc["local"] = {"shapley": local, "own": local, "shared": 0.0}
    return out


# Growth regression: which county traits predicted 2020-2024 growth ------------------------------

@dataclass
class MetaFit:
    fit: WLSFit
    tau: float   # spread of true county growth (log points) the predictors leave unexplained
    n: int


def meta_regression(counties: pd.DataFrame, predictors: list[str], cluster: str | None = "pdc_name") -> MetaFit:
    """Each county's own 2020->2024 growth estimate (`own`, `own_se` from prices.shrunk_growth, never the shrunk
    `growth`, which is pulled toward the PDC and would bias slopes on anything that varies by PDC), in log
    growth, on the predictors. Weighted by 1 / (se^2 + tau^2), with tau the leftover spread between counties."""
    d = counties.dropna(subset=["own", "own_se", *predictors])
    y, se = np.log1p(d.own), d.own_se / (1 + d.own)
    X = pd.concat([pd.DataFrame({"const": 1.0}, index=d.index), d[predictors]], axis=1)
    tau = residual_tau(y, se, X)
    fit = wls(y, X, 1 / (se ** 2 + tau ** 2), d[cluster] if cluster else None)
    return MetaFit(fit, tau, len(d))
