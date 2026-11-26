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
