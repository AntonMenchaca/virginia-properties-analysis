"""Rent growth for Phase 6 (notebooks/06_price_growth.ipynb), from RentCast's monthly zip averages.

RentCast changes the source behind a zip's series now and then, which shows up as a jump that isn't the
market (clean.market_monthly.flag_rent_break). So growth is only ever measured inside the stretches between
those breaks, and a county's growth is the median of its zips' growth, never one listing-weighted average
across zips (where the big zips' source changes would dominate).
"""

import duckdb
import numpy as np
import pandas as pd

RENT_START, RENT_END = "2020-04-01", "2024-12-01"
GROWTH_MONTHS = 48  # report 2020->2024 growth over four years, the same span as the price growth
# A segment needs 6+ months for a stable trend once the season is removed (the notebook compares 3, 6 and 12).
RENT_MIN_MONTHS = 6


def rent_series(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """All-bedroom rental average rent by zip and month, Apr 2020 - Dec 2024, thin cells left out.
    t counts months from April 2020."""
    return con.execute(f"""
        SELECT m.zip_code, m.month, datediff('month', DATE '{RENT_START}', m.month) AS t, ln(m.average) AS log_rent,
               m.total_listings AS listings, coalesce(m.flag_rent_break, FALSE) AS rent_break,
               z.primary_county_fips AS county_fips
        FROM clean.market_monthly m
        LEFT JOIN main.zips z ON z.zcta = m.zip_code
        WHERE m.kind = 'rental' AND m.bedrooms IS NULL AND m.flag_thin_cell = FALSE
          AND m.month BETWEEN DATE '{RENT_START}' AND DATE '{RENT_END}'
        ORDER BY m.zip_code, m.month
    """).df()


def add_segments(series: pd.DataFrame) -> pd.DataFrame:
    """Number each zip's break-free stretches: a new segment starts at every break month."""
    s = series.sort_values(["zip_code", "t"]).copy()
    s["segment"] = s.groupby("zip_code").rent_break.cumsum().astype(int)
    return s


def _trend_rate(seg: pd.DataFrame) -> float:
    """Listing-weighted least-squares slope of log rent on month."""
    w, t, y = seg.listings.to_numpy(float), seg.t.to_numpy(float), seg.log_rent.to_numpy(float)
    tm, ym = np.average(t, weights=w), np.average(y, weights=w)
    return float(np.sum(w * (t - tm) * (y - ym)) / np.sum(w * (t - tm) ** 2))


def _endpoints_rate(seg: pd.DataFrame) -> float:
    """Log change between the pooled mean rent of the first and last three months, per month between them.
    The pooled mean weights each month's average by its listings (exact for the underlying listings)."""
    first, last = seg.iloc[:3], seg.iloc[-3:]
    pooled = lambda g: np.log(np.sum(np.exp(g.log_rent) * g.listings) / g.listings.sum())
    return float((pooled(last) - pooled(first)) / (last.t.mean() - first.t.mean()))


def _calendar_month(t: pd.Series) -> pd.Series:
    return (3 + t) % 12 + 1  # t = 0 is April 2020


def seasonal_factors(series: pd.DataFrame) -> pd.Series:
    """The statewide seasonal pattern of log rent, by calendar month (1-12), with mean 0.

    Rents rise in spring and dip in late fall, so a slope fitted on a few months picks up the season, not the
    trend. Estimated from the data: the average monthly change by calendar month across zips (breaks and thin
    months excluded), minus the overall average change, accumulated into a level."""
    changes = rent_change_matrix(series).mean(axis=0)
    by_month = changes.groupby(_calendar_month(pd.Series(changes.index, index=changes.index))).mean()
    steps = (by_month - by_month.mean()).reindex(range(1, 13), fill_value=0.0)
    level = steps.cumsum()
    return level - level.mean()


def deseasonalize(series: pd.DataFrame, factors: pd.Series) -> pd.DataFrame:
    """Log rent with the seasonal level (from seasonal_factors) removed."""
    return series.assign(log_rent=series.log_rent - _calendar_month(series.t).map(factors).to_numpy())


def zip_rent_growth(series: pd.DataFrame, method: str = "trend", min_months: int = RENT_MIN_MONTHS) -> pd.DataFrame:
    """Monthly log rent growth per zip, from the segments between breaks.

    method "trend": each segment with at least `min_months` months gets a listing-weighted trend slope.
    method "endpoints": each segment with at least max(min_months, 6) months gets its first-to-last pooled change.
    A zip's rate is the mean of its segments' rates weighted by each segment's total listings; a zip with no
    usable segment gets NaN. growth = exp(rate * 48) - 1, i.e. over four years.
    """
    if method not in ("trend", "endpoints"):
        raise ValueError(f"unknown method {method!r}")
    need = min_months if method == "trend" else max(min_months, 6)
    rate_of = _trend_rate if method == "trend" else _endpoints_rate
    rows = []
    for zip_code, z in add_segments(series).groupby("zip_code"):
        rates, weights = [], []
        for _, seg in z.groupby("segment"):
            if len(seg) >= need:
                rates.append(rate_of(seg))
                weights.append(seg.listings.sum())
        rate = float(np.average(rates, weights=weights)) if rates else np.nan
        rows.append({"zip_code": zip_code, "county_fips": z.county_fips.iloc[0], "rate": rate,
                     "growth": np.expm1(rate * GROWTH_MONTHS), "n_months": len(z), "n_segments": len(rates)})
    return pd.DataFrame(rows)


def county_rent_growth(zip_growth: pd.DataFrame) -> pd.DataFrame:
    """A county's rent growth is the median of its zips' rates (zips without a rate are left out)."""
    z = zip_growth.dropna(subset=["rate"])
    out = z.groupby("county_fips").agg(rate=("rate", "median"), n_zips=("rate", "size")).reset_index()
    out["growth"] = np.expm1(out.rate * GROWTH_MONTHS)
    return out


# Rent-change matrix, SVD and clusters -----------------------------------------------------------
# The SVD works on monthly changes, not levels: a source change shifts a zip's level once, and on levels that
# shift would become a component of its own.

LAST_T = 56  # Dec 2024, counting months from Apr 2020
FILLS = ("zero", "zip_mean", "iterative")


def rent_change_matrix(series: pd.DataFrame) -> pd.DataFrame:
    """Zip x month (t = 1..56) of the monthly change in log rent. NaN where either month is missing (thin)
    or the month is a break."""
    levels = series.pivot(index="zip_code", columns="t", values="log_rent").reindex(columns=range(LAST_T + 1))
    breaks = series.pivot(index="zip_code", columns="t", values="rent_break").reindex(columns=range(LAST_T + 1))
    change = levels.diff(axis=1).loc[:, 1:]
    return change.mask(breaks.loc[:, 1:].eq(True))


def fill_matrix(m: pd.DataFrame, min_observed: float, fill: str, rank: int = 3, tol: float = 1e-8,
                max_iter: int = 200) -> pd.DataFrame:
    """Keep zips with at least `min_observed` of their months observed, then fill the gaps: with 0 ("zero"),
    the zip's mean change ("zip_mean"), or by repeated rank-`rank` SVD reconstruction ("iterative").

    The iterative fill recovers the gaps only when `rank` matches the matrix's real structure; a rank set too
    high lets the extra components fit the gap values themselves, so choose it from the data (the scree)."""
    if fill not in FILLS:
        raise ValueError(f"fill must be one of {FILLS}")
    kept = m[m.notna().mean(axis=1) >= min_observed]
    if fill == "zero":
        return kept.fillna(0.0)
    filled = kept.apply(lambda row: row.fillna(row.mean()), axis=1)
    if fill == "zip_mean":
        return filled
    missing = kept.isna().to_numpy()
    x = filled.to_numpy(float, copy=True)  # a writable copy: the gaps are overwritten in place
    for _ in range(max_iter):
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        recon = (u[:, :rank] * s[:rank]) @ vt[:rank]
        step = np.max(np.abs(recon[missing] - x[missing])) if missing.any() else 0.0
        x[missing] = recon[missing]
        if step < tol:
            break
    return pd.DataFrame(x, index=kept.index, columns=kept.columns)


def rent_svd(filled: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SVD of the column-centered matrix (each month's average change across zips removed, so the components
    describe how zips differ). Returns zip scores (U * S), singular values S, and time components Vt."""
    x = filled.to_numpy(float)
    u, s, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    return u * s, s, vt


def _silhouette(points: np.ndarray, labels: np.ndarray) -> float:
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    scores = []
    for i, li in enumerate(labels):
        own = labels == li
        if own.sum() == 1:
            scores.append(0.0)  # a single-point cluster has no defined silhouette
            continue
        a = d[i, own].sum() / (own.sum() - 1)
        b = min(d[i, labels == lj].mean() for lj in set(labels) if lj != li)
        scores.append((b - a) / max(a, b))
    return float(np.mean(scores))


def cluster(scores: np.ndarray, ks: list[int], seed: int = 0) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """k-means (k-means++ start) for each k, with the mean silhouette of each clustering."""
    from scipy.cluster.vq import kmeans2

    labels, sil = {}, {}
    for k in ks:
        _, lab = kmeans2(scores, k, minit="++", rng=np.random.default_rng(seed))
        labels[k], sil[k] = lab, _silhouette(scores, lab)
    return labels, sil


# Parallel analysis: which components are more than noise. Used for both the rent and the price SVD.

def variance_shares(x: np.ndarray) -> np.ndarray:
    """Share of variance per component of the column-centered matrix."""
    s = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    return s ** 2 / np.sum(s ** 2)


def parallel_analysis(x: np.ndarray, n_perm: int = 200, q: float = 95, seed: int = 0) -> np.ndarray:
    """The q-th percentile of each component's variance share when every column is shuffled across rows on its
    own: that keeps each period's spread but destroys anything rows share across periods (Horn 1965)."""
    rng = np.random.default_rng(seed)
    null = [variance_shares(np.column_stack([rng.permutation(col) for col in x.T])) for _ in range(n_perm)]
    return np.percentile(null, q, axis=0)


def signal_components(x: np.ndarray, null: np.ndarray) -> int:
    """How many leading components explain more than the shuffled data does."""
    above = variance_shares(x) > null
    return int(np.argmin(above)) if not above.all() else len(above)
