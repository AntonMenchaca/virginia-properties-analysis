"""Rent growth for Phase 6 (notebooks/06_price_growth.ipynb), from RentCast's monthly zip averages.

RentCast changes the source behind a zip's series now and then, which shows up as a jump that isn't the
market (clean.market_monthly.flag_rent_break). So growth is only ever measured inside the stretches between
those breaks, and a region's growth is the median of its zips' growth, never one listing-weighted average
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


# Rent-change matrix, and testing a matrix of changes for shared patterns (SVD) ----------------------

LAST_T = 56  # Dec 2024, counting months from Apr 2020


def rent_change_matrix(series: pd.DataFrame) -> pd.DataFrame:
    """Zip x month (t = 1..56) of the monthly change in log rent. NaN where either month is missing (thin)
    or the month is a break."""
    levels = series.pivot(index="zip_code", columns="t", values="log_rent").reindex(columns=range(LAST_T + 1))
    breaks = series.pivot(index="zip_code", columns="t", values="rent_break").reindex(columns=range(LAST_T + 1))
    change = levels.diff(axis=1).loc[:, 1:]
    return change.mask(breaks.loc[:, 1:].eq(True))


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


def resample_cell_medians(cells: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """One draw of pure sampling noise in a rows x cols matrix of cell medians. `cells` has one row per sale:
    row, col, value. Each cell's values are centred on their own median and resampled with replacement at the
    cell's size, so a draw keeps every cell's size and spread but nothing about where the cell is centred."""
    centred = cells.value - cells.groupby(["row", "col"]).value.transform("median")
    keys = pd.MultiIndex.from_frame(cells[["row", "col"]])
    rows, cols = keys.levels[0], keys.levels[1]
    out = np.full((len(rows), len(cols)), np.nan)
    for (r, c), vals in centred.groupby([cells.row, cells.col]):
        out[rows.get_loc(r), cols.get_loc(c)] = np.median(rng.choice(vals.to_numpy(), len(vals)))
    return out


def sampling_null(cells: pd.DataFrame, transform=None, n_sim: int = 200, q: float = 95, seed: int = 0) -> np.ndarray:
    """The q-th percentile of each component's variance share when the matrix is pure sampling noise: cell medians
    redrawn by resample_cell_medians, differenced along the columns, then `transform`ed as the real matrix was.

    For a matrix of period-to-period changes this replaces parallel_analysis: differencing ties each row's
    neighbouring columns together (one noisy level enters two changes, with opposite signs), and shuffling
    columns destroys that tie, so the shuffled baseline sits too low and noise passes for shared timing."""
    rng = np.random.default_rng(seed)
    transform = transform or (lambda x: x)
    sims = [variance_shares(transform(np.diff(resample_cell_medians(cells, rng), axis=1))) for _ in range(n_sim)]
    return np.percentile(sims, q, axis=0)


def signal_components(x: np.ndarray, null: np.ndarray) -> int:
    """How many leading components explain more than the shuffled data does."""
    above = variance_shares(x) > null
    return int(np.argmin(above)) if not above.all() else len(above)
