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


def zip_rent_growth(series: pd.DataFrame, method: str = "trend", min_months: int = 3) -> pd.DataFrame:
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
