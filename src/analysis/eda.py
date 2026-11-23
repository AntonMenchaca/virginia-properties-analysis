"""Data pulls and statistics for the Phase 5 EDA (notebooks/05_eda_kde.ipynb). Read-only on the database.

The population is every market sale in the study window (clean.sales.is_market_sale AND
period = '2020_2024') whose property's square footage isn't flagged implausible. The registry tags
flag_sqft_implausible for Phases 5, 7 and 8, and the records it catches include whole apartment buildings
sold as one "Condo" or "Single Family" ($47M-$123M, 190,000+ sqft), which aren't homes. A sale with no
square footage stays in, with no price per sqft.
"""

import duckdb
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, skew

from src.build.clean.rules import EXCLUSION_FLAGS

RENT_START, RENT_END = "2020-04-01", "2024-12-01"  # rental history starts Apr 2020; the study window ends 2024
BW_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)  # multiples of Scott's bandwidth for the sensitivity check
GRID_POINTS = 512
# A peak counts as a mode only if it rises at least 1% of the curve's height above its surroundings, so
# floating-point ripples in a flat tail aren't counted.
MODE_PROMINENCE = 0.01


def market_sales(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per 2020-2024 market sale of a home with plausible (or unknown) square footage, with log price,
    log price per sqft and region."""
    # LEFT JOINs: a sale with no county or no region stays in, with region NULL, so it gets counted.
    return con.execute("""
        SELECT s.property_id, s.sale_date, year(s.sale_date) AS year, s.property_type,
               s.county_fips_final AS county_fips, r.pdc_name, r.region, s.zip_code, s.latitude, s.longitude,
               s.sale_price, ln(s.sale_price) AS log_price, ln(s.price_per_sqft) AS log_ppsf
        FROM clean.sales s
        LEFT JOIN clean.properties p ON p.id = s.property_id
        LEFT JOIN main.county_region r ON r.county_fips = s.county_fips_final
        WHERE s.is_market_sale AND s.period = '2020_2024' AND NOT coalesce(p.flag_sqft_implausible, FALSE)
        ORDER BY s.property_id, s.sale_date
    """).df()


def flag_removals(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Per exclusion flag, over every 2020-2024 sale: how many it flags, how many only it flags, how many it
    couldn't judge."""
    rows = []
    for flag in EXCLUSION_FLAGS:
        others = " OR ".join(f"coalesce({f}, FALSE)" for f in EXCLUSION_FLAGS if f != flag)
        flagged, only_flag, not_judged = con.execute(f"""
            SELECT count(*) FILTER (WHERE {flag}),
                   count(*) FILTER (WHERE {flag} AND NOT ({others})),
                   count(*) FILTER (WHERE {flag} IS NULL)
            FROM clean.sales WHERE period = '2020_2024'
        """).fetchone()
        rows.append({"flag": flag, "flagged": flagged, "only_flag": only_flag, "not_judged": not_judged})
    return pd.DataFrame(rows)


def rent_points(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per zip x month of all-bedroom average rent, Apr 2020 - Dec 2024, thin cells left out."""
    return con.execute(f"""
        SELECT m.zip_code, m.month, year(m.month) AS year, m.average AS rent, ln(m.average) AS log_rent, r.region
        FROM clean.market_monthly m
        LEFT JOIN main.zips z ON z.zcta = m.zip_code
        LEFT JOIN main.county_region r ON r.county_fips = z.primary_county_fips
        WHERE m.kind = 'rental' AND m.bedrooms IS NULL AND m.flag_thin_cell = FALSE
          AND m.month BETWEEN DATE '{RENT_START}' AND DATE '{RENT_END}'
        ORDER BY m.zip_code, m.month
    """).df()


def zip_coverage(con: duckdb.DuckDBPyConnection, sales: pd.DataFrame) -> pd.DataFrame:
    """One row per Virginia ZCTA: market sales, how many have price per sqft, and that share."""
    zips = con.execute("""
        SELECT z.zcta, r.region FROM main.zips z
        LEFT JOIN main.county_region r ON r.county_fips = z.primary_county_fips
        ORDER BY z.zcta
    """).df()
    counts = sales.groupby("zip_code").agg(n_sales=("property_id", "size"), n_ppsf=("log_ppsf", "count"))
    cov = zips.merge(counts, left_on="zcta", right_index=True, how="left")
    cov[["n_sales", "n_ppsf"]] = cov[["n_sales", "n_ppsf"]].fillna(0).astype(int)
    cov["ppsf_share"] = cov.n_ppsf / cov.n_sales.where(cov.n_sales > 0)
    return cov


def count_modes(density: np.ndarray) -> int:
    """Number of peaks in a density curve, ignoring ripples under MODE_PROMINENCE of its height."""
    peaks, _ = find_peaks(density, prominence=MODE_PROMINENCE * density.max())
    return len(peaks)


def robust_bw_factor(values: np.ndarray) -> float:
    """Silverman's (1986) rule of thumb, 0.9 * min(sd, IQR / 1.34) * n^(-1/5), as a gaussian_kde bw_method
    factor (the bandwidth divided by the sample sd).

    The project's KDE bandwidth (chosen in notebooks/05_eda_kde.ipynb, Step 3). Scott's rule and scipy's "silverman" scale
    the sd alone, which the long tails of log prices inflate, so they flatten the peak. The IQR ignores the
    tails. When the IQR is 0 (most values identical), the sd alone is used, as Silverman recommends.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    sd = values.std(ddof=1)
    q75, q25 = np.percentile(values, [75, 25])
    spread = min(sd, (q75 - q25) / 1.34) if q75 > q25 else sd
    return 0.9 * spread / sd * len(values) ** -0.2


def bandwidths(values: np.ndarray, factors: tuple[float, ...] = BW_FACTORS) -> pd.DataFrame:
    """KDE of `values` under Scott's rule, scipy's Silverman rule (Scott x 1.059), Silverman's robust rule and
    multiples of Scott's: the bandwidth in data units, the number of modes and where the highest one is.
    NaNs are dropped."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if np.unique(values).size < 2:
        raise ValueError(f"need at least 2 distinct values for a KDE, got {np.unique(values).size}")
    scott = gaussian_kde(values, bw_method="scott").factor
    rules = [("scott", "scott"), ("silverman", "silverman"), ("silverman robust", robust_bw_factor(values)),
             *((f"scott x {f}", scott * f) for f in factors)]
    sd = values.std(ddof=1)  # gaussian_kde scales its factor by the sample sd (ddof=1)
    rows = []
    for name, method in rules:
        kde = gaussian_kde(values, bw_method=method)
        bw = kde.factor * sd
        grid = np.linspace(values.min() - 3 * bw, values.max() + 3 * bw, GRID_POINTS)
        density = kde(grid)
        rows.append({"rule": name, "bw": bw, "n_modes": count_modes(density), "main_mode": grid[density.argmax()]})
    return pd.DataFrame(rows)


def skew_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Skewness of price and price per sqft, raw and logged, per group and for all rows."""
    def row(g: pd.DataFrame) -> dict:
        ppsf = g.log_ppsf.dropna()
        return {"n": len(g), "skew_price": skew(g.sale_price), "skew_log_price": skew(g.log_price),
                "skew_ppsf": skew(np.exp(ppsf)), "skew_log_ppsf": skew(ppsf)}
    rows = {name: row(g) for name, g in df.groupby(by)}
    rows["All"] = row(df)
    return pd.DataFrame.from_dict(rows, orient="index")


def _vars(table: str, first: int, last: int) -> list[str]:
    return [f"{table}_{i:03d}" for i in range(first, last + 1)]


# feature -> (numerator variables, summed; denominator variables, summed, or None for a single estimate).
# A "-" prefix subtracts a variable.
ACS_FEATURES: dict[str, tuple[list[str], list[str] | None]] = {
    "median_home_value": (["B25077_001"], None),
    "median_household_income": (["B19013_001"], None),
    "median_gross_rent": (["B25064_001"], None),
    "median_age": (["B01002_001"], None),
    "median_year_built": (["B25035_001"], None),
    "population": (["B01003_001"], None),
    "owner_share": (["B25003_002"], ["B25003_001"]),
    "bachelors_plus_share": (_vars("B15003", 22, 25), ["B15003_001"]),
    "unemployment_rate": (["B23025_005"], ["B23025_003"]),
    "long_commute_share": (["B08303_012", "B08303_013"], ["B08303_001"]),  # 60+ minutes
    "detached_share": (["B25024_002"], ["B25024_001"]),
    # Households paying 30%+ of income in rent, over those it could be computed for.
    "rent_burden_30plus_share": (_vars("B25070", 7, 10), ["B25070_001", "-B25070_011"]),
}
MASKED_RELIABILITY = ("low", "missing")


def acs_features(con: duckdb.DuckDBPyConnection, vintage: int, geo_level: str, mask_low: bool = True) -> pd.DataFrame:
    """One row per geography, one column per ACS_FEATURES entry. A feature is NaN when any input is missing
    or its denominator is 0; with mask_low, also when any input's reliability is low or missing."""
    needed = sorted({v.lstrip("-") for num, den in ACS_FEATURES.values() for v in num + (den or [])})
    long = con.execute("""
        SELECT geoid, variable, estimate, reliability FROM clean.acs
        WHERE vintage = ? AND geo_level = ? AND variable IN (SELECT unnest(?))
    """, [vintage, geo_level, needed]).df()
    if mask_low:
        long.loc[long.reliability.isin(MASKED_RELIABILITY), "estimate"] = np.nan
    wide = long.pivot(index="geoid", columns="variable", values="estimate").reindex(columns=needed)

    def total(terms: list[str]) -> pd.Series:
        # skipna=False: one missing input makes the whole sum missing, rather than silently smaller.
        parts = [-wide[t[1:]] if t.startswith("-") else wide[t] for t in terms]
        return pd.concat(parts, axis=1).sum(axis=1, skipna=False)

    out = pd.DataFrame(index=wide.index)
    for name, (num, den) in ACS_FEATURES.items():
        out[name] = total(num) if den is None else total(num) / total(den).replace(0, np.nan)
    return out
