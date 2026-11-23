"""Data pulls and statistics for the Phase 5 EDA (notebooks/05_eda_kde.ipynb). Read-only on the database.

The population is every market sale in the study window: clean.sales.is_market_sale AND
period = '2020_2024'. Price per sqft is left out (NaN) where the property's square footage is
implausible, since the ratio would then measure the bad sqft, not the price.
"""

import duckdb
import pandas as pd

from src.build.clean.rules import EXCLUSION_FLAGS

RENT_START, RENT_END = "2020-04-01", "2024-12-01"  # rental history starts Apr 2020; the study window ends 2024


def market_sales(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per 2020-2024 market sale, with log price, log price per sqft and region."""
    # LEFT JOINs: a sale with no county or no region stays in, with region NULL, so it gets counted.
    return con.execute("""
        SELECT s.property_id, s.sale_date, year(s.sale_date) AS year, s.property_type,
               s.county_fips_final AS county_fips, r.pdc_name, r.region, s.zip_code, s.latitude, s.longitude,
               s.sale_price, ln(s.sale_price) AS log_price,
               CASE WHEN NOT coalesce(p.flag_sqft_implausible, FALSE) THEN ln(s.price_per_sqft) END AS log_ppsf
        FROM clean.sales s
        LEFT JOIN clean.properties p ON p.id = s.property_id
        LEFT JOIN main.county_region r ON r.county_fips = s.county_fips_final
        WHERE s.is_market_sale AND s.period = '2020_2024'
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
