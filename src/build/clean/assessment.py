"""Sale price vs. assessed value: pairing each sale with an assessment, and flagging ratio outliers.

County assessors screen out non-market sales with the same idea (a sales-ratio study): a sale far
above or below its assessed value is suspect. The fences are Tukey fences on ln(price / assessment),
computed per county x sale year x assessment offset, because the two pairings sit at different
levels (a prior-year assessment lags one more year of appreciation).

Only sales of houses known to be older are judged. A house built in the sale year or the year
before was usually assessed before it existed, so the assessment values only the lot: of the 11,437
in-scope 2020-2024 sales at 3x their assessment or more, 65% were new construction, 26% older homes
and 9% of unknown age (median price $557k, median assessment $92k). Sales with no build year are
skipped too: in Chesterfield County, 185 of 191 sales at 3x+ in 2024 had no build year and a single
lot-valued assessment ($65k-$95k) in new subdivisions, and no other field (listing tags, first
assessment year) tells new from old reliably. Skipped sales get NULL ("can't judge"), stay out of the
fences, and assessment_ratio_not_judged says why.
"""

import json

import duckdb
import pandas as pd

from src.build.clean.db import CLEAN, add_column, record_note, record_threshold
from src.build.clean.sales_basic import SALE_KEYS
from src.build.clean.thresholds import IQR_K, MIN_GROUP_N, grouped_iqr_fences

RULE = "flag_assessment_ratio"
# Built in the sale year or this many years before: the assessment on file likely predates the house.
NEW_CONSTRUCTION_YEARS = 1
GROUP_COLS = ["county_fips_final", "sale_year", "assessment_offset"]
STATE_COLS = ["sale_year", "assessment_offset"]
SENSITIVITY_K = (1.5, 3.0)
NO_FENCES = f"no fences: fewer than {MIN_GROUP_N} sales statewide for this year and offset; not judged"


def pair_assessments(con: duckdb.DuckDBPyConnection) -> None:
    """Pair each sale with its sale-year assessment, else the prior year's; never a later year.

    A later assessment may already reflect this sale's price, which would make the ratio circular.
    Assessments of 0 or less count as missing.
    """
    pairing = f"""
        SELECT s.property_id, s.sale_date,
               arg_min(t.assessed_value, year(s.sale_date) - t.year) AS assessed_value,
               -min(year(s.sale_date) - t.year) AS assessment_offset
        FROM {CLEAN}.sales AS s
        JOIN main.tax_assessments AS t
          ON t.property_id = s.property_id
         AND t.year IN (year(s.sale_date), year(s.sale_date) - 1)
         AND t.assessed_value > 0
        GROUP BY s.property_id, s.sale_date
    """
    add_column(con, "sales", "assessed_value_paired", "BIGINT",
               f"SELECT property_id, sale_date, assessed_value AS value FROM ({pairing})", SALE_KEYS)
    add_column(con, "sales", "assessment_offset", "INTEGER",
               f"SELECT property_id, sale_date, assessment_offset AS value FROM ({pairing})", SALE_KEYS)
    add_column(con, "sales", "assessment_ratio", "DOUBLE", f"""
        SELECT property_id, sale_date, sale_price / assessed_value_paired AS value
        FROM {CLEAN}.sales WHERE sale_price > 0 AND assessed_value_paired > 0
    """, SALE_KEYS)
    # NULL when year_built is unknown; those sales aren't judged either (see the module docstring).
    add_column(con, "sales", "is_new_construction", "BOOLEAN", f"""
        SELECT s.property_id, s.sale_date, p.year_built >= year(s.sale_date) - {NEW_CONSTRUCTION_YEARS} AS value
        FROM {CLEAN}.sales AS s JOIN {CLEAN}.properties AS p ON p.id = s.property_id
    """, SALE_KEYS)


def threshold_population_sql() -> str:
    """Rows the fences are computed from: clean, in-scope, known older houses, outside any same date + price + zip group.

    Multi-parcel detection uses this flag, so it can't be used here. Leaving out every sale that
    shares a date, price and zip with another is the conservative stand-in: bundled deeds would
    otherwise widen the fences.
    """
    return f"""
        WITH same_price AS (
            SELECT sale_date, sale_price, zip_code, count(*) AS n
            FROM {CLEAN}.sales
            WHERE zip_code IS NOT NULL AND sale_price > 100 AND NOT flag_duplicate_sale
            GROUP BY ALL
        )
        SELECT s.property_id, s.sale_date, s.county_fips_final, year(s.sale_date) AS sale_year,
               s.assessment_offset, ln(s.assessment_ratio) AS log_ratio
        FROM {CLEAN}.sales AS s
        LEFT JOIN same_price AS g USING (sale_date, sale_price, zip_code)
        WHERE s.assessment_ratio IS NOT NULL
          AND NOT s.flag_out_of_scope_type AND NOT s.flag_missing_price AND NOT s.flag_nominal_price
          AND NOT s.flag_placeholder_date AND NOT s.flag_duplicate_sale
          AND s.is_new_construction = FALSE
          AND coalesce(g.n, 1) = 1
    """


def fences(con: duckdb.DuckDBPyConnection, k: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per county x year x offset, per year x offset) fences on log_ratio at multiplier k."""
    population = threshold_population_sql()
    by_group = grouped_iqr_fences(con, population, "log_ratio", GROUP_COLS, STATE_COLS, k=k, min_n=MIN_GROUP_N)
    by_state = grouped_iqr_fences(con, population, "log_ratio", STATE_COLS, [], k=k, min_n=MIN_GROUP_N)
    return by_group, by_state


def flag_sql(con: duckdb.DuckDBPyConnection, k: float) -> str:
    """Every sale with a ratio, judged against its group's fences (state fences if the group has none)."""
    by_group, by_state = fences(con, k)
    con.register("ratio_fences_group", by_group)
    con.register("ratio_fences_state", by_state)
    return f"""
        SELECT s.property_id, s.sale_date,
               ln(s.assessment_ratio) NOT BETWEEN coalesce(g.lo, st.lo) AND coalesce(g.hi, st.hi) AS value
        FROM {CLEAN}.sales AS s
        LEFT JOIN ratio_fences_group AS g
               ON g.county_fips_final IS NOT DISTINCT FROM s.county_fips_final
              AND g.sale_year = year(s.sale_date) AND g.assessment_offset = s.assessment_offset
        LEFT JOIN ratio_fences_state AS st
               ON st.sale_year = year(s.sale_date) AND st.assessment_offset = s.assessment_offset
        WHERE s.assessment_ratio IS NOT NULL AND s.is_new_construction = FALSE
    """


def add_assessment_ratio_flag(con: duckdb.DuckDBPyConnection) -> None:
    sensitivity = {}
    for k in SENSITIVITY_K:
        sensitivity[str(k)] = con.execute(f"SELECT count(*) FILTER (WHERE value) FROM ({flag_sql(con, k)})").fetchone()[0]
    record_note(con, f"{RULE}_sensitivity", json.dumps(sensitivity))
    add_column(con, "sales", "assessment_ratio_not_judged", "VARCHAR", f"""
        SELECT property_id, sale_date,
               CASE WHEN assessment_ratio IS NULL THEN 'no_assessment'
                    WHEN is_new_construction IS NULL THEN 'unknown_year_built'
                    WHEN is_new_construction THEN 'new_construction' END AS value
        FROM {CLEAN}.sales
    """, SALE_KEYS)
    for reason in ("new_construction", "unknown_year_built"):
        n = con.execute(
            f"SELECT count(*) FROM {CLEAN}.sales WHERE assessment_ratio_not_judged = ?", [reason]
        ).fetchone()[0]
        record_note(con, f"{RULE}_skipped_{reason}", str(n))

    add_column(con, "sales", RULE, "BOOLEAN", flag_sql(con, IQR_K), SALE_KEYS)
    record_fences(con, *fences(con, IQR_K))
    con.unregister("ratio_fences_group")
    con.unregister("ratio_fences_state")


def record_fences(con: duckdb.DuckDBPyConnection, by_group: pd.DataFrame, by_state: pd.DataFrame) -> None:
    for row in by_group.itertuples():
        key = f"{row.county_fips_final}|{row.sale_year}|{row.assessment_offset}"
        source = "fallback to state year x offset" if row.used_fallback else "own group"
        method = NO_FENCES if pd.isna(row.lo) else f"{IQR_K}xIQR of ln(price / assessment), {source}"
        for name in ("lo", "hi"):
            value = getattr(row, name)
            record_threshold(con, RULE, name, None if pd.isna(value) else float(value),
                             group_key=key, n=int(row.n), method=method)
    for row in by_state.itertuples():
        key = f"state|{row.sale_year}|{row.assessment_offset}"
        method = NO_FENCES if pd.isna(row.lo) else f"{IQR_K}xIQR of ln(price / assessment), state year x offset"
        for name in ("lo", "hi"):
            value = getattr(row, name)
            record_threshold(con, RULE, name, None if pd.isna(value) else float(value),
                             group_key=key, n=int(row.n), method=method)
