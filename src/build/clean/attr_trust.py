"""Attribute trust: whether a property's current attributes describe the home as it was when it sold.

RentCast's bedrooms, year built and square footage are today's values. A sale years ago may have
been of a smaller or older house. Three levels:

- contradicted: the home was built after the sale; or its own listing just before the sale shows a
  bedroom count two or more away from the record; or its improvements value jumped after the sale by
  more than its county's normal growth for the same pair of assessment years (an addition or a rebuild).
- confirmed: not contradicted, and either its listing matches (bedrooms and year built, where both
  sides have a value) or its improvements growth is inside the county's normal band.

A listing one bedroom off the record is set aside (neither contradicts nor confirms): that gap is how
listings and county records count rooms differently (a den, a basement room), not a change. Its
share is flat across sale years 2020-2024, where a change after the sale would grow with time.
- no_contrary_evidence: everything else.

Contradicting evidence wins over confirming evidence. Square footage is never compared: listing and
county square footage agree within 5% only 57% of the time, even on a property's latest sale.

The growth check judges only homes known to be older. A home built in the sale year or the year
before (or of unknown age) may have been assessed half-built before the sale, so a jump to its
first full assessment says nothing about a change after the sale. Among in-scope 2020-2024 sales
with assessments on both sides, 16.5% of homes built in the sale year or the year before more than
doubled their improvements value, against 4.1% of older homes.
"""

import json

import duckdb
import pandas as pd

from src.build.clean.db import CLEAN, add_column, record_note, record_threshold
from src.build.clean.multi_parcel import LISTING_WINDOW_DAYS
from src.build.clean.sales_basic import SALE_KEYS
from src.build.clean.thresholds import IQR_K, MIN_GROUP_N, grouped_iqr_fences

GROWTH_RULE = "impr_growth_flag"
GROUP_COLS = ["county_fips_final", "impr_before_year", "impr_after_year"]
PAIR_COLS = ["impr_before_year", "impr_after_year"]
SENSITIVITY_K = (1.5, 3.0)
NO_FENCES = f"no fences: fewer than {MIN_GROUP_N} sales statewide for this year pair; not judged"
# A listing one bedroom off the record is set aside, not a contradiction: the +1 and -1 shares don't
# grow with time since the sale (a real change would), and +1 (the record has fewer, i.e. a bedroom
# removed) is the common direction. See the listing_bedrooms_gap build note.
BEDROOM_GAP_TOLERANCE = 1


def _listing_join() -> str:
    return f"""
        FROM {CLEAN}.sales AS s
        JOIN {CLEAN}.properties AS p ON p.id = s.property_id
        JOIN main.listings_sale AS l
          ON l.id = s.property_id
         AND l.listed_date BETWEEN s.sale_date - INTERVAL {LISTING_WINDOW_DAYS} DAY AND s.sale_date
    """


def add_listing_evidence(con: duckdb.DuckDBPyConnection) -> None:
    """Does the property's own listing, listed within the window before the sale, agree with its record?"""
    for field in ("bedrooms", "year_built"):
        add_column(con, "sales", f"listing_{field}_match", "BOOLEAN",
                   f"SELECT s.property_id, s.sale_date, l.{field} = p.{field} AS value {_listing_join()}", SALE_KEYS)
    add_column(con, "sales", "listing_bedrooms_gap", "INTEGER",
               f"SELECT s.property_id, s.sale_date, l.bedrooms - p.bedrooms AS value {_listing_join()}", SALE_KEYS)
    record_bedroom_gaps(con)


def record_bedroom_gaps(con: duckdb.DuckDBPyConnection) -> None:
    """The evidence behind BEDROOM_GAP_TOLERANCE: gaps by size, and the +/-1 share by sale year."""
    pop = f"""
        FROM {CLEAN}.sales
        WHERE listing_bedrooms_gap IS NOT NULL AND period = '2020_2024'
          AND NOT flag_out_of_scope_type AND NOT flag_duplicate_sale
    """
    by_gap = con.execute(f"SELECT listing_bedrooms_gap, count(*) {pop} AND listing_bedrooms_gap <> 0 GROUP BY 1 ORDER BY 1").fetchall()
    by_year = con.execute(f"""
        SELECT year(sale_date), count(*), count(*) FILTER (WHERE listing_bedrooms_gap = 1),
               count(*) FILTER (WHERE listing_bedrooms_gap = -1)
        {pop} GROUP BY 1 ORDER BY 1
    """).fetchall()
    record_note(con, "listing_bedrooms_gap", json.dumps({
        "by_gap": {str(g): n for g, n in by_gap},
        "by_sale_year": {str(y): {"sales": n, "gap_plus_1": p, "gap_minus_1": m} for y, n, p, m in by_year},
    }))


def add_improvements_growth(con: duckdb.DuckDBPyConnection) -> None:
    """Improvements value at the latest assessment at or before the sale year vs the latest one after it."""
    years = f"""
        SELECT s.property_id, s.sale_date,
               max(t.year) FILTER (WHERE t.year <= year(s.sale_date)) AS before_year,
               max(t.year) FILTER (WHERE t.year > year(s.sale_date)) AS after_year
        FROM {CLEAN}.sales AS s
        JOIN main.tax_assessments AS t ON t.property_id = s.property_id AND t.improvements_value > 0
        GROUP BY s.property_id, s.sale_date
    """
    add_column(con, "sales", "impr_before_year", "INTEGER",
               f"SELECT property_id, sale_date, before_year AS value FROM ({years})", SALE_KEYS)
    add_column(con, "sales", "impr_after_year", "INTEGER",
               f"SELECT property_id, sale_date, after_year AS value FROM ({years})", SALE_KEYS)
    add_column(con, "sales", "impr_growth_log", "DOUBLE", f"""
        SELECT s.property_id, s.sale_date, ln(a.improvements_value / b.improvements_value) AS value
        FROM {CLEAN}.sales AS s
        JOIN main.tax_assessments AS b ON b.property_id = s.property_id AND b.year = s.impr_before_year
        JOIN main.tax_assessments AS a ON a.property_id = s.property_id AND a.year = s.impr_after_year
    """, SALE_KEYS)


def population_sql() -> str:
    """Sales whose growth is judged and that the growth fences are computed from."""
    return f"""
        SELECT property_id, sale_date, county_fips_final, impr_before_year, impr_after_year, impr_growth_log
        FROM {CLEAN}.sales
        WHERE impr_growth_log IS NOT NULL
          AND NOT flag_out_of_scope_type AND NOT flag_duplicate_sale
          AND is_new_construction = FALSE
    """


def fences(con: duckdb.DuckDBPyConnection, k: float) -> pd.DataFrame:
    """Fences on impr_growth_log per county x year pair, falling back to the statewide year pair."""
    return grouped_iqr_fences(con, population_sql(), "impr_growth_log", GROUP_COLS, PAIR_COLS, k=k, min_n=MIN_GROUP_N)


def judged_sql(con: duckdb.DuckDBPyConnection, k: float) -> str:
    """(property_id, sale_date, above, inside) for every judged sale, with the fences at multiplier k."""
    con.register("growth_fences", fences(con, k))
    return f"""
        SELECT p.property_id, p.sale_date,
               p.impr_growth_log > g.hi AS above,
               p.impr_growth_log BETWEEN g.lo AND g.hi AS inside
        FROM ({population_sql()}) AS p
        LEFT JOIN growth_fences AS g
               ON g.county_fips_final IS NOT DISTINCT FROM p.county_fips_final
              AND g.impr_before_year = p.impr_before_year AND g.impr_after_year = p.impr_after_year
    """


def add_attr_trust(con: duckdb.DuckDBPyConnection) -> None:
    sensitivity = {}
    for k in SENSITIVITY_K:
        sensitivity[str(k)] = con.execute(f"SELECT count(*) FILTER (WHERE above) FROM ({judged_sql(con, k)})").fetchall()[0][0]
    record_note(con, f"{GROWTH_RULE}_sensitivity", json.dumps(sensitivity))

    judged = judged_sql(con, IQR_K)
    add_column(con, "sales", GROWTH_RULE, "BOOLEAN",
               f"SELECT property_id, sale_date, above AS value FROM ({judged})", SALE_KEYS)
    add_column(con, "sales", "attr_trust", "VARCHAR", f"""
        SELECT s.property_id, s.sale_date,
               CASE WHEN coalesce(p.year_built > year(s.sale_date), FALSE)
                         OR coalesce(NOT s.bedrooms_agree, FALSE)
                         OR coalesce(s.{GROWTH_RULE}, FALSE) THEN 'contradicted'
                    WHEN (coalesce(s.bedrooms_agree, TRUE) AND coalesce(s.listing_year_built_match, TRUE)
                          AND (s.bedrooms_agree IS NOT NULL OR s.listing_year_built_match IS NOT NULL))
                         OR coalesce(j.inside, FALSE) THEN 'confirmed'
                    ELSE 'no_contrary_evidence' END AS value
        FROM (SELECT *, CASE WHEN listing_bedrooms_gap = 0 THEN TRUE
                             WHEN abs(listing_bedrooms_gap) > {BEDROOM_GAP_TOLERANCE} THEN FALSE
                        END AS bedrooms_agree  -- NULL: no listing, or a gap within the tolerance (set aside)
              FROM {CLEAN}.sales) AS s
        JOIN {CLEAN}.properties AS p ON p.id = s.property_id
        LEFT JOIN ({judged}) AS j USING (property_id, sale_date)
    """, SALE_KEYS)
    record_fences(con, fences(con, IQR_K))
    con.unregister("growth_fences")


def record_fences(con: duckdb.DuckDBPyConnection, by_group: pd.DataFrame) -> None:
    for row in by_group.itertuples():
        key = f"{row.county_fips_final}|{row.impr_before_year}|{row.impr_after_year}"
        source = "fallback to state year pair" if row.used_fallback else "own group"
        method = NO_FENCES if pd.isna(row.hi) else f"{IQR_K}xIQR of ln(improvements growth), {source}"
        for name in ("lo", "hi"):
            value = getattr(row, name)
            record_threshold(con, GROWTH_RULE, name, None if pd.isna(value) else float(value),
                             group_key=key, n=int(row.n), method=method)
