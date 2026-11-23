"""Area-level tables: sale listings, zip-level market history and Census ACS estimates.

- listings_sale gets the same period labels as sales, on listed_date.
- market_monthly: a zip's monthly average rent is noisy when few listings back it. n* is the
  smallest listing count from which month-to-month changes are as steady as in well-covered cells;
  rental rows below it are flagged thin. Sale statistics only exist from January 2024, so sale rows
  are flagged as covering that window only.
- acs: each estimate gets its coefficient of variation and a reliability level, and estimates at a
  published limit ("250,000+", "1939-") are flagged.
"""

import json

import duckdb

from src.build.clean.db import CLEAN, KEYS, add_column, record_note, record_threshold
from src.build.clean.sales_basic import WINDOW_END, WINDOW_START
from src.build.clean.thresholds import plateau_min_count

THIN_RULE = "flag_thin_cell"
REF_MIN, TOLERANCE = 30, 0.10
# 90% margin of error -> standard error: ACS margins are published at the 90% level.
Z_90 = 1.645
CV_HIGH, CV_LOW = 0.12, 0.40


def add_listing_period(con: duckdb.DuckDBPyConnection) -> None:
    add_column(con, "listings_sale", "period", "VARCHAR", f"""
        SELECT id, CASE WHEN listed_date < DATE '{WINDOW_START}' THEN 'pre_2020'
                        WHEN listed_date <= DATE '{WINDOW_END}' THEN '2020_2024'
                        ELSE 'post_2024' END AS value
        FROM {CLEAN}.listings_sale WHERE listed_date IS NOT NULL
    """, KEYS["listings_sale"])
    share = con.execute(f"SELECT avg((listing_type IS NULL)::INT) FROM {CLEAN}.listings_sale").fetchall()[0][0]
    # Too sparse to filter on (e.g. to drop new construction or foreclosures); kept as recorded.
    record_note(con, "listing_type_null_share", f"{share:.3f}")


def rent_changes_sql() -> str:
    """|ln(average) - ln(previous month's average)| per zip, all-bedroom rental rows, consecutive months only."""
    return f"""
        WITH r AS (
            SELECT zip_code, month, average, total_listings,
                   lag(average) OVER w AS prev_average, lag(month) OVER w AS prev_month
            FROM {CLEAN}.market_monthly
            WHERE kind = 'rental' AND bedrooms IS NULL AND average > 0
            WINDOW w AS (PARTITION BY zip_code ORDER BY month)
        )
        SELECT zip_code, month, total_listings, abs(ln(average) - ln(prev_average)) AS abs_change
        FROM r WHERE prev_month = month - INTERVAL 1 MONTH
    """


def derive_thin_cell_min(con: duckdb.DuckDBPyConnection) -> int:
    changes = con.execute(rent_changes_sql()).df()
    n_star = plateau_min_count(changes["total_listings"].to_numpy(), changes["abs_change"].to_numpy(),
                               ref_min=REF_MIN, tolerance=TOLERANCE)
    record_threshold(con, THIN_RULE, "n_star", float(n_star), n=len(changes), method=(
        f"smallest listing count from which the median |month-to-month log change| of every larger count "
        f"stays within {TOLERANCE:.0%} of the median for cells with {REF_MIN}+ listings; all-bedroom rental "
        f"rows, consecutive months"
        + (f"; no smaller count qualified, so n* is the reference minimum ({REF_MIN})" if n_star == REF_MIN else "")))
    return n_star


def add_market_flags(con: duckdb.DuckDBPyConnection, n_star: int) -> None:
    keys = KEYS["market_monthly"]
    key_list = ", ".join(keys)
    add_column(con, "market_monthly", THIN_RULE, "BOOLEAN", f"""
        SELECT {key_list}, total_listings < {n_star} AS value FROM {CLEAN}.market_monthly WHERE kind = 'rental'
    """, keys)
    # Rental rows flagged with the cutoff moved two listings either way.
    sensitivity = {}
    for label, n in [("n*-2", n_star - 2), ("n*", n_star), ("n*+2", n_star + 2)]:
        rows = con.execute(f"SELECT count(*) FROM {CLEAN}.market_monthly WHERE kind = 'rental' AND total_listings < {n}").fetchall()[0][0]
        sensitivity[label] = {"value": n, "rows": rows}
    record_note(con, f"{THIN_RULE}_sensitivity", json.dumps(sensitivity))
    add_column(con, "market_monthly", "flag_sale_stats_window", "BOOLEAN", f"""
        SELECT {key_list}, TRUE AS value FROM {CLEAN}.market_monthly WHERE kind = 'sale'
    """, keys)


def add_acs_reliability(con: duckdb.DuckDBPyConnection) -> None:
    keys = KEYS["acs"]
    key_list = ", ".join(keys)
    add_column(con, "acs", "cv", "DOUBLE", f"""
        SELECT {key_list}, (moe / {Z_90}) / estimate AS value FROM {CLEAN}.acs WHERE estimate <> 0
    """, keys)
    add_column(con, "acs", "reliability", "VARCHAR", f"""
        SELECT {key_list},
               CASE WHEN estimate IS NULL THEN 'missing'
                    WHEN estimate = 0 OR moe IS NULL THEN 'undefined'
                    WHEN cv < {CV_HIGH} THEN 'high'
                    WHEN cv <= {CV_LOW} THEN 'medium'
                    ELSE 'low' END AS value
        FROM {CLEAN}.acs
    """, keys)
    # A note of just "-" marks a missing estimate, not one at a published limit.
    add_column(con, "acs", "flag_top_coded", "BOOLEAN", f"""
        SELECT {key_list}, coalesce(estimate_note IS NOT NULL AND estimate_note <> '-', FALSE) AS value FROM {CLEAN}.acs
    """, keys)
