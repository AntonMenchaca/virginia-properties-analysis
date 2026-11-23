"""Area-level tables: sale listings, zip-level market history and Census ACS estimates.

- listings_sale gets the same period labels as sales, on listed_date.
- market_monthly: a zip's monthly average rent is noisy when few listings back it. Rental rows under
  30 listings are flagged thin. That count is a convention, not derived: noise falls steadily with the
  listing count and never levels off, so no count is "enough" (the noise curve is recorded as
  evidence). Separately, a series can jump in level when RentCast's sources change (July 2021,
  March 2023), however many listings back it: flag_rent_break marks the month a series' rent or
  listing count moved far more than is normal for a cell its size, so growth isn't measured across
  it. Sale statistics only exist from January 2024, so sale rows are flagged as covering that window.
- acs: each estimate gets its coefficient of variation and a reliability level, and estimates at a
  published limit ("250,000+", "1939-") are flagged.
"""

import json

import duckdb

import pandas as pd

from src.build.clean.db import CLEAN, KEYS, add_column, record_note, record_threshold
from src.build.clean.sales_basic import WINDOW_END, WINDOW_START
from src.build.clean.thresholds import IQR_K, MIN_GROUP_N, grouped_iqr_fences

THIN_RULE = "flag_thin_cell"
# The usual minimum for a stable mean; stated as a convention because the data has no plateau to derive one from.
THIN_MIN = 30
BREAK_RULE = "flag_rent_break"
# Below 5 listings the same listing repeats month to month and one listing in or out moves the
# average ~18%, so a rent jump there says little about the series (clean_evidence, rent-break Steps 1, 4, 6).
RENT_MIN_LISTINGS = 5
# A listing-count jump means a source change only in cells big enough not to move in whole-listing steps.
COUNT_MIN_LISTINGS = THIN_MIN
BAND_EDGES = (3, 5, 10, 30, 100, 300)
BREAK_SENSITIVITY = [(1.5, RENT_MIN_LISTINGS), (IQR_K, 3), (IQR_K, RENT_MIN_LISTINGS), (IQR_K, 10)]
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


def _band(col: str) -> str:
    """Listing band label for a listing count: '1', '2', '3-4', '5-9', ..., '300+'."""
    edges = [1, 2, *BAND_EDGES]
    cases = " ".join(f"WHEN {col} < {hi} THEN '{lo}'" if hi - lo == 1 else f"WHEN {col} < {hi} THEN '{lo}-{hi - 1}'"
                     for lo, hi in zip(edges, edges[1:]))
    return f"CASE {cases} ELSE '{edges[-1]}+' END"


def record_thin_cell_min(con: duckdb.DuckDBPyConnection) -> int:
    """Record n* (the convention) with the noise curve it rests on; return it."""
    changes = con.execute(rent_changes_sql()).df()
    noise = con.execute(f"""
        SELECT {_band("total_listings")} AS band, median(abs_change) FROM ({rent_changes_sql()})
        GROUP BY 1 ORDER BY min(total_listings)
    """).fetchall()
    record_note(con, "rent_noise_by_listings", json.dumps({band: round(v, 4) for band, v in noise}))
    record_threshold(con, THIN_RULE, "n_star", float(THIN_MIN), n=len(changes), method=(
        f"convention: under {THIN_MIN} listings. The median |month-to-month log change| of a zip's rent falls "
        f"steadily with its listing count and never levels off (rent_noise_by_listings note), so no count can be "
        f"derived as enough; {THIN_MIN} is the usual minimum for a stable mean"))
    return THIN_MIN


def series_changes_sql() -> str:
    """Every rental row with a previous month in the same zip x bedroom series: its log changes and band."""
    return f"""
        WITH r AS (
            SELECT zip_code, kind, month, bedrooms, average, total_listings,
                   lag(average) OVER w AS prev_average, lag(total_listings) OVER w AS prev_listings,
                   lag(month) OVER w AS prev_month
            FROM {CLEAN}.market_monthly
            WHERE kind = 'rental' AND average > 0 AND total_listings > 0
            WINDOW w AS (PARTITION BY zip_code, bedrooms ORDER BY month)
        )
        SELECT zip_code, kind, month, bedrooms,
               CASE WHEN bedrooms IS NULL THEN 'all' ELSE 'split' END AS series,
               ln(average / prev_average) AS rent_change_log,
               ln(total_listings / prev_listings) AS listing_change_log,
               least(total_listings, prev_listings) AS min_listings,
               {_band("least(total_listings, prev_listings)")} AS band
        FROM r WHERE prev_month = month - INTERVAL 1 MONTH
    """


def break_fences(con: duckdb.DuckDBPyConnection, value_col: str, min_listings: int, k: float) -> pd.DataFrame:
    """Fences per series type x listing band, from 2020-2024 changes with both months at min_listings+."""
    source = f"""
        SELECT * FROM ({series_changes_sql()})
        WHERE month BETWEEN DATE '{WINDOW_START}' AND DATE '{WINDOW_END}' AND min_listings >= {min_listings}
    """
    return grouped_iqr_fences(con, source, value_col, ["series", "band"], [], k=k, min_n=MIN_GROUP_N)


def judged_sql(con: duckdb.DuckDBPyConnection, k: float, rent_min: int) -> str:
    """Per judged change: is the rent / listing-count change outside its fences (NULL when not judged)."""
    con.register("rent_fences", break_fences(con, "rent_change_log", rent_min, k))
    con.register("count_fences", break_fences(con, "listing_change_log", COUNT_MIN_LISTINGS, k))
    return f"""
        SELECT c.*,
               CASE WHEN c.min_listings >= {rent_min} AND rf.lo IS NOT NULL
                    THEN c.rent_change_log NOT BETWEEN rf.lo AND rf.hi END AS rent_out,
               CASE WHEN c.min_listings >= {COUNT_MIN_LISTINGS} AND cf.lo IS NOT NULL
                    THEN c.listing_change_log NOT BETWEEN cf.lo AND cf.hi END AS count_out
        FROM ({series_changes_sql()}) AS c
        LEFT JOIN rent_fences AS rf USING (series, band)
        LEFT JOIN count_fences AS cf USING (series, band)
    """


def add_rent_breaks(con: duckdb.DuckDBPyConnection) -> None:
    keys = KEYS["market_monthly"]
    key_list = ", ".join(keys)
    for column in ("rent_change_log", "listing_change_log"):
        add_column(con, "market_monthly", column, "DOUBLE", f"SELECT {key_list}, {column} AS value FROM ({series_changes_sql()})", keys)

    sensitivity = {}
    for k, rent_min in BREAK_SENSITIVITY:
        sensitivity[f"{k}xIQR, min {rent_min}"] = con.execute(f"""
            SELECT count(*) FROM ({judged_sql(con, k, rent_min)})
            WHERE (coalesce(rent_out, FALSE) OR coalesce(count_out, FALSE))
              AND month BETWEEN DATE '{WINDOW_START}' AND DATE '{WINDOW_END}'
        """).fetchall()[0][0]
    record_note(con, f"{BREAK_RULE}_sensitivity", json.dumps(sensitivity))

    judged = judged_sql(con, IQR_K, RENT_MIN_LISTINGS)
    add_column(con, "market_monthly", BREAK_RULE, "BOOLEAN", f"""
        SELECT {key_list}, CASE WHEN coalesce(rent_out, FALSE) OR coalesce(count_out, FALSE) THEN TRUE
                                WHEN rent_out IS NOT NULL OR count_out IS NOT NULL THEN FALSE END AS value
        FROM ({judged})
    """, keys)
    add_column(con, "market_monthly", "rent_break_signal", "VARCHAR", f"""
        SELECT {key_list}, CASE WHEN rent_out AND count_out THEN 'both' WHEN rent_out THEN 'rent'
                                WHEN count_out THEN 'listings' END AS value
        FROM ({judged}) WHERE coalesce(rent_out, FALSE) OR coalesce(count_out, FALSE)
    """, keys)
    for signal, column, rent_min in [("rent", "rent_change_log", RENT_MIN_LISTINGS),
                                     ("listings", "listing_change_log", COUNT_MIN_LISTINGS)]:
        for row in break_fences(con, column, rent_min, IQR_K).itertuples():
            method = (f"no fences: fewer than {MIN_GROUP_N} 2020-2024 changes in this series type and band; not judged"
                      if pd.isna(row.lo) else
                      f"{IQR_K}xIQR of the month-to-month log {signal} change, 2020-2024, both months {rent_min}+ listings")
            for name in ("lo", "hi"):
                value = getattr(row, name)
                record_threshold(con, BREAK_RULE, f"{signal}_{name}", None if pd.isna(value) else float(value),
                                 group_key=f"{row.series}|{row.band}", n=int(row.n), method=method)
    con.unregister("rent_fences")
    con.unregister("count_fences")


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
