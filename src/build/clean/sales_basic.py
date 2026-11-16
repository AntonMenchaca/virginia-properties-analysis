"""Sale flags that need no data-derived threshold: scope, price, dates, resales, duplicate sales.

Every cutoff here is fixed and stated with its reason. The data-derived rules (assessment
ratio, multi-parcel deeds, price per sqft) build on these columns.
"""

import duckdb

from src.build.clean.db import CLEAN, add_column

SALE_KEYS = ["property_id", "sale_date"]
# User decision: residential market sales.
IN_SCOPE_TYPES = ("Single Family", "Condo", "Townhouse", "Manufactured")
# Deed transfers for nominal consideration ($0, $1, $10...) aren't market prices.
NOMINAL_PRICE_MAX = 100
# 1899-12-30 is a spreadsheet zero date and 1800-01-01 a filler; no real sale here predates 1900.
PLACEHOLDER_BEFORE = "1900-01-01"
WINDOW_START, WINDOW_END = "2020-01-01", "2024-12-31"
# A sale followed by another one day later is a double closing or a re-recording: the later
# sale is the one to the end buyer, so the earlier one is flagged.
SAME_DAY_RESALE_DAYS = 1
# A resale 2-90 days after the previous sale is often a flip: a real market sale, so this flag is
# informational and marks the later sale.
QUICK_RESALE_MIN_DAYS, QUICK_RESALE_MAX_DAYS = 2, 90
CONTEXT_COLUMNS = ["property_type", "county_fips_final", "zip_code", "latitude", "longitude", "square_footage"]


def add_property_context(con: duckdb.DuckDBPyConnection) -> None:
    """Copy the property columns the sale rules group or judge by onto each sale."""
    types = dict(con.execute(
        "SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = ? AND table_name = 'properties'",
        [CLEAN],
    ).fetchall())
    missing = [c for c in CONTEXT_COLUMNS if c not in types]
    if missing:
        # county_fips_final comes from the county step; running sales first is a build-order bug.
        raise ValueError(f"{CLEAN}.properties is missing {missing}; run the property steps before the sale steps")
    for column in CONTEXT_COLUMNS:
        add_column(con, "sales", column, types[column], f"""
            SELECT s.property_id, s.sale_date, p.{column} AS value
            FROM {CLEAN}.sales AS s JOIN {CLEAN}.properties AS p ON p.id = s.property_id
        """, SALE_KEYS)


def add_scope_and_price_flags(con: duckdb.DuckDBPyConnection) -> None:
    in_scope = ", ".join(f"'{t}'" for t in IN_SCOPE_TYPES)
    # A missing type can't be shown to be residential, so it's out of scope (TRUE, not NULL).
    add_column(con, "sales", "flag_out_of_scope_type", "BOOLEAN",
               f"SELECT property_id, sale_date, coalesce(property_type NOT IN ({in_scope}), TRUE) AS value FROM {CLEAN}.sales",
               SALE_KEYS)
    add_column(con, "sales", "flag_missing_price", "BOOLEAN",
               f"SELECT property_id, sale_date, sale_price IS NULL AS value FROM {CLEAN}.sales", SALE_KEYS)
    add_column(con, "sales", "flag_nominal_price", "BOOLEAN",
               f"SELECT property_id, sale_date, sale_price <= {NOMINAL_PRICE_MAX} AS value FROM {CLEAN}.sales",
               SALE_KEYS)


def add_date_flags(con: duckdb.DuckDBPyConnection) -> None:
    add_column(con, "sales", "flag_placeholder_date", "BOOLEAN",
               f"SELECT property_id, sale_date, sale_date < DATE '{PLACEHOLDER_BEFORE}' AS value FROM {CLEAN}.sales",
               SALE_KEYS)
    # Sales outside 2020-2024 stay: the repeat-sales index pairs them with in-window sales.
    add_column(con, "sales", "period", "VARCHAR", f"""
        SELECT property_id, sale_date,
               CASE WHEN sale_date < DATE '{WINDOW_START}' THEN 'pre_2020'
                    WHEN sale_date <= DATE '{WINDOW_END}' THEN '2020_2024'
                    ELSE 'post_2024' END AS value
        FROM {CLEAN}.sales
    """, SALE_KEYS)


def add_resale_flags(con: duckdb.DuckDBPyConnection) -> None:
    gaps = f"""
        SELECT property_id, sale_date,
               date_diff('day', sale_date, lead(sale_date) OVER w) AS days_to_next,
               date_diff('day', lag(sale_date) OVER w, sale_date) AS days_since_prev
        FROM {CLEAN}.sales
        WINDOW w AS (PARTITION BY property_id ORDER BY sale_date)
    """
    add_column(con, "sales", "flag_same_day_resale", "BOOLEAN",
               f"SELECT property_id, sale_date, coalesce(days_to_next <= {SAME_DAY_RESALE_DAYS}, FALSE) AS value FROM ({gaps})",
               SALE_KEYS)
    add_column(con, "sales", "flag_quick_resale", "BOOLEAN", f"""
        SELECT property_id, sale_date,
               coalesce(days_since_prev BETWEEN {QUICK_RESALE_MIN_DAYS} AND {QUICK_RESALE_MAX_DAYS}, FALSE) AS value
        FROM ({gaps})
    """, SALE_KEYS)


def add_duplicate_sale(con: duckdb.DuckDBPyConnection) -> None:
    """A duplicate record's sale is the same sale as its kept twin's when both fall on the same date."""
    add_column(con, "sales", "flag_duplicate_sale", "BOOLEAN", f"""
        SELECT s.property_id, s.sale_date,
               coalesce(p.flag_duplicate_record AND k.property_id IS NOT NULL, FALSE) AS value
        FROM {CLEAN}.sales AS s
        JOIN {CLEAN}.properties AS p ON p.id = s.property_id
        LEFT JOIN {CLEAN}.sales AS k ON k.property_id = p.duplicate_of AND k.sale_date = s.sale_date
    """, SALE_KEYS)
