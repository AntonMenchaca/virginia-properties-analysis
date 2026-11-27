"""is_market_sale: one column an analysis can filter on to get arm's-length, single-parcel sales.

TRUE when every exclusion flag is FALSE or NULL. NULL means a rule couldn't judge the sale (no
assessment, no square footage), which is not evidence against it. Informational flags (a quick
resale is a real market sale) are left out of the list by the caller.
"""

import duckdb

from src.build.clean.db import CLEAN, add_column
from src.build.clean.sales_basic import SALE_KEYS


def add_is_market_sale(con: duckdb.DuckDBPyConnection, flag_columns: list[str]) -> None:
    if not flag_columns:
        raise ValueError("is_market_sale needs at least one flag column")
    passes = " AND ".join(f"NOT coalesce({c}, FALSE)" for c in flag_columns)
    add_column(con, "sales", "is_market_sale", "BOOLEAN",
               f"SELECT property_id, sale_date, {passes} AS value FROM {CLEAN}.sales", SALE_KEYS)
