"""Price per square foot: flagging sales whose price is implausible for their size.

Fences are Tukey fences on ln(price per sqft), computed per county x property type x sale year,
because price levels differ by place, by type (a condo's ppsf is not a house's) and by year. A
group with too few sales takes the statewide property type x year fences; when that group is too
small too (mostly Condo and Townhouse sales before 2000), the sale isn't judged.

Only sales whose price and size both mean something are judged, and only those set the fences:
in scope, a real (not missing or nominal) price, a real date, not a duplicate sale, not a
multi-parcel row (its price is the whole deed's), and a plausible square footage. Every other sale
gets NULL ("can't judge"); price_per_sqft itself is still stored wherever sqft is positive.
"""

import json

import duckdb
import pandas as pd

from src.build.clean.db import CLEAN, add_column, record_note, record_threshold
from src.build.clean.sales_basic import SALE_KEYS
from src.build.clean.thresholds import IQR_K, MIN_GROUP_N, grouped_iqr_fences

RULE = "flag_ppsf_outlier"
GROUP_COLS = ["county_fips_final", "property_type", "sale_year"]
STATE_COLS = ["property_type", "sale_year"]
SENSITIVITY_K = (1.5, 3.0)


def population_sql() -> str:
    """Sales that are judged and that the fences are computed from."""
    return f"""
        SELECT s.property_id, s.sale_date, s.county_fips_final, s.property_type, year(s.sale_date) AS sale_year,
               ln(s.price_per_sqft) AS log_ppsf
        FROM {CLEAN}.sales AS s JOIN {CLEAN}.properties AS p ON p.id = s.property_id
        WHERE s.price_per_sqft IS NOT NULL
          AND NOT s.flag_out_of_scope_type AND NOT s.flag_missing_price AND NOT s.flag_nominal_price
          AND NOT s.flag_placeholder_date AND NOT s.flag_duplicate_sale
          AND NOT coalesce(s.flag_multi_parcel, FALSE)
          AND NOT coalesce(p.flag_sqft_implausible, FALSE)
    """


def fences(con: duckdb.DuckDBPyConnection, k: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per county x type x year, per type x year) fences on log_ppsf at multiplier k."""
    population = population_sql()
    by_group = grouped_iqr_fences(con, population, "log_ppsf", GROUP_COLS, STATE_COLS, k=k, min_n=MIN_GROUP_N)
    by_state = grouped_iqr_fences(con, population, "log_ppsf", STATE_COLS, [], k=k, min_n=MIN_GROUP_N)
    return by_group, by_state


def flag_sql(con: duckdb.DuckDBPyConnection, k: float) -> str:
    """Every judged sale against its group's fences (statewide type x year fences if the group has none)."""
    by_group, by_state = fences(con, k)
    con.register("ppsf_fences_group", by_group)
    con.register("ppsf_fences_state", by_state)
    return f"""
        SELECT p.property_id, p.sale_date,
               p.log_ppsf NOT BETWEEN coalesce(g.lo, st.lo) AND coalesce(g.hi, st.hi) AS value
        FROM ({population_sql()}) AS p
        LEFT JOIN ppsf_fences_group AS g
               ON g.county_fips_final IS NOT DISTINCT FROM p.county_fips_final
              AND g.property_type = p.property_type AND g.sale_year = p.sale_year
        LEFT JOIN ppsf_fences_state AS st
               ON st.property_type = p.property_type AND st.sale_year = p.sale_year
    """


def add_ppsf_outlier(con: duckdb.DuckDBPyConnection) -> None:
    add_column(con, "sales", "price_per_sqft", "DOUBLE", f"""
        SELECT property_id, sale_date, sale_price / square_footage AS value
        FROM {CLEAN}.sales WHERE square_footage > 0 AND sale_price > 0
    """, SALE_KEYS)
    sensitivity = {}
    for k in SENSITIVITY_K:
        sensitivity[str(k)] = con.execute(f"SELECT count(*) FILTER (WHERE value) FROM ({flag_sql(con, k)})").fetchall()[0][0]
    record_note(con, f"{RULE}_sensitivity", json.dumps(sensitivity))

    add_column(con, "sales", RULE, "BOOLEAN", flag_sql(con, IQR_K), SALE_KEYS)
    record_fences(con, *fences(con, IQR_K))
    con.unregister("ppsf_fences_group")
    con.unregister("ppsf_fences_state")


NO_FENCES = f"no fences: fewer than {MIN_GROUP_N} sales statewide for this type and year; not judged"


def record_fences(con: duckdb.DuckDBPyConnection, by_group: pd.DataFrame, by_state: pd.DataFrame) -> None:
    for row in by_group.itertuples():
        key = f"{row.county_fips_final}|{row.property_type}|{row.sale_year}"
        source = "fallback to state type x year" if row.used_fallback else "own group"
        method = NO_FENCES if pd.isna(row.lo) else f"{IQR_K}xIQR of ln(price per sqft), {source}"
        for name in ("lo", "hi"):
            value = getattr(row, name)
            record_threshold(con, RULE, name, None if pd.isna(value) else float(value),
                             group_key=key, n=int(row.n), method=method)
    for row in by_state.itertuples():
        key = f"state|{row.property_type}|{row.sale_year}"
        method = NO_FENCES if pd.isna(row.lo) else f"{IQR_K}xIQR of ln(price per sqft), state type x year"
        for name in ("lo", "hi"):
            value = getattr(row, name)
            record_threshold(con, RULE, name, None if pd.isna(value) else float(value),
                             group_key=key, n=int(row.n), method=method)
