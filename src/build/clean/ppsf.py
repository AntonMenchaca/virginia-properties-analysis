"""Price per square foot: flagging sales whose price is implausible for their size.

Fences are per county x type x year, and a thin group falls back to the county's pooled years, then to
statewide fences (see the README).
"""

import json

import duckdb
import pandas as pd

from src.build.clean.db import CLEAN, add_column, record_note, record_threshold
from src.build.clean.sales_basic import SALE_KEYS, WINDOW_END, WINDOW_START
from src.build.clean.thresholds import IQR_K, MIN_GROUP_N, grouped_iqr_fences

RULE = "flag_ppsf_outlier"
GROUP_COLS = ["county_fips_final", "property_type", "sale_year"]
STATE_COLS = ["property_type", "sale_year"]
POOLED_COLS = ["county_fips_final", "property_type"]
SENSITIVITY_K = (1.5, 3.0)
TIERS = {"own": "own group", "pooled": "county x type, 2020-2024 pooled", "state": "state type x year", "none": "not judged"}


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


def state_medians_sql() -> str:
    """Statewide median log_ppsf per type x year, for groups big enough to anchor a shift."""
    return f"""
        SELECT property_type, sale_year, median(log_ppsf) AS state_median
        FROM ({population_sql()}) GROUP BY ALL HAVING count(*) >= {MIN_GROUP_N}
    """


def fences(con: duckdb.DuckDBPyConnection, k: float) -> pd.DataFrame:
    """Effective fences per county x type x year group, with the tier they came from."""
    population = population_sql()
    own = grouped_iqr_fences(con, population, "log_ppsf", GROUP_COLS, [], k=k, min_n=MIN_GROUP_N)
    state = grouped_iqr_fences(con, population, "log_ppsf", STATE_COLS, [], k=k, min_n=MIN_GROUP_N)
    pooled = grouped_iqr_fences(con, f"""
        SELECT p.county_fips_final, p.property_type, p.log_ppsf - m.state_median AS rel_ppsf
        FROM ({population}) AS p JOIN ({state_medians_sql()}) AS m USING (property_type, sale_year)
        WHERE p.sale_year BETWEEN year(DATE '{WINDOW_START}') AND year(DATE '{WINDOW_END}')
    """, "rel_ppsf", POOLED_COLS, [], k=k, min_n=MIN_GROUP_N)
    medians = con.execute(state_medians_sql()).df()
    g = (own.merge(pooled[[*POOLED_COLS, "lo", "hi"]], on=POOLED_COLS, how="left", suffixes=("", "_pooled"))
            .merge(state[[*STATE_COLS, "lo", "hi", "n"]], on=STATE_COLS, how="left", suffixes=("", "_state"))
            .merge(medians, on=STATE_COLS, how="left"))
    has_own, has_pooled = g["lo"].notna(), g["lo_pooled"].notna() & g["state_median"].notna()
    has_state = g["lo_state"].notna()
    g["tier"] = [TIERS["own"] if o else TIERS["pooled"] if p else TIERS["state"] if s else TIERS["none"]
                 for o, p, s in zip(has_own, has_pooled, has_state)]
    for side in ("lo", "hi"):
        g[side] = g[side].where(has_own, (g["state_median"] + g[f"{side}_pooled"]).where(has_pooled, g[f"{side}_state"]))
    return g[[*GROUP_COLS, "lo", "hi", "n", "tier"]].merge(
        state[[*STATE_COLS, "lo", "hi", "n"]].rename(columns={"lo": "state_lo", "hi": "state_hi", "n": "state_n"}),
        on=STATE_COLS, how="left")


def flag_sql(con: duckdb.DuckDBPyConnection, k: float) -> str:
    """Every judged sale against its group's effective fences; NULL where there are none."""
    con.register("ppsf_fences", fences(con, k))
    return f"""
        SELECT p.property_id, p.sale_date, f.tier,
               p.log_ppsf NOT BETWEEN f.lo AND f.hi AS value
        FROM ({population_sql()}) AS p
        JOIN ppsf_fences AS f
          ON f.county_fips_final IS NOT DISTINCT FROM p.county_fips_final
         AND f.property_type = p.property_type AND f.sale_year = p.sale_year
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

    judged = flag_sql(con, IQR_K)
    add_column(con, "sales", RULE, "BOOLEAN", f"SELECT property_id, sale_date, value FROM ({judged})", SALE_KEYS)
    source = dict(con.execute(f"SELECT tier, count(*) FROM ({judged}) GROUP BY 1").fetchall())
    record_note(con, f"{RULE}_fence_source", json.dumps({name: source.get(name, 0) for name in TIERS.values()}))
    record_fences(con, fences(con, IQR_K))
    con.unregister("ppsf_fences")


NO_FENCES = f"no fences: fewer than {MIN_GROUP_N} sales statewide for this type and year; not judged"


def record_fences(con: duckdb.DuckDBPyConnection, by_group: pd.DataFrame) -> None:
    source = {TIERS["own"]: "own group",
              TIERS["pooled"]: "fallback to county x type, 2020-2024 pooled, shifted to the state type x year median",
              TIERS["state"]: "fallback to state type x year"}
    for row in by_group.itertuples():
        key = f"{row.county_fips_final}|{row.property_type}|{row.sale_year}"
        method = NO_FENCES if row.tier == TIERS["none"] else f"{IQR_K}xIQR of ln(price per sqft), {source[row.tier]}"
        for name in ("lo", "hi"):
            value = getattr(row, name)
            record_threshold(con, RULE, name, None if pd.isna(value) else float(value),
                             group_key=key, n=int(row.n), method=method)
    for row in by_group.drop_duplicates(STATE_COLS).itertuples():
        key = f"state|{row.property_type}|{row.sale_year}"
        method = NO_FENCES if pd.isna(row.state_lo) else f"{IQR_K}xIQR of ln(price per sqft), state type x year"
        for name, value in (("lo", row.state_lo), ("hi", row.state_hi)):
            record_threshold(con, RULE, name, None if pd.isna(value) else float(value),
                             group_key=key, n=int(row.state_n), method=method)
