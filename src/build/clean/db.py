"""Shared helpers for the clean schema in data/va.duckdb.

The clean schema holds copies of the main tables with extra columns (flags, levels, and the
values the rules judge). Main-schema tables are only ever read, never written.
"""

import duckdb

CLEAN = "clean"

# Columns that identify one row in each table; add_column joins on these.
KEYS: dict[str, list[str]] = {
    "properties": ["id"],
    "sales": ["property_id", "sale_date"],
    "listings_sale": ["id"],
    "listings_sale_history": ["property_id", "event", "listed_date"],
    "tax_assessments": ["property_id", "year"],
    "market_monthly": ["zip_code", "kind", "month", "bedrooms"],
    "acs": ["vintage", "geo_level", "geoid", "variable"],
}


def load_spatial(con: duckdb.DuckDBPyConnection) -> None:
    """Load DuckDB's spatial extension with points read as (longitude, latitude).

    DuckDB 2.0 makes the axis order an explicit choice (2.1 defaults to x/y). Every query here
    builds points as ST_Point(longitude, latitude), so x/y is the only order that's right.
    """
    con.install_extension("spatial")
    con.load_extension("spatial")
    con.execute("SET geometry_always_xy = true")


def init_clean(con: duckdb.DuckDBPyConnection) -> None:
    """Rebuild the clean schema from nothing, so a rerun never sees columns from the last build."""
    con.execute(f"DROP SCHEMA IF EXISTS {CLEAN} CASCADE")
    con.execute(f"CREATE SCHEMA {CLEAN}")
    con.execute(f"""
        CREATE TABLE {CLEAN}.rule_thresholds (
            rule VARCHAR, name VARCHAR, group_key VARCHAR, value DOUBLE, n BIGINT, method VARCHAR
        )
    """)
    con.execute(f"CREATE TABLE {CLEAN}.build_notes (topic VARCHAR, value VARCHAR)")


def copy_base(con: duckdb.DuckDBPyConnection, table: str) -> None:
    con.execute(f"CREATE TABLE {CLEAN}.{table} AS SELECT * FROM main.{table}")


def add_column(
    con: duckdb.DuckDBPyConnection, table: str, column: str, sql_type: str, select_sql: str, keys: list[str]
) -> None:
    """Add `column` to clean.<table>, filled from select_sql (the key columns plus `value`).

    Rows select_sql doesn't return stay NULL. Keys match with IS NOT DISTINCT FROM, so a NULL key
    (market_monthly.bedrooms = NULL means all bedroom counts) still finds its row.
    """
    key_list = ", ".join(keys)
    n_dupes = con.execute(
        f"SELECT count(*) FROM (SELECT {key_list} FROM ({select_sql}) GROUP BY ALL HAVING count(*) > 1)"
    ).fetchone()[0]
    if n_dupes:
        raise ValueError(f"{table}.{column}: select returned {n_dupes} duplicate keys on ({key_list})")

    con.execute(f"ALTER TABLE {CLEAN}.{table} ADD COLUMN {column} {sql_type}")
    match = " AND ".join(f"t.{k} IS NOT DISTINCT FROM s.{k}" for k in keys)
    con.execute(f"""
        UPDATE {CLEAN}.{table} AS t SET {column} = s.value
        FROM ({select_sql}) AS s
        WHERE {match}
    """)


def record_threshold(
    con: duckdb.DuckDBPyConnection, rule: str, name: str, value: float, *,
    group_key: str | None = None, n: int | None = None, method: str,
) -> None:
    con.execute(
        f"INSERT INTO {CLEAN}.rule_thresholds VALUES (?, ?, ?, ?, ?, ?)",
        [rule, name, group_key, value, n, method],
    )


def record_note(con: duckdb.DuckDBPyConnection, topic: str, value: str) -> None:
    con.execute(f"INSERT INTO {CLEAN}.build_notes VALUES (?, ?)", [topic, value])


def table_checksums(con: duckdb.DuckDBPyConnection, schema: str = "main") -> dict[str, tuple[int, int]]:
    """Row count and an order-independent hash of every row, for every base table in `schema`.

    Every table, not only the ones the clean build copies: reference tables (zips, zip_county...)
    are read by the rules too, so a change to any of them must show.
    """
    tables = [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = ? AND table_type = 'BASE TABLE' ORDER BY 1",
        [schema],
    ).fetchall()]
    sums = {}
    for table in tables:
        # hash(t) hashes the whole row as a struct; bit_xor makes the result independent of row order.
        n, h = con.execute(f"SELECT count(*), coalesce(bit_xor(hash(t)), 0) FROM {schema}.{table} AS t").fetchone()
        sums[table] = (n, h)
    return sums
