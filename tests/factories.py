import duckdb
import pyarrow as pa

from tests.conftest import MAIN_SCHEMAS


def insert(con: duckdb.DuckDBPyConnection, table: str, rows: list[dict]) -> None:
    """Insert rows into a main table; columns a row leaves out become NULL."""
    schema = MAIN_SCHEMAS[table]
    unknown = {key for row in rows for key in row} - set(schema.names)
    if unknown:
        raise ValueError(f"{table} has no columns {sorted(unknown)}")
    full = [{name: row.get(name) for name in schema.names} for row in rows]
    con.register("rows", pa.Table.from_pylist(full, schema=schema))
    con.execute(f"INSERT INTO main.{table} SELECT * FROM rows")
    con.unregister("rows")
