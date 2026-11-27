"""Build the clean schema in data/va.duckdb, write the decision log and export the clean tables.

Every main table is copied into the clean schema and every rule adds its column there; the main
tables are only read. The build checks that: it fingerprints every main table first and fails,
naming the table, if any changed.

Run: uv run python -m src.build.build_clean
"""

from pathlib import Path

import duckdb

from src.build.clean import properties
from src.build.clean.db import CLEAN, KEYS, copy_base, init_clean, table_checksums
from src.build.clean.decision_log import write_decision_log
from src.build.clean.registry import check_order, validate
from src.build.clean.rules import RULES
from src.build.download_counties import download_county_boundaries
from src.config import DB_PATH, PHASE2_DIR, TIGER_COUNTY_PATH

EXPORT_EXTRA = ["rules", "rule_thresholds", "build_notes"]


def apply_rules(con: duckdb.DuckDBPyConnection) -> None:
    check_order(RULES)
    for rule in RULES:
        rule.apply(con)


def run(con: duckdb.DuckDBPyConnection, county_zip: Path, out_dir: Path) -> None:
    before = table_checksums(con)
    init_clean(con)
    for table in KEYS:
        copy_base(con, table)
    properties.load_county_shapes(con, county_zip)
    properties.add_county_from_coords(con)
    apply_rules(con)
    validate(con, RULES)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_decision_log(con, RULES, out_dir / "decision_log.md")
    for table in [*KEYS, *EXPORT_EXTRA]:
        con.execute(f"COPY {CLEAN}.{table} TO '{out_dir / f'{table}.csv'}' (HEADER)")

    after = table_checksums(con)
    changed = [t for t in before if before[t] != after.get(t)]
    if changed:
        raise RuntimeError(f"main tables changed during the clean build: {', '.join(changed)}")


def main() -> None:
    download_county_boundaries()
    with duckdb.connect(str(DB_PATH)) as con:
        run(con, TIGER_COUNTY_PATH, PHASE2_DIR)
        for table in [*KEYS, *EXPORT_EXTRA]:
            n = con.execute(f"SELECT count(*) FROM {CLEAN}.{table}").fetchall()[0][0]
            print(f"clean.{table}: {n:,} rows")
    print(f"decision log and CSVs: {PHASE2_DIR}")


if __name__ == "__main__":
    main()
