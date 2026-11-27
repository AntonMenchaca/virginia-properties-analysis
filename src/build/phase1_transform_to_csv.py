"""Write the cached RentCast and ACS JSON out as CSVs shaped like my expected database schema.

Pass the CSV names to write only those; with none, every CSV is written. Tables that come
from the same JSON (e.g. properties and sales) share one pass over the files.

Output in data/phase1_transform/:
- rentcast/: properties, property_features, sales, tax_assessments, listings_sale,
  listings_sale_history, market_monthly, request_log
- acs/: acs

Run: uv run python -m src.build.phase1_transform_to_csv              # every CSV
     uv run python -m src.build.phase1_transform_to_csv acs sales    # just these
From a notebook: transform_to_csv("acs")
"""

import argparse
import csv
import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

from src.build.build_db import (
    ACS_SCHEMA, FEATURES_SCHEMA, LISTINGS_SALE_HISTORY_SCHEMA, LISTINGS_SALE_SCHEMA, MARKET_SCHEMA,
    PROPERTIES_SCHEMA, RENTCAST_DIR, SALES_SCHEMA, TAX_SCHEMA,
    acs_rows, feature_rows, listing_history_rows, listing_records, listing_row, market_rows,
    property_records, property_row, sale_rows, tax_rows,
)
from src.config import PHASE1_DIR

REQUEST_LOG_COLUMNS = ["ts", "endpoint", "params", "status", "error"]


class CsvWriter:
    """Writes rows to a CSV with a fixed column order; None becomes an empty cell."""

    def __init__(self, path: Path, columns: list[str]):
        self.path = path
        self.file = path.open("w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=columns)
        self.writer.writeheader()
        self.n_rows = 0

    def add(self, rows: Iterable[dict]) -> None:
        for row in rows:
            self.writer.writerow(row)
            self.n_rows += 1

    def close(self) -> None:
        self.file.close()
        print(f"{self.path.relative_to(PHASE1_DIR)!s:36} {self.n_rows:>10,} rows")


def request_log_entries() -> Iterator[dict]:
    with (RENTCAST_DIR / "request_log.jsonl").open() as f:
        for line in f:
            entry = json.loads(line)
            yield {**entry, "params": json.dumps(entry["params"])}


class Source(NamedTuple):
    """One pass over cached JSON, and the CSVs built from each record it yields."""
    subdir: str
    records: Callable[[], Iterator[dict]]
    # CSV name -> (columns, record -> rows for that CSV)
    tables: dict[str, tuple[list[str], Callable[[dict], list[dict]]]]


def as_is(row: dict) -> list[dict]:
    return [row]


SOURCES = [
    Source("rentcast", property_records, {
        "properties": (PROPERTIES_SCHEMA.names, lambda r: [property_row(r)]),
        "property_features": (FEATURES_SCHEMA.names, feature_rows),
        "sales": (SALES_SCHEMA.names, sale_rows),
        "tax_assessments": (TAX_SCHEMA.names, tax_rows),
    }),
    Source("rentcast", listing_records, {
        "listings_sale": (LISTINGS_SALE_SCHEMA.names, lambda r: [listing_row(r)]),
        "listings_sale_history": (LISTINGS_SALE_HISTORY_SCHEMA.names, listing_history_rows),
    }),
    Source("rentcast", market_rows, {"market_monthly": (MARKET_SCHEMA.names, as_is)}),
    Source("rentcast", request_log_entries, {"request_log": (REQUEST_LOG_COLUMNS, as_is)}),
    Source("acs", acs_rows, {"acs": (ACS_SCHEMA.names, as_is)}),
]
CSV_NAMES = [name for source in SOURCES for name in source.tables]


def transform_to_csv(*names: str) -> None:
    """Write the named CSVs (all of them if none are named) to data/phase1_transform/."""
    unknown = set(names) - set(CSV_NAMES)
    if unknown:
        raise ValueError(f"Unknown CSV names {sorted(unknown)}; choose from {CSV_NAMES}")

    for source in SOURCES:
        wanted = {name: t for name, t in source.tables.items() if not names or name in names}
        if not wanted:
            continue
        out_dir = PHASE1_DIR / source.subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        writers = {name: CsvWriter(out_dir / f"{name}.csv", columns) for name, (columns, _) in wanted.items()}
        for record in source.records():
            for name, (_, rows) in wanted.items():
                writers[name].add(rows(record))
        for writer in writers.values():
            writer.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", choices=CSV_NAMES, metavar="name", help=f"one of {CSV_NAMES}")
    args = parser.parse_args(argv)
    transform_to_csv(*args.names)
    print(f"\nSaved to {PHASE1_DIR}")


if __name__ == "__main__":
    main()
