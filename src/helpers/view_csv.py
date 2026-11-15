"""Show a slice of a phase 1 CSV without loading the whole file.

Every column is read as text, so values show exactly as they are in the file (no type
guessing, empty cells stay empty).

With save=True the slice is also written to data/temp/, named after the file and the
slice, with thousands shortened to k: start=10000, n_rows=3000 gives
tax_assessments_start_10k_n_3k.csv.

From a notebook: view_csv("rentcast/tax_assessments.csv", start=1000, n_rows=50, save=True)
"""

import csv
from pathlib import Path

import pandas as pd

from src.config import PHASE1_DIR, TEMP_DIR


def list_csvs() -> None:
    for path in sorted(PHASE1_DIR.rglob("*.csv")):
        print(f"{str(path.relative_to(PHASE1_DIR)):40} {path.stat().st_size / 1e6:8.1f} MB")


def count_rows(file: str) -> int:
    """Data rows in data/phase1_transform/<file>, not counting the header."""
    # Parsed as CSV rather than counting lines, so a value containing a line break counts once.
    with (PHASE1_DIR / file).open(newline="") as f:
        n_rows = sum(1 for _ in csv.reader(f)) - 1
    print(f"{file}: {n_rows:,} rows (START can be 0 to {n_rows - 1:,})")
    return n_rows


def short_count(n: int) -> str:
    # Only exact thousands get a k, so names stay distinct: 3000 -> "3k", 1500 -> "1500".
    return f"{n // 1000}k" if n and n % 1000 == 0 else str(n)


def view_csv(file: str, start: int = 0, n_rows: int = 100, save: bool = False) -> pd.DataFrame:
    """Rows start..start+n_rows of data/phase1_transform/<file> (start 0 = the row after the header).

    save=True also writes the slice to data/temp/<name>_start_<start>_n_<n_rows>.csv.
    """
    df = pd.read_csv(
        PHASE1_DIR / file,
        skiprows=range(1, start + 1),  # keep the header line, skip data rows before start
        nrows=n_rows,
        dtype=str,
        keep_default_na=False,
    )
    df.index += start  # row numbers match the position in the file
    if save:
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        out_path = TEMP_DIR / f"{Path(file).stem}_start_{short_count(start)}_n_{short_count(n_rows)}.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} rows to {out_path}")
    return df
