"""Profile a phase 1 CSV: null counts and distinct values, per column.

Every column is read as text, and a null is an empty cell (how the CSV writer stores
None), so the counts describe the file exactly as written. Nothing here changes data:
the checks only report what a cleanup step would need to decide.

- column_summary / value_counts: nulls and distinct values
- type_check / parse_failures: values that don't parse as the column's type
- number_ranges: min, max and percentiles of number columns
- placeholder_counts: codes that stand in for missing data (-555555555, 0, "N/A", ...)
- text_variant_summary / text_variants: the same value written differently (case, spaces)
- check_links / missing_links: keys with no matching row in the table they point to

From a notebook: column_summary("rentcast/properties.csv")
                 value_counts("rentcast/properties.csv", "property_type")
"""

import pandas as pd

from src.config import PHASE1_DIR

# Full-string patterns for each type. Integers and numbers allow an optional minus sign;
# "number" also takes decimals and exponents (Python writes large floats as 1e+16).
PATTERNS = {
    "integer": r"-?\d+",
    "number": r"-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?",
    "date": r"\d{4}-\d{2}-\d{2}",
    "bool": r"True|False",
}
# Values that often mean "missing" but aren't empty. The negative codes are the Census
# ACS special values; 0 and -1 are often real values, so read their counts with care.
NUMBER_PLACEHOLDERS = [-999999999, -888888888, -666666666, -555555555, -333333333, -222222222, -1, 0, 9999, 99999]
TEXT_PLACEHOLDERS = ["none", "null", "nan", "n/a", "na", "-", "?", "unknown", "1900-01-01"]
# (file, column) -> (file, column) it should match. Listings are left out: only some
# listed addresses sold since 2019, so a missing match there is expected.
LINKS = [
    (("rentcast/property_features.csv", "property_id"), ("rentcast/properties.csv", "id")),
    (("rentcast/sales.csv", "property_id"), ("rentcast/properties.csv", "id")),
    (("rentcast/tax_assessments.csv", "property_id"), ("rentcast/properties.csv", "id")),
    (("rentcast/listings_sale_history.csv", "property_id"), ("rentcast/listings_sale.csv", "id")),
]


def read_columns(file: str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(PHASE1_DIR / file, usecols=columns, dtype=str, keep_default_na=False)


def pct(part: int, whole: int) -> float:
    return round(100 * part / whole, 2) if whole else 0.0


def column_summary(file: str) -> pd.DataFrame:
    """One row per column: non-null and null counts, null percent, and number of distinct values."""
    df = read_columns(file)
    n_rows = len(df)
    nulls = (df == "").sum()
    summary = pd.DataFrame({
        "non_null": n_rows - nulls,
        "nulls": nulls,
        "null_pct": (100 * nulls / n_rows).round(2) if n_rows else 0.0,
        # Distinct non-empty values; nulls are counted above, not as a value.
        "distinct": df.apply(lambda col: col[col != ""].nunique()),
    })
    summary.index.name = "column"
    print(f"{file}: {n_rows:,} rows, {len(df.columns)} columns")
    return summary


def value_counts(file: str, column: str) -> pd.DataFrame:
    """Every distinct value in one column with its count and percent of rows, most common first."""
    values = read_columns(file, [column])[column]
    n_rows = len(values)
    n_nulls = int((values == "").sum())
    counts = values[values != ""].value_counts().rename("count").to_frame()
    counts["pct"] = (100 * counts["count"] / n_rows).round(2)
    counts.index.name = column

    print(f"{file} / {column}: {n_rows:,} rows")
    print(f"  nulls:    {n_nulls:,} ({100 * n_nulls / n_rows:.2f}%)" if n_rows else "  nulls:    0")
    print(f"  distinct: {len(counts):,} non-null values")
    return counts


# 1. Values that don't parse

def type_check(file: str) -> pd.DataFrame:
    """For each column, the percent of non-null values that match each type in PATTERNS.

    A column at 100% for one type is clean for that type; one at, say, 99.8% has a few
    values to look at with parse_failures. "integer" values also count as "number".
    """
    df = read_columns(file)
    rows = {}
    for column in df.columns:
        values = df[column][df[column] != ""]
        rows[column] = {"non_null": len(values)} | {
            kind: pct(int(values.str.fullmatch(pattern).sum()), len(values)) for kind, pattern in PATTERNS.items()
        }
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.name = "column"
    print(f"{file}: % of non-null values matching each type")
    return result


def parse_failures(file: str, column: str, kind: str) -> pd.DataFrame:
    """Non-null values in one column that don't match `kind` (a PATTERNS key), with counts."""
    if kind not in PATTERNS:
        raise ValueError(f"Unknown kind {kind!r}; choose from {list(PATTERNS)}")
    values = read_columns(file, [column])[column]
    values = values[values != ""]
    failures = values[~values.str.fullmatch(PATTERNS[kind])]
    counts = failures.value_counts().rename("count").to_frame()
    counts.index.name = column
    print(f"{file} / {column}: {len(failures):,} of {len(values):,} non-null values "
          f"({pct(len(failures), len(values))}%) aren't {kind}, {len(counts):,} distinct")
    return counts


# 2. Ranges and outliers

def number_ranges(file: str, columns: list[str] | None = None, min_number_pct: float = 95.0) -> pd.DataFrame:
    """Count, min, percentiles and max of each number column.

    With no columns given, uses every column where at least min_number_pct of non-null
    values are numbers. That includes code-like columns (zip_code, county_fips, year);
    their ranges still show values outside the expected set. Values that aren't numbers
    are left out of the stats, not converted.
    """
    df = read_columns(file, columns)
    stats = {}
    for column in df.columns:
        values = df[column][df[column] != ""]
        numbers = pd.to_numeric(values[values.str.fullmatch(PATTERNS["number"])])
        if columns is None and pct(len(numbers), len(values)) < min_number_pct:
            continue
        q = numbers.quantile([0.01, 0.25, 0.5, 0.75, 0.99]) if len(numbers) else pd.Series(dtype=float)
        stats[column] = {
            "count": len(numbers),
            "not_number": len(values) - len(numbers),
            "min": numbers.min(),
            "p1": q.get(0.01), "p25": q.get(0.25), "median": q.get(0.5), "p75": q.get(0.75), "p99": q.get(0.99),
            "max": numbers.max(),
        }
    result = pd.DataFrame.from_dict(stats, orient="index")
    result.index.name = "column"
    print(f"{file}: ranges of {len(result)} number columns (p1/p99 = 1st/99th percentile)")
    return result


# 3. Codes that stand in for missing data

def placeholder_counts(file: str) -> pd.DataFrame:
    """How often each placeholder value appears in each column; only columns and values found are shown.

    Number placeholders match by value (so "0", "0.0" and "-555555555.0" all count);
    text placeholders match ignoring case and surrounding spaces.
    """
    df = read_columns(file)
    found = {}
    for column in df.columns:
        values = df[column][df[column] != ""]
        is_number = values.str.fullmatch(PATTERNS["number"])
        numbers = pd.to_numeric(values[is_number])
        text = values[~is_number].str.strip().str.casefold()
        counts = {str(p): int((numbers == p).sum()) for p in NUMBER_PLACEHOLDERS}
        counts |= {f'"{p}"': int((text == p).sum()) for p in TEXT_PLACEHOLDERS}
        counts = {p: n for p, n in counts.items() if n}
        if counts:
            found[column] = counts
    result = pd.DataFrame.from_dict(found, orient="index").fillna(0).astype(int)
    result.index.name = "column"
    print(f"{file}: placeholder values found in {len(result)} columns")
    return result


# 4. Whitespace and spelling variants

def normalize(values: pd.Series) -> pd.Series:
    # Only for grouping: trim, collapse inner runs of spaces, ignore case.
    return values.str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()


def text_variant_summary(file: str) -> pd.DataFrame:
    """Per text column: values with stray spaces, and groups of values that differ only in case or spacing."""
    df = read_columns(file)
    rows = {}
    for column in df.columns:
        values = df[column][df[column] != ""]
        # Number-only columns can't have case variants; skip them to keep the table short.
        if values.str.fullmatch(PATTERNS["number"]).all():
            continue
        distinct = pd.Series(values.unique())
        groups = distinct.groupby(normalize(distinct)).size()
        rows[column] = {
            "outer_spaces": int((values != values.str.strip()).sum()),
            "double_spaces": int(values.str.contains("  ", regex=False).sum()),
            "variant_groups": int((groups > 1).sum()),
            "values_in_groups": int(groups[groups > 1].sum()),
        }
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.index.name = "column"
    print(f"{file}: rows with stray spaces, and distinct values that collide when case and spacing are ignored")
    return result


def text_variants(file: str, column: str) -> pd.DataFrame:
    """Every group of values in one column that are the same once case and spacing are ignored.

    Each row is one spelling, with its count; `repr` shows the exact text, spaces included.
    """
    values = read_columns(file, [column])[column]
    counts = values[values != ""].value_counts().rename("count").to_frame()
    counts["normalized"] = normalize(counts.index.to_series())
    sizes = counts.groupby("normalized")["count"].transform("size")
    variants = counts[sizes > 1].reset_index(names="value")
    variants["repr"] = variants["value"].map(repr)
    variants = variants.sort_values(["normalized", "count"], ascending=[True, False])[["normalized", "repr", "count"]]
    print(f"{file} / {column}: {variants['normalized'].nunique():,} groups of variant spellings")
    return variants.set_index(["normalized", "repr"])


# 7. Links between tables

def missing_links(file: str, column: str, parent_file: str, parent_column: str) -> pd.DataFrame:
    """Keys in file.column with no row in parent_file.parent_column, with how many rows each has."""
    keys = read_columns(file, [column])[column]
    keys = keys[keys != ""]
    parent_keys = set(read_columns(parent_file, [parent_column])[parent_column])
    missing = keys[~keys.isin(parent_keys)]
    counts = missing.value_counts().rename("rows").to_frame()
    counts.index.name = column
    n_keys = keys.nunique()
    print(f"{file}.{column} -> {parent_file}.{parent_column}: "
          f"{len(counts):,} of {n_keys:,} keys missing ({pct(len(counts), n_keys)}%), "
          f"{len(missing):,} of {len(keys):,} rows ({pct(len(missing), len(keys))}%)")
    return counts


def check_links(links: list = LINKS) -> pd.DataFrame:
    """Runs missing_links for each (file, column) -> (parent_file, parent_column) pair; one row per link."""
    rows = []
    for (file, column), (parent_file, parent_column) in links:
        missing = missing_links(file, column, parent_file, parent_column)
        rows.append({
            "link": f"{file}.{column} -> {parent_file}.{parent_column}",
            "missing_keys": len(missing),
            "missing_rows": int(missing["rows"].sum()),
        })
    return pd.DataFrame(rows).set_index("link")
