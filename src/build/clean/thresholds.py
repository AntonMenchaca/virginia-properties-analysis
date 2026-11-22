"""Helpers that turn a distribution into a cutoff. Each returns a number; the rules decide what to flag.

- iqr_fences / grouped_iqr_fences: Tukey fences, Q1 - k*IQR and Q3 + k*IQR. Every rule uses
  k = 3 ("far out"): a flag means implausible, not just unusual.
- density_ratio_cutoff: the distance below which grouped pairs are much more common than chance.
- permutation_k: the smallest group size that chance (shuffled data) almost never produces.
- plateau_min_count: the smallest count at which month-to-month noise has settled.
"""

from collections import Counter

import duckdb
import numpy as np
import pandas as pd

IQR_K = 3.0
MIN_GROUP_N = 30


def iqr_fences(values: np.ndarray, k: float = IQR_K) -> tuple[float, float]:
    q1, q3 = np.quantile(values, [0.25, 0.75])  # linear interpolation, same as DuckDB quantile_cont
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def grouped_iqr_fences(
    con: duckdb.DuckDBPyConnection, source_sql: str, value_col: str, group_cols: list[str],
    fallback_cols: list[str], k: float = IQR_K, min_n: int = MIN_GROUP_N,
) -> pd.DataFrame:
    """Fences per group; a group with fewer than min_n values takes its fallback group's fences.

    fallback_cols is group_cols minus the narrowest key (usually county), i.e. the state-level
    group with the same other keys. If the fallback group is also too small, lo/hi are NULL.
    With no fallback_cols there is nothing to fall back on: a group under min_n gets NULL.
    Returns one row per group: *group_cols, lo, hi, n, used_fallback.
    """
    groups, fallback = ", ".join(group_cols), ", ".join(fallback_cols)
    join = " AND ".join(f"g.{c} IS NOT DISTINCT FROM f.{c}" for c in fallback_cols) or "TRUE"
    fallback_group_by = f"GROUP BY {fallback}" if fallback_cols else ""
    # Without fallback columns, f would pool every group together; leave it empty instead.
    fallback_filter = "" if fallback_cols else "AND FALSE"
    return con.execute(f"""
        WITH src AS ({source_sql}),
        g AS (
            SELECT {groups}, count({value_col}) AS n,
                   quantile_cont({value_col}, 0.25) AS q1, quantile_cont({value_col}, 0.75) AS q3
            FROM src WHERE {value_col} IS NOT NULL GROUP BY {groups}
        ),
        f AS (
            SELECT {fallback + ',' if fallback_cols else ''} count({value_col}) AS n,
                   quantile_cont({value_col}, 0.25) AS q1, quantile_cont({value_col}, 0.75) AS q3
            FROM src WHERE {value_col} IS NOT NULL {fallback_filter} {fallback_group_by}
        )
        SELECT {", ".join(f"g.{c}" for c in group_cols)},
               CASE WHEN g.n >= {min_n} THEN g.q1 - {k} * (g.q3 - g.q1)
                    WHEN f.n >= {min_n} THEN f.q1 - {k} * (f.q3 - f.q1) END AS lo,
               CASE WHEN g.n >= {min_n} THEN g.q3 + {k} * (g.q3 - g.q1)
                    WHEN f.n >= {min_n} THEN f.q3 + {k} * (f.q3 - f.q1) END AS hi,
               g.n,
               g.n < {min_n} AS used_fallback
        FROM g LEFT JOIN f ON {join}
        ORDER BY ALL
    """).df()


def density_ratio_cutoff(grouped: np.ndarray, baseline: np.ndarray, edges: np.ndarray, max_ratio: float = 2.0) -> float:
    """Left edge of the first bin from which the grouped/baseline share ratio stays at or below max_ratio.

    Shares, not counts, so the two samples can differ in size. Bins empty in both are skipped; a
    bin with grouped pairs but no baseline pairs counts as above the ratio.
    """
    g, _ = np.histogram(grouped, bins=edges)
    b, _ = np.histogram(baseline, bins=edges)
    if g.sum() == 0 or b.sum() == 0:
        # Without this, shares divide by zero and NaN comparisons silently read as "not above".
        raise ValueError("grouped or baseline has no values inside the bin edges")
    g_share, b_share = g / g.sum(), b / b.sum()

    above = []
    for gs, bs in zip(g_share, b_share):
        if gs == 0 and bs == 0:
            above.append(None)  # skipped
        elif bs == 0:
            above.append(True)
        else:
            above.append(gs / bs > max_ratio)

    for i in range(len(above)):
        if above[i] is None:
            continue
        if not any(a for a in above[i:] if a is not None):
            return float(edges[i])
    raise ValueError("grouped/baseline ratio never stays at or below max_ratio")


def permutation_k(observed: Counter[int], permuted: list[Counter[int]], max_share: float = 0.01) -> int:
    """Smallest group size s >= 2 where chance produces under max_share of the observed groups of size >= s.

    observed and each permuted Counter map group size -> number of groups of that size.
    """
    sizes = range(2, max(observed) + 1)
    for s in sizes:
        n_observed = sum(n for size, n in observed.items() if size >= s)
        mean_permuted = np.mean([sum(n for size, n in p.items() if size >= s) for p in permuted])
        if n_observed and mean_permuted < max_share * n_observed:
            return s
    raise ValueError("no group size is rare enough under permutation")


def plateau_min_count(counts: np.ndarray, abs_changes: np.ndarray, ref_min: int = 30, tolerance: float = 0.10) -> int:
    """Smallest count from which every higher count's median change is within tolerance of the reference.

    The reference is the median change among cells with at least ref_min listings. Returns ref_min
    if no smaller count qualifies.
    """
    df = pd.DataFrame({"count": counts, "change": abs_changes}).dropna()
    reference = df.loc[df["count"] >= ref_min, "change"]
    if reference.empty:
        raise ValueError(f"no cells with at least {ref_min} listings to use as the reference")
    limit = reference.median() * (1 + tolerance)
    medians = df[df["count"] < ref_min].groupby("count")["change"].median().sort_index()

    answer = ref_min
    for c in reversed(medians.index):  # walk down from the largest count while medians stay low
        if medians[c] > limit:
            break
        answer = int(c)
    return answer
