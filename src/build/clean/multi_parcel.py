"""Multi-parcel deeds: one deed recorded across several parcels, each row carrying the full price.

A group is a set of sales with the same sale date, price and zip (duplicate records removed).
Most size-2 groups are neighboring parcels; random same-zip, same-date pairs at different prices
sit kilometers apart. So:

1. A group whose members all sit within D meters of another member is flagged. D is where
   grouped-pair distances stop being much more common than the random-pair baseline.
2. A group of size k or more is flagged regardless of distance (portfolio deals). k is the smallest
   size that chance almost never produces: each transaction (one date + price + zip) counts once,
   and prices are shuffled among transactions within zip x month. Shuffling individual rows
   instead would treat a 200-parcel deal as 200 independent sales; the largest deals are 51-95% of
   their zip's sales that month, so the shuffle rebuilt them and pushed k to 195.
3. Either way, a group isn't flagged when every member shows evidence it sold on its own (its own
   listing near the sale price, or a normal ratio to its own assessment): then each row's price is
   that parcel's price, which is what the flag protects. This applies at every size.
4. Far-apart small groups are coincidences and aren't flagged.
"""

import json
from collections import Counter

import duckdb
import numpy as np

from src.build.clean.db import CLEAN, add_column, load_spatial, record_note, record_threshold
from src.build.clean.sales_basic import SALE_KEYS
from src.build.clean.thresholds import IQR_K, density_ratio_cutoff, iqr_fences, permutation_k

RULE = "flag_multi_parcel"
LIST_RATIO_RULE = "separate_sale_list_ratio"
SEED = 20261115
# Log-spaced distance bins, 1 m to 50 km. Distances under 1 m (parcels sharing coordinates, such as
# condo units in one building) are counted in the first bin rather than dropped.
DISTANCE_EDGES = np.geomspace(1, 50_000, 41)
MAX_DENSITY_RATIO = 2.0
N_PERMUTATIONS = 200
PERMUTATION_MAX_SHARE = 0.01
LISTING_WINDOW_DAYS = 365
LIST_RATIO_SENSITIVITY_IQR = (1.5, IQR_K)
GROUP_KEYS = ["sale_date", "sale_price", "zip_code"]


def population_sql() -> str:
    """Sales that can form a group: a real price, a zip, a real date, and not a duplicate record's copy."""
    return f"""
        SELECT property_id, sale_date, sale_price, zip_code, latitude, longitude, flag_out_of_scope_type
        FROM {CLEAN}.sales
        WHERE sale_price > 100 AND zip_code IS NOT NULL
          AND NOT flag_duplicate_sale AND NOT flag_placeholder_date
    """


def add_groups(con: duckdb.DuckDBPyConnection) -> None:
    """Group size for every sale in the population, and the group's largest nearest-neighbor distance."""
    load_spatial(con)
    keys = ", ".join(GROUP_KEYS)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE mp_population AS
        SELECT *, count(*) OVER (PARTITION BY {keys}) AS group_size FROM ({population_sql()})
    """)
    add_column(con, "sales", "multi_parcel_group_size", "INTEGER",
               "SELECT property_id, sale_date, group_size AS value FROM mp_population", SALE_KEYS)

    # Each member's distance to its nearest other member; the group's value is the largest of those,
    # so "every member is within D of another member" reads as max_nn < D. Any member without
    # coordinates makes the group's value NULL: closeness can't be shown.
    match = " AND ".join(f"a.{k} = b.{k}" for k in GROUP_KEYS)
    add_column(con, "sales", "multi_parcel_max_nn_distance_m", "DOUBLE", f"""
        WITH nn AS (
            SELECT a.property_id, a.sale_date, a.sale_price, a.zip_code,
                   min(ST_Distance_Sphere(ST_Point(a.longitude, a.latitude), ST_Point(b.longitude, b.latitude))) AS nn_m,
                   bool_or(a.latitude IS NULL OR a.longitude IS NULL) AS missing
            FROM mp_population AS a JOIN mp_population AS b ON {match} AND a.property_id <> b.property_id
            WHERE a.group_size >= 2
            GROUP BY ALL
        ),
        per_group AS (
            SELECT {keys}, CASE WHEN bool_or(missing OR nn_m IS NULL) THEN NULL ELSE max(nn_m) END AS max_nn
            FROM nn GROUP BY ALL
        )
        SELECT p.property_id, p.sale_date, g.max_nn AS value
        FROM mp_population AS p JOIN per_group AS g USING ({keys})
    """, SALE_KEYS)


def grouped_pair_distances(con: duckdb.DuckDBPyConnection) -> np.ndarray:
    """Distance in meters between the two members of every size-2 group (both with coordinates)."""
    match = " AND ".join(f"a.{k} = b.{k}" for k in GROUP_KEYS)
    rows = con.execute(f"""
        SELECT ST_Distance_Sphere(ST_Point(a.longitude, a.latitude), ST_Point(b.longitude, b.latitude))
        FROM mp_population AS a JOIN mp_population AS b ON {match} AND a.property_id < b.property_id
        WHERE a.group_size = 2 AND a.latitude IS NOT NULL AND b.latitude IS NOT NULL
    """).fetchall()
    return np.array([r[0] for r in rows], dtype=float)


def baseline_pair_distances(con: duckdb.DuckDBPyConnection, n: int, seed: int = SEED) -> np.ndarray:
    """What "same zip, same day" looks like by chance: pairs of ungrouped sales (different prices).

    One pair per zip x date cell (the two sales ranked first by a seeded hash), then n pairs taken
    in seeded-hash order, so the sample is the same on every run.
    """
    rows = con.execute(f"""
        WITH ranked AS (
            SELECT *, row_number() OVER (PARTITION BY zip_code, sale_date ORDER BY hash(property_id || '{seed}')) AS r
            FROM mp_population
            WHERE group_size = 1 AND latitude IS NOT NULL AND longitude IS NOT NULL
        )
        SELECT ST_Distance_Sphere(ST_Point(a.longitude, a.latitude), ST_Point(b.longitude, b.latitude))
        FROM ranked AS a JOIN ranked AS b ON a.zip_code = b.zip_code AND a.sale_date = b.sale_date AND a.r = 1 AND b.r = 2
        ORDER BY hash(a.zip_code || a.sale_date::VARCHAR || '{seed}')
        LIMIT {int(n)}
    """).fetchall()
    return np.array([r[0] for r in rows], dtype=float)


def derive_distance_cutoff(con: duckdb.DuckDBPyConnection) -> float:
    grouped = np.maximum(grouped_pair_distances(con), DISTANCE_EDGES[0])
    baseline = np.maximum(baseline_pair_distances(con, n=len(grouped)), DISTANCE_EDGES[0])
    cutoff = density_ratio_cutoff(grouped, baseline, DISTANCE_EDGES, max_ratio=MAX_DENSITY_RATIO)
    record_threshold(con, RULE, "D", cutoff, n=len(grouped), method=(
        f"smallest distance from which the share of size-2 group pairs per log bin stays at or below "
        f"{MAX_DENSITY_RATIO}x the share of {len(baseline):,} baseline pairs (two ungrouped, different-price sales "
        f"from the same zip and day, one pair per zip x day); 40 log bins, 1 m to 50 km"
    ))
    return cutoff


def group_size_counts(zip_codes: np.ndarray, days: np.ndarray, prices: np.ndarray) -> Counter[int]:
    """Number of groups of each size, a group being one (zip, day, price). Inputs are integer codes."""
    # Pack the three codes into one int64 so counting groups is a single fast unique().
    keys = (zip_codes.astype(np.int64) * (days.max() + 1) + days) * (prices.max() + 1) + prices
    _, sizes = np.unique(keys, return_counts=True)
    return Counter(sizes.tolist())


def observed_group_sizes(con: duckdb.DuckDBPyConnection) -> Counter[int]:
    """Number of groups of each size among the population's sales."""
    rows = con.execute("SELECT group_size, count(*) / group_size FROM mp_population GROUP BY group_size").fetchall()
    return Counter({int(size): int(n) for size, n in rows})


def chance_group_sizes(con: duckdb.DuckDBPyConnection, n_perm: int = N_PERMUTATIONS, seed: int = SEED) -> list[Counter[int]]:
    """Group sizes chance produces in each of n_perm shuffles, counting each transaction once.

    A transaction is one (date, price, zip). Prices are shuffled among the transactions of each
    zip x month, so a group in a shuffle can only come from independent transactions that happen to
    share a price and a day.
    """
    tx = con.execute("""
        SELECT zip_code, epoch_ms(sale_date)::BIGINT AS day, sale_price,
               zip_code || '|' || strftime(sale_date, '%Y-%m') AS cell
        FROM mp_population GROUP BY ALL
        -- A total order: GROUP BY returns rows in no fixed order, and the seeded draws below are
        -- matched to rows by position, so without it the same seed gives different shuffles.
        ORDER BY cell, day, sale_price
    """).df()
    zips = tx["zip_code"].astype("category").cat.codes.to_numpy()
    days = tx["day"].astype("category").cat.codes.to_numpy()
    prices = tx["sale_price"].astype("category").cat.codes.to_numpy()
    cells = tx["cell"].astype("category").cat.codes.to_numpy()
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n_perm):
        # Transactions are sorted by cell; sorting by (cell, random) permutes them within each cell,
        # so each transaction gets the price of a random transaction from the same zip and month.
        order = np.lexsort((rng.random(len(tx)), cells))
        runs.append(group_size_counts(zips, days, prices[order]))
    return runs


def derive_size_cutoff(con: duckdb.DuckDBPyConnection, n_perm: int = N_PERMUTATIONS, seed: int = SEED) -> int:
    """Smallest group size that chance (each transaction once) produces under 1% as often as observed."""
    observed = observed_group_sizes(con)
    k = permutation_k(observed, chance_group_sizes(con, n_perm, seed), max_share=PERMUTATION_MAX_SHARE)
    n_sales = con.execute("SELECT count(*) FROM mp_population").fetchone()[0]
    record_threshold(con, RULE, "k", float(k), n=n_sales, method=(
        f"smallest group size s where the mean count of groups of size >= s over {n_perm} shuffles is under "
        f"{PERMUTATION_MAX_SHARE:.0%} of the observed count; each transaction (date + price + zip) counted once, "
        f"prices shuffled among transactions within zip x month, seed {seed}"
    ))
    return k


def add_separate_sale_evidence(con: duckdb.DuckDBPyConnection) -> None:
    """Evidence that a sale stood on its own: listed near its price, or a normal ratio to its assessment."""
    add_column(con, "sales", "sale_to_list_ratio", "DOUBLE", f"""
        SELECT s.property_id, s.sale_date, s.sale_price / l.price AS value
        FROM {CLEAN}.sales AS s
        JOIN main.listings_sale AS l
          ON l.id = s.property_id
         AND l.listed_date BETWEEN s.sale_date - INTERVAL {LISTING_WINDOW_DAYS} DAY AND s.sale_date
        WHERE s.sale_price > 0 AND l.price > 0
    """, SALE_KEYS)

    values = _list_ratio_values(con)
    lo, hi = iqr_fences(values, IQR_K)
    method = (f"{IQR_K}xIQR of ln(sale / list price), ungrouped in-scope sales with a listing, sold 2020-2024 "
              f"(listings start in Jan 2020, so 2020 sales listed in 2019 have none)")
    record_threshold(con, LIST_RATIO_RULE, "lo", lo, n=len(values), method=method)
    record_threshold(con, LIST_RATIO_RULE, "hi", hi, n=len(values), method=method)

    add_column(con, "sales", "separate_sale_evidence", "BOOLEAN", f"""
        SELECT s.property_id, s.sale_date, {_evidence_sql(lo, hi)} AS value
        FROM {CLEAN}.sales AS s JOIN mp_population USING (property_id, sale_date)
    """, SALE_KEYS)


def _list_ratio_values(con: duckdb.DuckDBPyConnection) -> np.ndarray:
    """ln(sale / list price) of the sales the list-ratio fences are computed from."""
    # Ordinary sales: in scope, in the population, not in any group, with a listing, sold 2020-2024.
    # Listings were pulled for 2020-2024, so a 2025 sale can only match a 2024 listing: a slow-selling
    # subset (median 80 days on market vs 41-46) that would skew the fences.
    return np.array([r[0] for r in con.execute(f"""
        SELECT ln(s.sale_to_list_ratio)
        FROM {CLEAN}.sales AS s JOIN mp_population AS p USING (property_id, sale_date)
        WHERE p.group_size = 1 AND NOT s.flag_out_of_scope_type AND s.sale_to_list_ratio IS NOT NULL
          AND s.period = '2020_2024'
    """).fetchall()], dtype=float)


def _evidence_sql(lo: float, hi: float) -> str:
    """Separate-sale evidence for sales row `s`, with the list-ratio fences at lo/hi (ln scale)."""
    return (f"(coalesce(ln(s.sale_to_list_ratio) BETWEEN {lo} AND {hi}, FALSE) "
            f"OR coalesce(s.flag_assessment_ratio = FALSE, FALSE))")


def add_price_to_sum_of_assessments(con: duckdb.DuckDBPyConnection) -> None:
    """Deed price over the sum of the members' assessments: near 1 for a real bundle, about 1/size for separate sales."""
    keys = ", ".join(GROUP_KEYS)
    p_keys = ", ".join(f"p.{k}" for k in GROUP_KEYS)
    add_column(con, "sales", "price_to_sum_of_assessments", "DOUBLE", f"""
        WITH g AS (
            SELECT {p_keys}, sum(s.assessed_value_paired) AS total, count(s.assessed_value_paired) = count(*) AS complete
            FROM mp_population AS p JOIN {CLEAN}.sales AS s USING (property_id, sale_date)
            WHERE p.group_size >= 2 GROUP BY ALL
        )
        SELECT p.property_id, p.sale_date, p.sale_price / g.total AS value
        FROM mp_population AS p JOIN g USING ({keys})
        WHERE g.complete AND g.total > 0
    """, SALE_KEYS)


def flag_sql(distance_m: float, min_size: int, evidence: str = "s.separate_sale_evidence") -> str:
    """(property_id, sale_date, value) for every sale in the population, at the given cutoffs.

    `evidence` is a boolean expression over sales row `s`; the default is the built column.
    """
    p_keys = ", ".join(f"p.{k}" for k in GROUP_KEYS)
    return f"""
        WITH g AS (
            SELECT {p_keys}, bool_and({evidence}) AS all_evidence
            FROM mp_population AS p JOIN {CLEAN}.sales AS s USING (property_id, sale_date)
            GROUP BY ALL
        )
        SELECT s.property_id, s.sale_date,
               s.multi_parcel_group_size >= 2 AND NOT g.all_evidence AND (
                   coalesce(s.multi_parcel_max_nn_distance_m < {distance_m}, FALSE)
                   OR s.multi_parcel_group_size >= {min_size}
               ) AS value
        FROM {CLEAN}.sales AS s
        JOIN mp_population AS p USING (property_id, sale_date)
        JOIN g ON g.sale_date = p.sale_date AND g.sale_price = p.sale_price AND g.zip_code = p.zip_code
    """


def _flagged_counts(
    con: duckdb.DuckDBPyConnection, distance_m: float, min_size: int, evidence: str = "s.separate_sale_evidence",
) -> dict[str, int]:
    sales, in_scope = con.execute(f"""
        SELECT count(*) FILTER (WHERE f.value), count(*) FILTER (WHERE f.value AND NOT s.flag_out_of_scope_type)
        FROM ({flag_sql(distance_m, min_size, evidence)}) AS f JOIN {CLEAN}.sales AS s USING (property_id, sale_date)
    """).fetchall()[0]
    return {"sales": sales, "in_scope_sales": in_scope}


def add_multi_parcel_flag(con: duckdb.DuckDBPyConnection, distance_m: float, min_size: int) -> None:
    add_column(con, "sales", RULE, "BOOLEAN", flag_sql(distance_m, min_size), SALE_KEYS)
    # Flagged counts with each cutoff halved/doubled (D) or moved by one (k), the other held fixed.
    by_d = {label: {"value": d, **_flagged_counts(con, d, min_size)}
            for label, d in [("D/2", distance_m / 2), ("D", distance_m), ("2D", distance_m * 2)]}
    by_k = {label: {"value": k, **_flagged_counts(con, distance_m, k)}
            for label, k in [("k-1", min_size - 1), ("k", min_size), ("k+1", min_size + 1)]}
    record_note(con, f"{RULE}_sensitivity_D", json.dumps(by_d))
    record_note(con, f"{RULE}_sensitivity_k", json.dumps(by_k))
    # Flagged counts with the list-ratio fences at each IQR multiplier, D and k held fixed.
    values = _list_ratio_values(con)
    by_iqr = {}
    for mult in LIST_RATIO_SENSITIVITY_IQR:
        lo, hi = iqr_fences(values, mult)
        by_iqr[str(mult)] = {"lo": lo, "hi": hi, **_flagged_counts(con, distance_m, min_size, _evidence_sql(lo, hi))}
    record_note(con, f"{LIST_RATIO_RULE}_sensitivity", json.dumps(by_iqr))
