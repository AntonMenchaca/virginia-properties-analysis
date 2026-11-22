from collections import Counter

import numpy as np
import pytest

from src.build.clean.thresholds import (
    density_ratio_cutoff, grouped_iqr_fences, iqr_fences, permutation_k, plateau_min_count,
)


def test_iqr_fences_known_values():
    # Q1 = 3, Q3 = 7, IQR = 4; 1.5 x 4 = 6 on each side.
    assert iqr_fences(np.arange(1, 10), k=1.5) == (-3.0, 13.0)


def test_iqr_fences_default_multiplier_is_3():
    assert iqr_fences(np.arange(1, 10)) == (3 - 12.0, 7 + 12.0)


def grouped_values(con, rows: list[tuple[str, int, float]]) -> str:
    con.execute("CREATE TABLE v (county VARCHAR, year INT, x DOUBLE)")
    con.executemany("INSERT INTO v VALUES (?, ?, ?)", rows)
    return "SELECT * FROM v"


def test_grouped_fences_own_group_when_large_enough(con):
    rng = np.random.default_rng(1)
    big = rng.normal(0, 1, 40)
    sql = grouped_values(con, [("c1", 2021, float(x)) for x in big])
    out = grouped_iqr_fences(con, sql, "x", ["county", "year"], ["year"], k=3.0, min_n=30)
    row = out.set_index("county").loc["c1"]
    assert (row["lo"], row["hi"]) == pytest.approx(iqr_fences(big, 3.0))
    assert row["n"] == 40 and not row["used_fallback"]


def test_grouped_fences_fallback(con):
    rng = np.random.default_rng(2)
    big, small = rng.normal(0, 1, 40), rng.normal(5, 1, 10)
    sql = grouped_values(con, [("c1", 2021, float(x)) for x in big] + [("c2", 2021, float(x)) for x in small])
    out = grouped_iqr_fences(con, sql, "x", ["county", "year"], ["year"], k=3.0, min_n=30).set_index("county")
    # The group of 10 takes the fences of its year across all counties (the state-level group).
    assert (out.loc["c2", "lo"], out.loc["c2", "hi"]) == pytest.approx(iqr_fences(np.concatenate([big, small]), 3.0))
    assert out.loc["c2", "used_fallback"] and out.loc["c2", "n"] == 10
    assert not out.loc["c1", "used_fallback"]


def test_grouped_fences_null_when_fallback_too_small(con):
    sql = grouped_values(con, [("c1", 2021, float(x)) for x in range(5)])
    out = grouped_iqr_fences(con, sql, "x", ["county", "year"], ["year"], k=3.0, min_n=30)
    assert out["lo"].isna().all() and out["hi"].isna().all() and out["used_fallback"].all()


def test_grouped_fences_top_level_has_no_fallback(con):
    # The top level (no fallback columns) has nothing broader to fall back on: a year with fewer
    # than min_n values gets no fences, not fences pooled across every year.
    rng = np.random.default_rng(3)
    sql = grouped_values(con, [("c1", 2021, float(x)) for x in rng.normal(0, 1, 40)]
                         + [("c1", 1975, float(x)) for x in rng.normal(9, 1, 5)])
    out = grouped_iqr_fences(con, sql, "x", ["year"], [], k=3.0, min_n=30).set_index("year")
    assert np.isnan(out.loc[1975, "lo"]) and np.isnan(out.loc[1975, "hi"]) and out.loc[1975, "used_fallback"]
    assert not np.isnan(out.loc[2021, "lo"])


def test_density_cutoff_separates_mixture():
    rng = np.random.default_rng(20261115)
    grouped = np.concatenate([rng.uniform(0, 100, 800), rng.uniform(0, 20_000, 200)])
    baseline = rng.uniform(0, 20_000, 10_000)
    cutoff = density_ratio_cutoff(grouped, baseline, np.geomspace(1, 50_000, 41), max_ratio=2.0)
    assert 50 <= cutoff <= 400


def test_density_cutoff_raises_without_baseline_in_range():
    # The only baseline value is below the first edge, so there's nothing to compare against.
    edges = np.array([1.0, 10.0, 100.0])
    with pytest.raises(ValueError):
        density_ratio_cutoff(np.array([5.0, 50.0]), np.array([0.5]), edges)


def test_density_cutoff_baseline_zero_counts_as_above():
    # Last bin has grouped pairs but no baseline pairs, so nothing ever "stays" at or below 2.
    edges = np.array([1.0, 10.0, 100.0, 1000.0])
    grouped = np.array([5.0, 50.0, 500.0])
    baseline = np.array([5.0, 50.0, 50.0])
    with pytest.raises(ValueError):
        density_ratio_cutoff(grouped, baseline, edges)


def test_permutation_k():
    observed = Counter({2: 1000, 3: 100, 5: 50})
    # Groups of size >= 3: 150 observed vs 1 expected by chance (under 1%, i.e. under 1.5).
    permuted = [Counter({2: 900, 3: 1, 5: 0})] * 3
    assert permutation_k(observed, permuted, max_share=0.01) == 3


def test_permutation_k_uses_mean_over_permutations():
    observed = Counter({2: 1000, 3: 100})  # limit at size >= 3: 1% of 100 = 1.0
    # Mean at size 3 is 0.5 (passes); the larger single permutation (1) would not.
    permuted = [Counter({2: 900, 3: 0}), Counter({2: 900, 3: 1})]
    assert permutation_k(observed, permuted, max_share=0.01) == 3


def test_permutation_k_raises_when_no_size_beats_chance():
    observed = Counter({2: 1000, 3: 100})
    permuted = [Counter({2: 900, 3: 0}), Counter({2: 900, 3: 4})]  # mean 2 > 1.0, and nothing larger observed
    with pytest.raises(ValueError):
        permutation_k(observed, permuted, max_share=0.01)


def test_plateau():
    counts, changes = [], []
    for c, median in zip([1, 2, 3, 4, 5], [0.5, 0.3, 0.12, 0.105, 0.10]):
        counts += [c] * 3
        changes += [median] * 3
    counts += [30, 40, 50]
    changes += [0.10, 0.10, 0.10]  # reference median 0.10; tolerance 10% -> at most 0.11
    assert plateau_min_count(np.array(counts), np.array(changes), ref_min=30, tolerance=0.10) == 4


def test_plateau_requires_every_higher_count_to_stay_low():
    counts = np.array([1, 2, 3, 30, 31])
    changes = np.array([0.10, 0.50, 0.10, 0.10, 0.10])  # count 1 is low, but count 2 jumps back up
    assert plateau_min_count(counts, changes, ref_min=30, tolerance=0.10) == 3
