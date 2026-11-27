"""charts for the analyze_csv checks. Each takes a table analyze_csv already made
(so the file isn't read twice), except plot_distribution, which reads one column.

From a notebook: plot_nulls(column_summary(FILE))
                 plot_top_values(value_counts(FILE, "property_type"))
                 plot_distribution(FILE, "last_sale_price")
"""

import matplotlib.pyplot as plt
import pandas as pd

from src.helpers.analyze_csv import PATTERNS, read_columns

BAR = "#2a78d6"  # one hue: every chart here is a single series
INK = "#0b0b0b"
QUIET = "#52514e"
GRID = "#e4e3df"


def style(ax: plt.Axes, title: str, value_axis: str, pad: float = 12) -> None:
    # Recessive frame: no box, a light grid along the value axis only.
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=pad)
    for side in ("top", "right", "left" if value_axis == "x" else "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom" if value_axis == "x" else "left"].set_color(GRID)
    ax.grid(axis=value_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=QUIET, labelsize=9, length=0)


def fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.4g}"


def bar_height(n_bars: int) -> float:
    return max(2.0, 0.28 * n_bars + 0.8)


def plot_nulls(summary: pd.DataFrame) -> None:
    """Null percent per column, most missing at the top. Takes column_summary's output."""
    data = summary["null_pct"].sort_values()
    fig, ax = plt.subplots(figsize=(8, bar_height(len(data))))
    ax.barh(data.index, data.values, color=BAR, height=0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of rows empty", color=QUIET, fontsize=9)
    style(ax, "Empty cells by column", "x")
    plt.show()


def plot_top_values(counts: pd.DataFrame, top: int = 20) -> None:
    """The `top` most common values of one column, most common at the top. Takes value_counts's output."""
    data = counts["count"].head(top).iloc[::-1]
    shown = f"top {len(data)} of {len(counts):,}" if len(counts) > top else f"all {len(counts)}"
    fig, ax = plt.subplots(figsize=(8, bar_height(len(data))))
    ax.barh(data.index.astype(str), data.values, color=BAR, height=0.6)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    ax.set_xlabel("rows", color=QUIET, fontsize=9)
    style(ax, f"{counts.index.name}: {shown} values", "x")
    plt.show()


def plot_distribution(file: str, column: str, low_pct: float = 1, high_pct: float = 99, bins: int = 50) -> None:
    """Histogram of one number column between its low_pct and high_pct percentiles.

    The extremes are cut from the picture only (a $1B sale would squash every other
    bar into one); the subtitle says how many rows fell outside. Values that aren't
    numbers are left out, as in number_ranges.
    """
    values = read_columns(file, [column])[column]
    numbers = pd.to_numeric(values[values.str.fullmatch(PATTERNS["number"])])
    lo, hi = numbers.quantile([low_pct / 100, high_pct / 100])
    inside = numbers[(numbers >= lo) & (numbers <= hi)]

    fig, ax = plt.subplots(figsize=(8, 3.2))
    counts = inside.value_counts().sort_index()
    if len(counts) <= bins:
        # Few distinct values (bedrooms, years): one bar per value, not bins that split them unevenly.
        gap = pd.Series(counts.index).diff().min() if len(counts) > 1 else 1
        ax.bar(counts.index, counts.values, width=0.7 * gap, color=BAR)
    else:
        ax.hist(inside, bins=bins, color=BAR, edgecolor="white", linewidth=0.5)
    ax.xaxis.set_major_formatter(lambda x, _: fmt(x))
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}")
    ax.set_ylabel("rows", color=QUIET, fontsize=9)
    style(ax, f"{column}, p{low_pct:g} to p{high_pct:g}", "y", pad=24)
    ax.text(0, 1.03, f"{len(numbers) - len(inside):,} of {len(numbers):,} rows outside {fmt(lo)} to {fmt(hi)} "
            f"not shown (full range {fmt(numbers.min())} to {fmt(numbers.max())})",
            transform=ax.transAxes, fontsize=8.5, color=QUIET)
    plt.show()
