"""Outside benchmarks for the Phase 6 growth figures (notebooks/06_price_growth.ipynb).

- FHFA's annual county House Price Index (all-transactions): repeat sales and appraisals on mortgages bought
  or guaranteed by Fannie Mae and Freddie Mac, so it leaves out cash sales.
- Zillow's Observed Rent Index (ZORI, smoothed, all homes): asking rents on Zillow listings, by zip and county.
  Source: Zillow Research, https://www.zillow.com/research/data/.

Neither enters the analysis; they only check it. The files come from src/build/download_benchmarks.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RENT_START = pd.Period("2020-04", "M")  # t = 0, as in src/analysis/rents.py
LAST_T = 56  # December 2024
WINDOW_2020, WINDOW_2024 = range(0, 9), range(48, 57)  # April-December of each year


def read_fhfa_county(path: Path, state: str = "VA") -> pd.DataFrame:
    """One row per county and year: county_fips (text), county_name, year, hpi (NaN where FHFA reports ".")."""
    raw = pd.read_excel(path, header=None, dtype=str)
    header = raw.index[raw.iloc[:, 0].str.strip().eq("State")][0]  # notes sit above the header row
    df = raw.iloc[header + 1:, :6]
    df.columns = ["state", "county_name", "county_fips", "year", "annual_change", "hpi"]
    df = df[df.state.str.strip() == state]
    return pd.DataFrame({"county_fips": df.county_fips.str.strip().str.zfill(5), "county_name": df.county_name.str.strip(),
                         "year": df.year.astype(float).astype(int), "hpi": pd.to_numeric(df.hpi, errors="coerce")
                         }).reset_index(drop=True)


def fhfa_county_growth(rows: pd.DataFrame, y0: int = 2020, y1: int = 2024) -> pd.DataFrame:
    """Growth from `y0` to `y1` for counties with an index value in both years."""
    w = rows.pivot_table(index=["county_fips", "county_name"], columns="year", values="hpi")
    g = (w[y1] / w[y0] - 1).dropna().rename("growth")
    return g.reset_index()


def read_zori(path: Path, state: str = "VA") -> pd.DataFrame:
    """One row per region and month, April 2020 - December 2024: region (zip code or county name, as text),
    county_name, t (months from April 2020), log_zori. Months with no value are left out."""
    df = pd.read_csv(path, dtype={"RegionName": str})
    df = df[df.State == state] if "State" in df.columns else df[df.StateName == state]
    months = [c for c in df.columns if c[:2] == "20" and c[4:5] == "-"]
    long = df.melt(id_vars=["RegionName", "CountyName"] if "CountyName" in df.columns else ["RegionName"],
                   value_vars=months, var_name="month", value_name="zori").dropna(subset=["zori"])
    long["t"] = (pd.PeriodIndex(long.month.str[:7], freq="M") - RENT_START).map(lambda d: d.n)
    long = long[long.t.between(0, LAST_T)]
    county = long.CountyName if "CountyName" in long.columns else long.RegionName
    return pd.DataFrame({"region": long.RegionName.astype(str), "county_name": county, "t": long.t.astype(int),
                         "log_zori": np.log(long.zori.astype(float))}).sort_values(["region", "t"]).reset_index(drop=True)


def zori_growth(long: pd.DataFrame) -> pd.DataFrame:
    """2020->2024 growth per region: the April-December 2024 average of log ZORI against April-December 2020's,
    for regions with every month of both windows. Comparing whole windows sidesteps the season."""
    w = long.pivot_table(index=["region", "county_name"], columns="t", values="log_zori")
    need = [*WINDOW_2020, *WINDOW_2024]
    if not set(need) <= set(w.columns):
        return pd.DataFrame(columns=["region", "county_name", "growth"])
    w = w[w[need].notna().all(axis=1)]
    g = np.expm1(w[list(WINDOW_2024)].mean(axis=1) - w[list(WINDOW_2020)].mean(axis=1)).rename("growth")
    return g.reset_index()


def zori_monthly_change(long: pd.DataFrame) -> pd.Series:
    """The typical month-to-month change in log ZORI: the median across regions, indexed by the later month."""
    w = long.pivot_table(index="region", columns="t", values="log_zori")
    return w.diff(axis=1).median().dropna()
