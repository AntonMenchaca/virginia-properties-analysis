import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.analysis.benchmarks import fhfa_county_growth, read_fhfa_county, read_zori, zori_growth, zori_monthly_change

FHFA_HEADER = ["State", "County", "FIPS code", "Year", "Annual Change (%)", "HPI", "HPI with 1990 base",
               "HPI with 2000 base"]


def write_fhfa(path, rows):
    """An FHFA county workbook: title and notes above the header row, as the published file has."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["HPI for Counties (All-Transactions Index)"])
    ws.append([])
    ws.append(["* These annual county indexes should be considered developmental."])
    ws.append(["Last updated: March 31, 2026."])
    ws.append(["Not Seasonally Adjusted (NSA) "])
    ws.append(FHFA_HEADER)
    for r in rows:
        ws.append(r)
    wb.save(path)


def test_reads_fhfa_rows_for_one_state_with_fips_kept_as_text(tmp_path):
    path = tmp_path / "fhfa.xlsx"
    write_fhfa(path, [["VA", "Accomack", "51001", 2020, 3.1, 150.0, 120.0, 110.0],
                      ["VA", "Accomack", "51001", 2024, 9.0, 210.0, 168.0, 154.0],
                      ["NC", "Alamance", "37001", 2020, 2.0, 140.0, 115.0, 105.0]])
    out = read_fhfa_county(path, state="VA")
    assert list(out.columns) == ["county_fips", "county_name", "year", "hpi"]
    assert out.county_fips.tolist() == ["51001", "51001"] and out.year.tolist() == [2020, 2024]


def test_fhfa_missing_values_are_nan(tmp_path):
    path = tmp_path / "fhfa.xlsx"
    write_fhfa(path, [["VA", "Bath", "51017", 2020, None, ".", None, None]])  # FHFA marks a thin year with "."
    assert np.isnan(read_fhfa_county(path, state="VA").hpi.iloc[0])


def test_fhfa_county_growth_is_the_ratio_of_the_two_years():
    rows = pd.DataFrame({"county_fips": ["51001", "51001", "51017", "51017"], "county_name": ["A", "A", "B", "B"],
                         "year": [2020, 2024, 2020, 2024], "hpi": [150.0, 210.0, 100.0, np.nan]})
    out = fhfa_county_growth(rows).set_index("county_fips")
    assert out.loc["51001", "growth"] == pytest.approx(210 / 150 - 1)
    assert "51017" not in out.index  # no 2024 value: no growth


ZORI_COLUMNS = ["RegionID", "SizeRank", "RegionName", "RegionType", "StateName", "State", "City", "Metro",
                "CountyName", "2020-03-31", "2020-04-30", "2020-05-31", "2024-12-31", "2025-01-31"]


def write_zori(path, rows):
    pd.DataFrame(rows, columns=ZORI_COLUMNS).to_csv(path, index=False)


def test_reads_zori_rows_for_one_state_in_the_window_as_long_form(tmp_path):
    path = tmp_path / "zori.csv"
    write_zori(path, [[1, 1, "22193", "zip", "VA", "VA", "Woodbridge", "Washington", "Prince William County",
                       1500, 1510, 1520, 1900, 1910],
                      [2, 2, "27601", "zip", "NC", "NC", "Raleigh", "Raleigh", "Wake County", 1400, 1410, 1420, 1800, 1810]])
    out = read_zori(path, state="VA")
    assert list(out.columns) == ["region", "county_name", "t", "log_zori"]
    assert out.region.tolist() == ["22193"] * 3          # zip codes stay text; March 2020 and 2025 are outside
    assert out.t.tolist() == [0, 1, 56]                  # months from April 2020
    assert out.log_zori.iloc[0] == pytest.approx(np.log(1510))


def test_zori_zip_codes_keep_leading_zeros(tmp_path):
    path = tmp_path / "zori.csv"
    write_zori(path, [[1, 1, "01001", "zip", "VA", "VA", "X", "Y", "Z", 1, 1, 1, 1, 1]])
    assert read_zori(path, state="VA").region.iloc[0] == "01001"


def test_zori_growth_compares_april_to_december_averages():
    # flat, then up 0.09 from August 2024 (t = 52): 5 of the 9 months in the 2024 window are up, so the window
    # average is 0.05 above 2020's; December alone would say 0.09, and April alone 0
    t = np.arange(57)
    long = pd.DataFrame({"region": "a", "county_name": "A", "t": t, "log_zori": np.where(t >= 52, 0.09, 0.0)})
    out = zori_growth(long).set_index("region")
    assert out.loc["a", "growth"] == pytest.approx(np.expm1(0.05))


def test_zori_growth_needs_every_month_of_both_windows():
    full = pd.DataFrame({"region": "a", "county_name": "A", "t": range(57), "log_zori": 0.0})
    gap = pd.DataFrame({"region": "b", "county_name": "B", "t": [t for t in range(57) if t != 50], "log_zori": 0.0})
    assert zori_growth(pd.concat([full, gap])).region.tolist() == ["a"]


def test_zori_monthly_change_is_the_median_across_regions():
    long = pd.DataFrame({"region": ["a"] * 3 + ["b"] * 3 + ["c"] * 3, "county_name": "X", "t": [0, 1, 2] * 3,
                         "log_zori": [0.0, 0.01, 0.02, 0.0, 0.03, 0.04, 0.0, 0.02, 0.05]})
    out = zori_monthly_change(long)
    assert out.index.tolist() == [1, 2]
    assert out.tolist() == pytest.approx([0.02, 0.01])
