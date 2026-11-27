"""The committed web data says what the committed analysis exports say: if one is rebuilt without the other,
these fail. (The exports are rounded to 5 decimals in the web files.)"""
import json

import pandas as pd
import pytest

from src.config import ROOT

EXPORTS = ROOT / "exports"
WEB = ROOT / "web" / "public" / "data"


def web_json(name: str) -> dict:
    return json.loads((WEB / name).read_text())


def test_model_comparison_matches_exports():
    exported = pd.read_parquet(EXPORTS / "08_model" / "model_comparison.parquet")
    shown = pd.DataFrame(web_json("charts.json")["comparison"])
    key = ["population", "framing", "model"]
    merged = exported.merge(shown, on=key, suffixes=("", "_web"), validate="one_to_one")
    assert len(merged) == len(exported) == 8
    for col in ["rmse", "rmse_lo", "rmse_hi", "mdape", "mdape_lo", "mdape_hi"]:
        assert merged[f"{col}_web"].to_numpy() == pytest.approx(merged[col].to_numpy(), abs=1e-5), col


def test_county_growth_matches_exports():
    exported = pd.read_parquet(EXPORTS / "06_growth" / "county_growth.parquet")
    panels = web_json("county_panels.json")
    for r in exported.itertuples(index=False):
        g = panels[r.population][r.county_fips]["growth"]
        assert g["source"] == r.source
        assert (g["value"], g["lo"], g["hi"], g["weight"]) == pytest.approx(
            (r.growth, r.ci_lo, r.ci_hi, r.weight), abs=1e-5), r.county_fips


def test_statewide_error_matches_exports():
    errors = pd.read_parquet(EXPORTS / "08_model" / "errors_by_area.parquet")
    state = errors[(errors.area_level == "state") & (errors.framing == "valuation")]
    panels = web_json("county_panels.json")
    for pop, rows in state.groupby("population"):
        lgbm = rows.loc[rows.model == "LightGBM", "mdape"].item()
        shown = [p["model_error"]["statewide_lgbm"] for p in panels[pop].values() if p["model_error"]]
        assert shown and all(v == pytest.approx(lgbm, abs=1e-5) for v in shown)


def test_sales_count_matches_exports():
    """Every 2024 test sale is on the page: the band table counts each one once per model and framing."""
    bands = pd.read_parquet(EXPORTS / "08_model" / "errors_by_band.parquet")
    scored = bands[(bands.model == "LightGBM") & (bands.framing == "valuation")]
    assert web_json("sales.json")["n"] == scored.n.sum()
