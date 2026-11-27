import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, shape

from src.build.export_web import (
    BUDGET_MB, SALE_COLUMNS, build, county_panels, pack_sales, sale_detail_files, simplified_geojson, unpack_sales,
    waterfall_dollars, write_outputs, zip_values,
)

FEATURES = ["Size", "Lot", "Bedrooms", "Bathrooms", "Age", "County", "Affluence", "Latitude", "PDC"]


def test_waterfall_sums_to_prediction():
    contrib = pd.Series([0.30, -0.10, 0.05, 0.20, -0.02, 0.01, 0.15, -0.07, 0.03], index=FEATURES)
    base, market = 12.5, 0.12
    steps = waterfall_dollars(contrib, base, market)
    start = np.exp(base + market)
    assert sum(s["dollars"] for s in steps) == pytest.approx(np.exp(base + market + contrib.sum()) - start, rel=1e-12)
    assert steps[0]["label"] == "Size"
    assert steps[0]["dollars"] == pytest.approx(start * (np.exp(0.30) - 1))


def test_waterfall_groups_the_rest():
    contrib = pd.Series([0.30, -0.10, 0.05, 0.20, -0.02, 0.01, 0.15, -0.07, 0.03], index=FEATURES)
    steps = waterfall_dollars(contrib, 12.0, 0.0, top=5)
    assert [s["label"] for s in steps] == ["Size", "Bathrooms", "Affluence", "Lot", "Latitude", "4 smaller"]


def test_waterfall_skips_zero_contributions():
    contrib = pd.Series([0.30, 0.0, -0.10], index=["Size", "Property type", "Age"])
    steps = waterfall_dollars(contrib, 12.0, 0.0, top=1)
    assert [s["label"] for s in steps] == ["Size", "1 smaller"]


def sales_frame(n: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "property_id": [f"p{i}" for i in range(n)],
        "formatted_address": [f"{i} Example Rd, Town, VA 2{i:04d}" for i in range(n)],
        "longitude": rng.uniform(-83, -75, n), "latitude": rng.uniform(36.5, 39.5, n),
        "county_fips": ["51001", "51003"] * (n // 2),
        "population": ["Single Family"] * (n // 2) + ["All types"] * (n // 2),
        "property_type": ["Single Family"] * n,
        "sale_month": pd.to_datetime(["2024-06-01"] * n),
        "actual_price": rng.uniform(1e5, 9e5, n).round(),
        **{f"predicted_price_{m}_{f}": rng.uniform(1e5, 9e5, n).round()
           for m in ("lgbm", "regression") for f in ("valuation", "forecast")},
    })


def test_pack_sales_round_trip():
    tp = sales_frame()
    data, manifest = pack_sales(tp)
    assert manifest["n"] == len(tp) and manifest["columns"] == SALE_COLUMNS
    assert len(data) == 4 * len(tp) * len(SALE_COLUMNS)
    cols = unpack_sales(data, manifest)
    np.testing.assert_allclose(cols["lon"], tp.longitude, rtol=1e-6)
    np.testing.assert_allclose(cols["pred_regression_forecast"], tp.predicted_price_regression_forecast, rtol=1e-6)
    assert [manifest["counties"][int(i)] for i in cols["county_index"]] == tp.county_fips.tolist()
    assert [manifest["populations"][int(i)] for i in cols["population_index"]] == tp.population.tolist()


def test_simplified_geojson_keeps_ids_and_shrinks():
    pts = gpd.GeoSeries([Point(0, 0), Point(30_000, 0)], crs=3968).buffer(14_000, quad_segs=256)
    gdf = gpd.GeoDataFrame({"county_fips": ["51001", "51003"], "other": [1, 2]}, geometry=pts).to_crs(4326)
    out = simplified_geojson(gdf, "county_fips", tolerance_m=500)
    assert [f["properties"] for f in out["features"]] == [{"id": "51001"}, {"id": "51003"}]
    n_in = sum(len(g.exterior.coords) for g in gdf.geometry)
    n_out = sum(len(f["geometry"]["coordinates"][0]) for f in out["features"])
    assert n_out < n_in / 4
    assert all(shape(f["geometry"]).is_valid for f in out["features"])
    x = out["features"][0]["geometry"]["coordinates"][0][0][0]
    assert x == round(x, 5)


def panel_inputs():
    growth = pd.DataFrame({
        "population": ["Single Family"] * 2, "county_fips": ["51001", "51051"],
        "county_name": ["Accomack County", "Dickenson County"], "pdc_name": ["PDC A", "PDC B"],
        "region": ["East", "Southwest"], "n": [375, 29], "own": [0.53, np.nan], "own_se": [0.07, np.nan],
        "growth": [0.57, 0.37], "ci_lo": [0.47, 0.25], "ci_hi": [0.69, 0.49], "weight": [0.28, 0.0],
        "source": ["mostly PDC", "no estimate"], "median_price_2020": [187_000.0, 70_000.0],
        "median_price_2024": [290_747.0, np.nan],
    })
    errors = pd.DataFrame({
        "population": "Single Family", "model": ["LightGBM", "regression", "LightGBM", "regression"],
        "framing": "valuation", "area_id": ["51001", "51001", "VA", "VA"], "n": [100, 100, 9000, 9000],
        "mean_residual": 0.0, "rmse": 0.2, "mdape": [0.09, 0.11, 0.08, 0.11], "low_n": False,
        "area_level": ["county", "county", "state", "state"],
    })
    shap = pd.DataFrame({
        "feature": [f"f{i}" for i in range(7)], "area": "51001", "mean_shap": np.linspace(-0.3, 0.3, 7),
        "mean_abs_shap": [0.01, 0.5, 0.2, 0.3, 0.05, 0.4, 0.1], "n": 100, "low_n": False,
        "population": "Single Family", "area_level": "county",
    })
    traits = pd.DataFrame({"county_fips": ["51001"], "detached_owned": [-0.1], "affluence": [-0.6],
                           "newer_long_commute": [-0.3]})
    months = pd.date_range("2020-01-01", "2024-12-01", freq="MS")
    index = pd.DataFrame({"population": "Single Family", "pdc_name": "PDC A", "source": "region",
                          "sale_month": months, "level": np.linspace(0, 0.5, len(months)),
                          "kind": ["training"] * 48 + ["valuation_2024"] * 12})
    return growth, errors, shap, traits, index


def test_county_panel_contents():
    panels = county_panels(*panel_inputs())
    p = panels["Single Family"]["51001"]
    assert p["name"] == "Accomack County" and p["pdc"] == "PDC A"
    assert p["growth"]["value"] == pytest.approx(0.57) and p["growth"]["source"] == "mostly PDC"
    assert p["model_error"] == {"lgbm": 0.09, "regression": 0.11, "statewide_lgbm": 0.08,
                                "statewide_regression": 0.11, "n": 100, "low_n": False}
    assert [d["feature"] for d in p["drivers"]] == ["f1", "f5", "f3", "f2", "f6"]
    assert len(p["index"]["level"]) == 48 and len(p["index"]["valuation_2024"]) == 12
    assert p["traits"]["affluence"] == pytest.approx(-0.6)


def test_county_panel_no_estimate():
    p = county_panels(*panel_inputs())["Single Family"]["51051"]
    assert p["growth"]["source"] == "no estimate"
    assert p["growth"]["own"] is None and p["growth"]["own_se"] is None
    assert p["growth"]["value"] == pytest.approx(0.37)       # its PDC's figure
    assert p["typical_price_2024"] is None
    assert p["model_error"] is None and p["drivers"] == [] and p["traits"] is None and p["index"] is None


def test_zip_values_missing_is_null():
    errors = pd.DataFrame({
        "population": "All types", "model": ["LightGBM", "regression"], "framing": "valuation",
        "area_id": ["20105", "20105"], "n": [8, 8], "mean_residual": 0.0, "rmse": 0.2, "mdape": [0.08, 0.1],
        "low_n": True, "area_level": "zip",
    })
    traits = pd.DataFrame({"zip_code": ["20106"], "detached_owned": [1.1], "affluence": [0.8],
                           "newer_long_commute": [0.4]})
    out = zip_values(errors, traits)
    assert out["All types"]["20105"] == {"error_lgbm": 0.08, "error_regression": 0.1, "n": 8, "low_n": True,
                                         "detached_owned": None, "affluence": None, "newer_long_commute": None}
    assert out["All types"]["20106"]["error_lgbm"] is None
    assert out["Single Family"]["20106"]["affluence"] == pytest.approx(0.8)


def test_sale_detail_waterfall_matches_prediction():
    tp = sales_frame(4)
    shap_sale = pd.DataFrame(np.full((4, 3), 0.05), columns=["Size", "Age", "County"])
    shap_sale = shap_sale.assign(population=tp.population, property_id=tp.property_id, sale_month=tp.sale_month)
    houses = pd.DataFrame({"property_id": tp.property_id, "square_footage": 2150, "bedrooms": 4,
                           "bathrooms": 2.5, "year_built": 1987})
    files = sale_detail_files(tp, shap_sale, houses)
    assert sorted(files) == ["51001", "51003"]
    s, h = files["51001"]["sales"], files["51001"]["houses"]
    assert s["row"] == [0, 2] and s["month"] == [6, 6] and h["sqft"] == [2150, 2150] and h["baths"] == [2.5, 2.5]
    assert [h["address"][j] for j in s["house"]] == tp.formatted_address[[0, 2]].tolist()
    for row, steps in zip(s["row"], s["waterfall"]):
        pred = tp.predicted_price_lgbm_valuation[row]
        start = pred - 100 * sum(d for _, d in steps)       # how the page derives the start
        assert abs(start - pred * np.exp(-0.15)) <= 50 * len(steps)


def test_sale_detail_stores_each_house_once():
    tp = sales_frame(4).assign(property_id=["p0", "p1", "p0", "p1"], county_fips="51001")
    shap_sale = pd.DataFrame({"Size": [0.1] * 4}).assign(population=tp.population, property_id=tp.property_id,
                                                         sale_month=tp.sale_month)
    houses = pd.DataFrame({"property_id": ["p0", "p1"], "square_footage": [900, 1800], "bedrooms": 2,
                           "bathrooms": 1.0, "year_built": 1950})
    f = sale_detail_files(tp, shap_sale, houses)["51001"]
    assert len(f["houses"]["address"]) == 2 and f["sales"]["house"] == [0, 1, 0, 1]
    assert f["houses"]["sqft"] == [900, 1800]


def test_main_refuses_pii(tmp_path):
    tables = {"county_growth": pd.DataFrame({"county_fips": ["51001"], "owner_name": ["A Person"]})}
    with pytest.raises(ValueError, match="owner_name"):
        files = build(tables, {})
        write_outputs(files, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_budget_enforced(tmp_path):
    files = {"sales.bin": b"\0" * int((BUDGET_MB + 1) * 1024 * 1024), "charts.json": b"{}"}
    with pytest.raises(ValueError, match="sales.bin"):
        write_outputs(files, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_write_outputs_replaces_stale_detail_files(tmp_path):
    (tmp_path / "sale_detail").mkdir()
    (tmp_path / "sale_detail" / "51999.json").write_text("{}")
    write_outputs({"sale_detail/51001.json": json.dumps({"row": []}).encode()}, tmp_path)
    assert sorted(p.name for p in (tmp_path / "sale_detail").iterdir()) == ["51001.json"]
