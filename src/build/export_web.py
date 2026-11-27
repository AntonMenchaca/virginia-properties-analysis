"""Turns the analysis exports into the compact files the interactive page reads (web/public/data/).

Run: uv run python -m src.build.export_web  (after notebooks 06-08 have written exports/; the per-sale files
come from notebook 08 and are not committed, the web files are).

Outputs:
- counties.geojson, zips.geojson: boundaries with ids only, simplified as one coverage (shared borders stay
  shared) at BOUNDARY_TOLERANCE_M = 250 m, which keeps both files well under the boundary budget while county
  outlines still read at statewide and metro zoom.
- county_panels.json, zip_values.json, charts.json: the panel, map and chart numbers.
- sales.bin + sales.json: every 2024 test sale as little-endian float32 columns (see SALE_COLUMNS), plus a
  manifest naming the columns and the county / population codes. A sale's id on the page is its row here.
- sale_detail/<county_fips>.json: address, house details and the LightGBM waterfall per sale, columnar,
  loaded when a sale is clicked.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd

from src.analysis.model import check_no_pii
from src.config import CB_COUNTY_PATH, CB_ZCTA_PATH, DB_PATH, ROOT

BUDGET_MB = 25
BOUNDARY_BUDGET_MB = 3
BOUNDARY_TOLERANCE_M = 250
VA_CRS = 3968  # NAD83 / Virginia Lambert, meters
EXPORTS_DIR = ROOT / "exports"
WEB_DATA_DIR = ROOT / "web" / "public" / "data"
BOUNDARY_FILES = ("counties.geojson", "zips.geojson")

SALE_COLUMNS = ["lon", "lat", "actual_price", "pred_lgbm_valuation", "pred_lgbm_forecast",
                "pred_regression_valuation", "pred_regression_forecast", "county_index", "population_index"]
TRAITS = ["detached_owned", "affluence", "newer_long_commute"]
POPULATIONS = ["Single Family", "All types"]
SALE_KEY = ["population", "property_id", "sale_month"]


def _num(x, digits: int = 5):
    """A JSON-ready number: NaN becomes None, floats are rounded to keep the files small."""
    if x is None or (isinstance(x, float) and math.isnan(x)) or (isinstance(x, np.floating) and np.isnan(x)):
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    return round(float(x), digits)


def _dumps(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


# Boundaries ---------------------------------------------------------------------------------------------------

def simplified_geojson(gdf: gpd.GeoDataFrame, id_col: str, tolerance_m: float) -> dict:
    """GeoJSON (EPSG:4326) with only an `id` property, simplified in meters as one coverage so neighbouring
    shapes keep a common border; coordinates rounded to 5 decimals (about 1 m)."""
    g = gdf.to_crs(VA_CRS)
    geom = g.geometry.simplify_coverage(tolerance_m).make_valid()
    geom = gpd.GeoSeries(geom.to_numpy(), crs=VA_CRS).to_crs(4326).set_precision(1e-5).make_valid()
    out = gpd.GeoDataFrame({"id": g[id_col].astype(str).to_numpy()}, geometry=geom.to_numpy(), crs=4326)
    return json.loads(out.to_json(drop_id=True))


# Panels and map values ----------------------------------------------------------------------------------------

def _errors(errors_by_area: pd.DataFrame, level: str) -> pd.DataFrame:
    """Valuation-framing median absolute % error by population x area, one column per model."""
    e = errors_by_area[(errors_by_area.area_level == level) & (errors_by_area.framing == "valuation")]
    wide = e.pivot_table(index=["population", "area_id"], columns="model", values="mdape", aggfunc="first")
    lg = e[e.model == "LightGBM"].set_index(["population", "area_id"])[["n", "low_n"]]
    return wide.join(lg)


def county_panels(growth: pd.DataFrame, errors_by_area: pd.DataFrame, shap_by_area: pd.DataFrame,
                  county_traits: pd.DataFrame, index_paths: pd.DataFrame) -> dict:
    """Everything the county panel and county map show, by population then county FIPS. A county with no
    growth estimate of its own keeps its PDC's figure (source "no estimate", own and own_se null)."""
    err = _errors(errors_by_area, "county")
    state = _errors(errors_by_area, "state").reset_index().set_index("population")
    shap = shap_by_area[shap_by_area.area_level == "county"]
    traits = county_traits.set_index("county_fips")
    out: dict = {}
    for pop, g in growth.groupby("population", sort=False):
        idx = index_paths[index_paths.population == pop]
        panels = {}
        for r in g.itertuples(index=False):
            e = err.loc[(pop, r.county_fips)] if (pop, r.county_fips) in err.index else None
            s = shap[(shap.population == pop) & (shap.area == r.county_fips)].nlargest(5, "mean_abs_shap")
            path = idx[idx.pdc_name == r.pdc_name].sort_values("sale_month")
            train, val = path[path.kind == "training"], path[path.kind == "valuation_2024"]
            panels[r.county_fips] = {
                "name": r.county_name, "pdc": r.pdc_name, "region": r.region, "n": int(r.n),
                "growth": {"value": _num(r.growth), "lo": _num(r.ci_lo), "hi": _num(r.ci_hi),
                           "weight": _num(r.weight), "source": r.source, "own": _num(r.own),
                           "own_se": _num(r.own_se)},
                "typical_price_2020": _num(r.median_price_2020, 0),
                "typical_price_2024": _num(r.median_price_2024, 0),
                "model_error": None if e is None else {
                    "lgbm": _num(e["LightGBM"]), "regression": _num(e["regression"]),
                    "statewide_lgbm": _num(state.loc[pop, "LightGBM"]),
                    "statewide_regression": _num(state.loc[pop, "regression"]),
                    "n": int(e["n"]), "low_n": bool(e["low_n"])},
                "drivers": [{"feature": d.feature, "mean_shap": _num(d.mean_shap),
                             "mean_abs_shap": _num(d.mean_abs_shap)} for d in s.itertuples(index=False)],
                "traits": ({t: _num(traits.at[r.county_fips, t]) for t in TRAITS}
                           if r.county_fips in traits.index else None),
                "index": None if train.empty else {
                    "source": train.source.iloc[0],
                    "months": train.sale_month.dt.strftime("%Y-%m").tolist(),
                    "level": [_num(v) for v in train.level],
                    "valuation_months": val.sale_month.dt.strftime("%Y-%m").tolist(),
                    "valuation_2024": [_num(v) for v in val.level]},
            }
        out[pop] = panels
    return out


def zip_values(errors_by_area: pd.DataFrame, zip_traits: pd.DataFrame) -> dict:
    """Zip-level map values by population then zip: valuation errors for both models (null where the zip had
    no test sales) and the trait scores (the same for both populations; null where the zip has none)."""
    err = _errors(errors_by_area, "zip")
    traits = zip_traits.set_index("zip_code")
    out: dict = {}
    for pop in POPULATIONS:
        zips = sorted(set(traits.index) | {z for p, z in err.index if p == pop})
        vals = {}
        for z in zips:
            e = err.loc[(pop, z)] if (pop, z) in err.index else None
            vals[z] = {"error_lgbm": None if e is None else _num(e["LightGBM"]),
                       "error_regression": None if e is None else _num(e["regression"]),
                       "n": None if e is None else int(e["n"]),
                       "low_n": None if e is None else bool(e["low_n"]),
                       **{t: _num(traits.at[z, t]) if z in traits.index else None for t in TRAITS}}
        out[pop] = vals
    return out


# Sales --------------------------------------------------------------------------------------------------------

def _codes(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    cats = sorted(values.unique())
    return pd.Categorical(values, categories=cats).codes.astype(np.float32), cats


def pack_sales(test_predictions: pd.DataFrame) -> tuple[bytes, dict]:
    """The sales as float32 columns, one after another in SALE_COLUMNS order, plus a manifest."""
    tp = test_predictions
    county, counties = _codes(tp.county_fips)
    pop, pops = _codes(tp.population)
    cols = {"lon": tp.longitude, "lat": tp.latitude, "actual_price": tp.actual_price,
            **{f"pred_{m}_{f}": tp[f"predicted_price_{m}_{f}"]
               for m in ("lgbm", "regression") for f in ("valuation", "forecast")},
            "county_index": county, "population_index": pop}
    data = b"".join(np.asarray(cols[c], dtype="<f4").tobytes() for c in SALE_COLUMNS)
    manifest = {"n": len(tp), "dtype": "float32", "byte_order": "little", "columns": SALE_COLUMNS,
                "counties": counties, "populations": pops}
    return data, manifest


def unpack_sales(data: bytes, manifest: dict) -> dict[str, np.ndarray]:
    arr = np.frombuffer(data, dtype="<f4").reshape(len(manifest["columns"]), manifest["n"])
    return dict(zip(manifest["columns"], arr))


def waterfall_dollars(contrib: pd.Series, base: float, market_term: float, top: int = 5) -> list[dict]:
    """A prediction's SHAP contributions (log points) as dollar steps from exp(base + market_term), the price
    of an average house at that month's market. The largest |contribution| goes first; each step multiplies
    the running price by exp(c), so the steps add up exactly to the prediction minus the start. The
    contributions after the first `top` are one step, "N smaller"; zero contributions are left out."""
    c = contrib[contrib != 0]
    c = c.reindex(c.abs().sort_values(ascending=False, kind="stable").index)
    price, steps = math.exp(base + market_term), []
    groups = [(label, v) for label, v in c.iloc[:top].items()]
    if len(c) > top:
        groups.append((f"{len(c) - top} smaller", c.iloc[top:].sum()))
    for label, v in groups:
        after = price * math.exp(v)
        steps.append({"label": label, "dollars": after - price})
        price = after
    return steps


def sale_detail_files(test_predictions: pd.DataFrame, shap_by_sale: pd.DataFrame,
                      houses: pd.DataFrame) -> dict[str, dict]:
    """Per county FIPS, what the sale panel needs beyond sales.bin, as columns (kept compact: 157k sales).

    - `houses`: each house once (a single-family sale also appears under All types): address, type (an
      index into `types`), sqft, beds, baths, year built.
    - `sales`: `row` (the sale's row in sales.bin), `house` (index into `houses`), `month` (1-12, 2024) and
      `waterfall`: the LightGBM valuation waterfall as [feature, hundreds of dollars] steps, where feature
      indexes `features`, or is -N for "N smaller".

    The waterfall's start is the prediction minus the sale's SHAP contributions (the model's average plus
    the sale's own cross-fitted market level). The page takes start = prediction - 100 * sum(steps), so the
    waterfall always lands exactly on the prediction; rounding moves the start by at most $50 a step."""
    tp = test_predictions.reset_index(drop=True)
    sh = shap_by_sale.reset_index(drop=True)
    if not tp[SALE_KEY].equals(sh[SALE_KEY]):
        raise ValueError("shap_by_sale rows don't line up with test_predictions")
    features = [c for c in sh.columns if c not in SALE_KEY]
    position = {f: i for i, f in enumerate(features)}
    types = sorted(tp.property_type.unique())
    contrib = sh[features].to_numpy(float)
    start_log = np.log(tp.predicted_price_lgbm_valuation.to_numpy(float)) - contrib.sum(axis=1)
    details = houses.drop_duplicates("property_id").set_index("property_id")

    out: dict[str, dict] = {}
    for fips, rows in tp.groupby("county_fips", sort=True).indices.items():
        sales = tp.iloc[rows]
        house_ids = list(dict.fromkeys(sales.property_id))
        house_pos = {p: i for i, p in enumerate(house_ids)}
        first = sales.drop_duplicates("property_id").set_index("property_id").loc[house_ids]
        hd = details.reindex(house_ids)
        waterfall = []
        for i in rows:
            steps = waterfall_dollars(pd.Series(contrib[i], index=features), start_log[i], 0.0)
            waterfall.append([[position[s["label"]] if s["label"] in position else -int(s["label"].split()[0]),
                               int(round(s["dollars"] / 100))] for s in steps])
        out[fips] = {
            "features": features, "types": types,
            "houses": {"address": first.formatted_address.tolist(),
                       "type": [types.index(t) for t in first.property_type],
                       "sqft": [_num(v, 0) for v in hd.square_footage], "beds": [_num(v, 1) for v in hd.bedrooms],
                       "baths": [_num(v, 1) for v in hd.bathrooms],
                       "year_built": [_num(v, 0) for v in hd.year_built]},
            "sales": {"row": [int(i) for i in rows], "house": [house_pos[p] for p in sales.property_id],
                      "month": sales.sale_month.dt.month.tolist(), "waterfall": waterfall},
        }
    return out


# Charts -------------------------------------------------------------------------------------------------------

def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: (_num(v) if not isinstance(v, str) else v) for k, v in r.items()} for r in df.to_dict("records")]


def charts_json(headline_split: pd.DataFrame, model_comparison: pd.DataFrame, shap_curves: pd.DataFrame) -> dict:
    """The drawer's three charts as records (Vega-Lite filters them by population / framing / feature)."""
    curves = shap_curves.rename(columns={"bin_mid": "x", "mean_shap": "shap"})
    return {"split": _records(headline_split[["population", "piece", "share"]]),
            "comparison": _records(model_comparison),
            "curves": _records(curves[["population", "feature", "region", "x", "shap", "n", "low_n"]])}


# Assembly -----------------------------------------------------------------------------------------------------

def build(tables: dict[str, pd.DataFrame], boundaries: dict[str, gpd.GeoDataFrame]) -> dict[str, bytes]:
    """Every web file as bytes, keyed by its path under web/public/data/. Refuses any input table that
    carries personal data, before doing anything else."""
    for df in tables.values():
        check_no_pii(df)
    t = tables
    data, manifest = pack_sales(t["test_predictions"])
    files = {
        "counties.geojson": _dumps(simplified_geojson(boundaries["counties"], "county_fips", BOUNDARY_TOLERANCE_M)),
        "zips.geojson": _dumps(simplified_geojson(boundaries["zips"], "zip_code", BOUNDARY_TOLERANCE_M)),
        "county_panels.json": _dumps(county_panels(t["county_growth"], t["errors_by_area"], t["shap_by_area"],
                                                   t["county_traits"], t["index_paths"])),
        "zip_values.json": _dumps(zip_values(t["errors_by_area"], t["zip_traits"])),
        "charts.json": _dumps(charts_json(t["headline_split"], t["model_comparison"], t["shap_curves"])),
        "sales.bin": data,
        "sales.json": _dumps(manifest),
    }
    for fips, detail in sale_detail_files(t["test_predictions"], t["shap_by_sale"], t["houses"]).items():
        files[f"sale_detail/{fips}.json"] = _dumps(detail)
    return files


def write_outputs(files: dict[str, bytes], out_dir: Path) -> None:
    """Checks the size budgets, then writes the files (replacing any old sale_detail files) and prints sizes.
    Nothing is written if a budget is exceeded."""
    mb = {k: len(v) / 2**20 for k, v in files.items()}
    total, bounds = sum(mb.values()), sum(mb.get(k, 0) for k in BOUNDARY_FILES)
    listing = "\n".join(f"  {k:32s} {v:7.2f} MB" for k, v in sorted(mb.items(), key=lambda kv: -kv[1])[:12])
    if total > BUDGET_MB or bounds > BOUNDARY_BUDGET_MB:
        raise ValueError(f"web data over budget: total {total:.2f} MB (limit {BUDGET_MB}), boundaries "
                         f"{bounds:.2f} MB (limit {BOUNDARY_BUDGET_MB}); largest files:\n{listing}")
    out_dir = Path(out_dir)
    detail_dir = out_dir / "sale_detail"
    if detail_dir.exists():
        for old in detail_dir.glob("*.json"):
            old.unlink()
    for name, payload in files.items():
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    n_detail = sum(k.startswith("sale_detail/") for k in files)
    print(f"{listing}\n  ({n_detail} sale_detail files)\n  total {total:.2f} MB, boundaries {bounds:.2f} MB")


def load_houses(property_ids: pd.Series) -> pd.DataFrame:
    """House details for the sale panel, read-only from the project database."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        con.register("ids", pd.DataFrame({"property_id": property_ids.unique()}))
        return con.execute("""
            SELECT p.id AS property_id, p.square_footage, p.bedrooms, p.bathrooms, p.year_built
            FROM clean.properties p JOIN ids ON ids.property_id = p.id
        """).df()
    finally:
        con.close()


def main() -> None:
    names = {"county_growth": "06_growth", "headline_split": "07_drivers", "zip_traits": "07_drivers",
             "county_traits": "07_drivers", "errors_by_area": "08_model", "index_paths": "08_model",
             "model_comparison": "08_model", "shap_by_area": "08_model", "shap_curves": "08_model",
             "test_predictions": "08_model", "shap_by_sale": "08_model"}
    tables = {n: pd.read_parquet(EXPORTS_DIR / folder / f"{n}.parquet") for n, folder in names.items()}
    tables["houses"] = load_houses(tables["test_predictions"].property_id)
    counties = gpd.read_file(CB_COUNTY_PATH)
    counties = counties[counties.STATEFP == "51"].rename(columns={"GEOID": "county_fips"})
    zips_used = set(tables["zip_traits"].zip_code) | set(
        tables["errors_by_area"].query("area_level == 'zip'").area_id)
    zcta = gpd.read_file(CB_ZCTA_PATH)
    zcta = zcta[zcta.ZCTA5CE20.isin(zips_used)].rename(columns={"ZCTA5CE20": "zip_code"})
    write_outputs(build(tables, {"counties": counties, "zips": zcta}), WEB_DATA_DIR)


if __name__ == "__main__":
    main()
