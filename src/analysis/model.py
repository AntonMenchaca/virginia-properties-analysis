"""The price model, for Phase 8 (notebooks/08_price_model.ipynb).

Both models predict a time-adjusted price: log price minus a monthly market index for the sale's PDC. That way
neither has to extrapolate time to a year it never saw, and the two framings differ by one term, the market level
added back for the test year:
- valuation: the level is known at the sale month (cross-fitted from other test-year sales, never the sale's own);
- forecast: only what was known at the end of the training years (the last level, or its recent drift).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.drivers import Stage2Fit, fit_stage1, fit_stage2, local_level_smooth
from src.analysis.prices import OUTLIER_K, _design

INDEX_COLUMNS = ["pdc_name", "sale_month", "level", "level_se", "source"]
FORECAST_RULES = ("level", "drift")


def _month_range(*frames: pd.DataFrame) -> pd.DatetimeIndex:
    months = pd.to_datetime(pd.concat([f.sale_month for f in frames]))
    return pd.date_range(months.min(), months.max(), freq="MS")


def _fit_index(sales: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """Stage 1's month effects (house and zip held fixed) on `months`, smoothed; months without sales are carried
    by the smoother."""
    fit = fit_stage1(sales)
    eff = fit.time_effects.copy()
    eff.index = pd.to_datetime(eff.index)
    se = fit.time_se.copy()
    se.index = eff.index
    s = local_level_smooth(eff.reindex(months), se.reindex(months))
    return pd.DataFrame({"sale_month": months, "level": s.level.to_numpy(), "level_se": s.level_se.to_numpy()})


def flag_training_outliers(sales: pd.DataFrame, k: float = OUTLIER_K) -> pd.Series:
    """Phase 6's price-outlier rule (prices.flag_price_outliers) for any span of years, so it can be fitted on
    the training years alone: stage 1's residual (house, zip and sale-year effects), centred on the median of
    the sale's PDC and year, flagged beyond k robust SDs (1.4826 x MAD)."""
    resid = fit_stage1(sales, time="year").resid
    centred = resid - resid.groupby([sales.pdc_name.to_numpy(), sales.year.to_numpy()]).transform("median")
    spread = 1.4826 * (centred - centred.median()).abs().median()
    return (centred.abs() > k * spread).rename("price_outlier")


def pdc_index(sales: pd.DataFrame, min_sales: int, months: pd.DatetimeIndex | None = None,
              own: set | None = None) -> pd.DataFrame:
    """A smoothed monthly market index for each PDC, relative to its first month. A PDC with fewer than `min_sales`
    sales takes its region's index (fitted on all the region's sales) and is labelled "region". `own`, if given,
    fixes which PDCs get their own index instead of counting `sales`."""
    months = _month_range(sales) if months is None else months
    counts = sales.pdc_name.value_counts()
    own = set(counts[counts >= min_sales].index) if own is None else set(own)
    region_of = sales.groupby("pdc_name").region.first()
    region_cache: dict[str, pd.DataFrame] = {}
    parts = []
    for pdc in sorted(counts.index):
        if pdc in own:
            part, source = _fit_index(sales[sales.pdc_name == pdc], months), "PDC"
        else:
            r = region_of[pdc]
            if r not in region_cache:
                region_cache[r] = _fit_index(sales[sales.region == r], months)
            part, source = region_cache[r], "region"
        parts.append(part.assign(pdc_name=pdc, source=source))
    return pd.concat(parts, ignore_index=True)[INDEX_COLUMNS]


def index_lookup(sales: pd.DataFrame, index: pd.DataFrame) -> pd.Series:
    """Each sale's index level for its PDC and month, aligned to `sales`."""
    key = pd.MultiIndex.from_arrays([sales.pdc_name, pd.to_datetime(sales.sale_month)])
    table = index.set_index(["pdc_name", pd.to_datetime(index.sale_month)]).level
    return pd.Series(table.reindex(key).to_numpy(), index=sales.index, name="index_level")


def target(sales: pd.DataFrame, index: pd.DataFrame) -> pd.Series:
    """The time-adjusted price both models predict: log price minus the sale's index level."""
    return (sales.log_price - index_lookup(sales, index)).rename("y_star")


def crossfit_index(train: pd.DataFrame, test: pd.DataFrame, min_sales: int, k: int = 5, seed: int = 0) -> pd.Series:
    """The valuation index for test sales: split them into k folds at random; each fold's index comes from the
    training sales plus the other folds' test sales, so no sale's own price enters its own index. A sale's fold
    comes from a hash of its identity (property and month, salted by `seed`), so row order doesn't matter.
    Which PDCs get their own index is decided on the training sales alone, as for the training target, so the
    test-year term is on the same scale."""
    key = test.property_id.astype(str) + "|" + pd.to_datetime(test.sale_month).dt.strftime("%Y-%m") + f"|{seed}"
    fold = (pd.util.hash_pandas_object(key, index=False).to_numpy() % np.uint64(k)).astype(int)
    months = _month_range(train, test)
    counts = train.pdc_name.value_counts()
    own = set(counts[counts >= min_sales].index)
    out = pd.Series(np.nan, index=test.index, name="index_level")
    for j in range(k):
        idx = pdc_index(pd.concat([train, test[fold != j]]), min_sales, months, own=own)
        out[test.index[fold == j]] = index_lookup(test[fold == j], idx)
    return out


def forecast_index(index: pd.DataFrame, months: list, rule: str) -> pd.DataFrame:
    """The forecast index for months after the index ends, from what it knew: "level" carries each PDC's last
    level; "drift" adds the mean monthly change of its last 12 months for each month ahead."""
    if rule not in FORECAST_RULES:
        raise ValueError(f"rule must be one of {FORECAST_RULES}")
    months = pd.to_datetime(pd.Index(months))
    parts = []
    for pdc, g in index.sort_values("sale_month").groupby("pdc_name"):
        lv = g.dropna(subset=["level"])
        last_month, last = pd.Timestamp(lv.sale_month.iloc[-1]), float(lv.level.iloc[-1])
        slope = float(np.diff(lv.level.to_numpy()[-13:]).mean()) if rule == "drift" else 0.0
        ahead = (months.year - last_month.year) * 12 + (months.month - last_month.month)
        parts.append(pd.DataFrame({"pdc_name": pdc, "sale_month": months, "level": last + slope * ahead,
                                   "level_se": np.nan, "source": lv.source.iloc[-1]}))
    return pd.concat(parts, ignore_index=True)[INDEX_COLUMNS]


# Model 1: the regression baseline (Phase 7's two stages) ---------------------------------------

@dataclass
class Baseline:
    coef: pd.Series         # house terms
    intercept: float        # the constant the zip effects are centred on
    zip_effect: pd.Series   # by zip: its own effect pulled toward stage 2's prediction
    pdc_effect: pd.Series   # by PDC: sales-weighted mean zip effect (for zips with no components)
    stage2: Stage2Fit
    components: list[str]
    columns: list[str]      # house design columns, in order


def _house_design(sales: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Phase 6's house features on training's columns. Property-type dummies are built against training's
    columns, not from whatever types this frame has, so a frame missing training's base type still lines up."""
    X = _design(sales, "features").drop(columns="const")
    for c in columns:
        if c.startswith("type_"):
            X[c] = (sales.property_type == c[len("type_"):]).astype(float)
    return X.reindex(columns=columns, fill_value=0.0)


def _stage2_prediction(model: Baseline, z: pd.DataFrame) -> pd.Series:
    """Stage 2's fitted zip effect from components and PDC; NaN where a component is missing."""
    c = model.stage2.fit.coef
    pred = c["const"] + sum(c[k] * z[k] for k in model.components)
    for name, b in c.items():
        if name.startswith("pdc_name_"):
            pred = pred + b * (z.pdc_name == name[len("pdc_name_"):]).astype(float)
    return pred


def fit_baseline(train: pd.DataFrame, y_star: pd.Series, zips: pd.DataFrame, components: list[str]) -> Baseline:
    """Stage 1 (house + zip effects) on the time-adjusted price, stage 2 (zip effects on components + PDC), and
    each zip's effect pulled toward stage 2's prediction by weight tau^2 / (tau^2 + se^2) (0 without an SE).
    A zip with an effect but no components is pulled toward its PDC's mean instead."""
    s1 = fit_stage1(train.assign(log_price=y_star), blocks={"house", "location"})
    z = s1.zip_effects.merge(zips, on="zip_code", how="left")
    s2 = fit_stage2(z, components)
    pdc_effect = z.groupby("pdc_name").apply(lambda g: np.average(g.effect, weights=g.n), include_groups=False)
    model = Baseline(s1.coef, s1.effect_centre, pd.Series(dtype=float), pdc_effect, s2, list(components),
                     list(s1.coef.index))
    prior = _stage2_prediction(model, z).fillna(z.pdc_name.map(pdc_effect))
    w = (s2.tau ** 2 / (s2.tau ** 2 + z.se ** 2)).fillna(0.0)
    model.zip_effect = pd.Series((prior + w * (z.effect - prior)).to_numpy(), index=z.zip_code)
    return model


def zip_effect_for(model: Baseline, sales: pd.DataFrame, zips: pd.DataFrame, use_own: bool = True) -> pd.Series:
    """Each sale's zip effect: its zip's own (shrunk) effect; else stage 2's prediction from its components and
    PDC; else its PDC's mean effect; else 0. Aligned to `sales`."""
    keep = ["zip_code", *model.components] + ([] if "pdc_name" in sales else ["pdc_name"])
    z = sales[["zip_code"] + (["pdc_name"] if "pdc_name" in sales else [])].merge(
        zips[keep].drop_duplicates("zip_code"), on="zip_code", how="left")
    out = _stage2_prediction(model, z)
    if use_own:
        out = z.zip_code.map(model.zip_effect).fillna(out)
    out = out.fillna(z.pdc_name.map(model.pdc_effect)).fillna(0.0)
    return pd.Series(out.to_numpy(), index=sales.index, name="zip_effect")


def predict_baseline(model: Baseline, sales: pd.DataFrame, zips: pd.DataFrame) -> pd.Series:
    """The regression's prediction of the time-adjusted price: house part + intercept + zip effect."""
    house = _house_design(sales, model.columns).to_numpy(float) @ model.coef.to_numpy()
    return pd.Series(house + model.intercept, index=sales.index) + zip_effect_for(model, sales, zips)


# Model 2: LightGBM ------------------------------------------------------------------------------

CATEGORICALS = ["pdc_name", "county_fips", "property_type"]
LGBM_NUMERIC = ["log_sqft", "log_lot", "bedrooms", "bathrooms", "age", "latitude", "longitude"]


def lgbm_features(sales: pd.DataFrame, hood: pd.DataFrame, categories: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """LightGBM's inputs: the house, coordinates, PDC / county / property type as categoricals, and the zip's
    neighborhood features (`hood`, indexed by zip_code). `categories` (from training) fixes each categorical's
    levels, so a level training never saw becomes missing rather than a new code."""
    X = sales[LGBM_NUMERIC].astype(float).copy()
    categories = dict(categories or {})
    for c in CATEGORICALS:
        levels = categories.setdefault(c, sorted(sales[c].dropna().unique()))
        X[c] = pd.Categorical(sales[c].where(sales[c].isin(levels)), categories=levels)
    X = pd.concat([X, hood.reindex(sales.zip_code).set_axis(sales.index)], axis=1)
    return X, categories


def fit_lgbm(X: pd.DataFrame, y: pd.Series, params: dict, X_val: pd.DataFrame | None = None,
             y_val: pd.Series | None = None, num_boost_round: int = 5000, early_stopping: int = 100):
    """A LightGBM regression; with validation data it stops when the validation error hasn't improved for
    `early_stopping` rounds and keeps the best iteration."""
    import lightgbm as lgb

    # deterministic: the same data gives the same model on every run (multithreaded histograms otherwise sum
    # floats in varying order)
    params = {"objective": "regression", "verbose": -1, "seed": 0, "deterministic": True, "force_row_wise": True,
              **params}
    train = lgb.Dataset(X, y, categorical_feature="auto")
    if X_val is None:
        return lgb.train(params, train, num_boost_round)
    val = lgb.Dataset(X_val, y_val, reference=train, categorical_feature="auto")
    return lgb.train(params, train, num_boost_round, valid_sets=[val],
                     callbacks=[lgb.early_stopping(early_stopping, verbose=False)])


# Scoring ----------------------------------------------------------------------------------------

def metrics(y: pd.Series, yhat: pd.Series) -> dict:
    """RMSE of log price, and the median absolute % error of the price, |exp(yhat - y) - 1|."""
    r = np.asarray(yhat, float) - np.asarray(y, float)
    return {"rmse": float(np.sqrt(np.mean(r ** 2))), "mdape": float(np.median(np.abs(np.expm1(r)))), "n": int(len(r))}


def paired_bootstrap(y, a, b, clusters, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Intervals for two models' metrics on the same sales and for their difference (b minus a), resampling
    whole clusters (zips) with replacement, since sales in a zip share errors."""
    y, a, b = (np.asarray(v, float) for v in (y, a, b))
    codes, _ = pd.factorize(np.asarray(clusters))
    members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]

    def stats(rows: np.ndarray) -> dict:
        ma, mb = metrics(y[rows], a[rows]), metrics(y[rows], b[rows])
        return {"rmse_a": ma["rmse"], "rmse_b": mb["rmse"], "rmse_diff": mb["rmse"] - ma["rmse"],
                "rmse_ratio": mb["rmse"] / ma["rmse"], "mdape_a": ma["mdape"], "mdape_b": mb["mdape"],
                "mdape_diff": mb["mdape"] - ma["mdape"]}

    rng = np.random.default_rng(seed)
    draws = pd.DataFrame([stats(np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]))
                          for _ in range(n_boot)])
    return pd.DataFrame({"estimate": pd.Series(stats(np.arange(len(y)))), "lo": draws.quantile(0.025),
                         "hi": draws.quantile(0.975)})


BAND_LABELS = ["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]


def price_bands(train_log_price: pd.Series, log_price: pd.Series) -> pd.Categorical:
    """Price quintiles with edges from the training years, so the bands are fixed before testing."""
    edges = np.quantile(np.asarray(train_log_price, float), [0.2, 0.4, 0.6, 0.8])
    return pd.cut(np.asarray(log_price, float), [-np.inf, *edges, np.inf], labels=BAND_LABELS)



# Exports for the interactive page ---------------------------------------------------------------

# Personal data the cleaning layer scrubs (owner names and mailing addresses, agent / office / builder details).
# Addresses and coordinates of the homes themselves aren't personal data here.
PII_COLUMNS = frozenset({"owner_names", "owner_name", "mailing_address", "owner_mailing_address", "listing_agent",
                         "listing_office", "agent_name", "agent_email", "agent_phone", "office_name", "builder_name",
                         "mls_number", "email", "phone"})
MIN_CELL = 10  # fewer test sales than this: the cell is kept but flagged, since its errors are noisy


def check_no_pii(df: pd.DataFrame) -> None:
    """Raises ValueError naming any column that would carry personal data."""
    bad = [c for c in df.columns if str(c).lower() in PII_COLUMNS]
    if bad:
        raise ValueError(f"personal data columns in an export: {bad}")


def aggregate_errors(pred: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Errors per group: n, mean residual (predicted - actual, log), RMSE, median absolute % error, and low_n
    (fewer than MIN_CELL sales)."""
    r = pred.predicted - pred.actual
    keys = [pred[c] for c in by]
    g = r.groupby(keys, observed=True)
    out = pd.DataFrame({"n": g.size(), "mean_residual": g.mean(),
                        "rmse": np.sqrt((r ** 2).groupby(keys, observed=True).mean()),
                        "mdape": np.abs(np.expm1(r)).groupby(keys, observed=True).median()}).reset_index()
    return out.assign(low_n=out.n < MIN_CELL)


def shap_by_area(shap_values: pd.DataFrame, area: pd.Series) -> pd.DataFrame:
    """Mean SHAP value and mean |SHAP| of each feature per area, long format."""
    a = np.asarray(area)
    long = shap_values.set_axis(range(len(shap_values))).assign(area=a).melt("area", var_name="feature", value_name="v")
    g = long.groupby(["feature", "area"]).v
    out = pd.DataFrame({"mean_shap": g.mean(), "mean_abs_shap": long.v.abs().groupby(
        [long.feature, long.area]).mean(), "n": g.size()}).reset_index()
    return out.assign(low_n=out.n < MIN_CELL)


def shap_curves(feature_values: pd.DataFrame, shap_values: pd.DataFrame, group: pd.Series,
                n_bins: int = 20) -> pd.DataFrame:
    """Binned dependence curves: for each feature and group, the mean SHAP value in each quantile bin of the
    feature (bins from the feature's quantiles over all rows), with the bin's midpoint and count."""
    g = np.asarray(group)
    rows = []
    for f in shap_values.columns:
        x = feature_values[f].to_numpy(float)
        edges = np.unique(np.nanquantile(x, np.linspace(0, 1, n_bins + 1)))
        b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
        d = pd.DataFrame({"group": g, "bin": b, "x": x, "s": shap_values[f].to_numpy(float)}).dropna()
        agg = d.groupby(["group", "bin"]).agg(bin_mid=("x", "median"), mean_shap=("s", "mean"), n=("s", "size"))
        rows.append(agg.reset_index().assign(feature=f))
    out = pd.concat(rows, ignore_index=True)[["feature", "group", "bin", "bin_mid", "mean_shap", "n"]]
    return out.assign(low_n=out.n < MIN_CELL)


def write_export(df: pd.DataFrame, name: str, folder: Path) -> Path:
    """Write one export table as Parquet, after checking it carries no personal data."""
    check_no_pii(df)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def lgbm_contributions(booster, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values (TreeSHAP, computed inside LightGBM) for each row: one column per input plus "base", the
    average prediction; each row adds up to its prediction."""
    contrib = booster.predict(X, pred_contrib=True)
    return pd.DataFrame(contrib, columns=[*X.columns, "base"], index=X.index)
