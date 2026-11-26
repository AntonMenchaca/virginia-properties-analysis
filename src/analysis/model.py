"""The price model, for Phase 8 (notebooks/08_price_model.ipynb).

Both models predict a time-adjusted price: log price minus a monthly market index for the sale's PDC. That way
neither has to extrapolate time to a year it never saw, and the two framings differ by one term, the market level
added back for the test year:
- valuation: the level is known at the sale month (cross-fitted from other test-year sales, never the sale's own);
- forecast: only what was known at the end of the training years (the last level, or its recent drift).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analysis.drivers import Stage2Fit, fit_stage1, fit_stage2, local_level_smooth
from src.analysis.prices import _design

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


def pdc_index(sales: pd.DataFrame, min_sales: int, months: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """A smoothed monthly market index for each PDC, relative to its first month. A PDC with fewer than `min_sales`
    sales takes its region's index (fitted on all the region's sales) and is labelled "region"."""
    months = _month_range(sales) if months is None else months
    counts = sales.pdc_name.value_counts()
    region_of = sales.groupby("pdc_name").region.first()
    region_cache: dict[str, pd.DataFrame] = {}
    parts = []
    for pdc in sorted(counts.index):
        if counts[pdc] >= min_sales:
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
    training sales plus the other folds' test sales, so no sale's own price enters its own index."""
    fold = np.random.default_rng(seed).permutation(len(test)) % k
    months = _month_range(train, test)
    out = pd.Series(np.nan, index=test.index, name="index_level")
    for j in range(k):
        idx = pdc_index(pd.concat([train, test[fold != j]]), min_sales, months)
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
