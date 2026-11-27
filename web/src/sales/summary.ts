import type { Population, Sales } from "../data/types";

export type Model = "lgbm" | "regression";
export type Framing = "valuation" | "forecast";

/** What sales.bin knows about one sale (always available, unlike the per-county detail). */
export interface SaleSummary {
  row: number;
  fips: string;
  population: Population;
  lon: number;
  lat: number;
  actual: number;
  pred: Record<Model, Record<Framing, number>>;
}

export function saleSummary(sales: Sales, row: number): SaleSummary {
  const c = sales.columns;
  return {
    row,
    fips: sales.manifest.counties[c.county_index[row]],
    population: sales.manifest.populations[c.population_index[row]] as Population,
    lon: c.lon[row],
    lat: c.lat[row],
    actual: c.actual_price[row],
    pred: {
      lgbm: { valuation: c.pred_lgbm_valuation[row], forecast: c.pred_lgbm_forecast[row] },
      regression: { valuation: c.pred_regression_valuation[row], forecast: c.pred_regression_forecast[row] },
    },
  };
}
