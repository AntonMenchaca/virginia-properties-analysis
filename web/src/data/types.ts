import type { FeatureCollection, Geometry } from "geojson";

// Shapes of the files src/build/export_web.py writes to public/data/.

export const POPULATIONS = ["Single Family", "All types"] as const;
export type Population = (typeof POPULATIONS)[number];

export const SALE_COLUMNS = [
  "lon", "lat", "actual_price", "pred_lgbm_valuation", "pred_lgbm_forecast",
  "pred_regression_valuation", "pred_regression_forecast", "county_index", "population_index",
] as const;
export type SaleColumn = (typeof SALE_COLUMNS)[number];

export interface SalesManifest {
  n: number;
  dtype: "float32";
  byte_order: "little";
  columns: SaleColumn[];
  counties: string[];
  populations: string[];
}

/** One Float32Array per column; a sale is identified by its row. */
export type SalesColumns = Record<SaleColumn, Float32Array>;

export interface Sales {
  manifest: SalesManifest;
  columns: SalesColumns;
}

export type GrowthSource = "mostly own" | "blend" | "mostly PDC" | "no estimate";

export interface CountyPanel {
  name: string;
  pdc: string;
  region: string;
  n: number;
  growth: {
    value: number | null;
    lo: number | null;
    hi: number | null;
    weight: number | null;
    source: GrowthSource;
    own: number | null;
    own_se: number | null;
  };
  typical_price_2020: number | null;
  typical_price_2024: number | null;
  model_error: {
    lgbm: number | null;
    regression: number | null;
    statewide_lgbm: number | null;
    statewide_regression: number | null;
    n: number;
    low_n: boolean;
  } | null;
  drivers: { feature: string; mean_shap: number; mean_abs_shap: number }[];
  traits: Traits | null;
  index: {
    /** whose monthly index: the PDC's own, or its region's (PDCs with few sales) */
    source: "PDC" | "region";
    months: string[];
    level: number[];
    valuation_months: string[];
    valuation_2024: number[];
  } | null;
}

export interface Traits {
  detached_owned: number | null;
  affluence: number | null;
  newer_long_commute: number | null;
}

export interface ZipValue extends Traits {
  error_lgbm: number | null;
  error_regression: number | null;
  n: number | null;
  low_n: boolean | null;
}

export type ByPopulation<T> = Record<Population, Record<string, T>>;

export interface Charts {
  split: { population: Population; piece: string; share: number }[];
  comparison: {
    population: Population;
    framing: "valuation" | "forecast";
    model: "LightGBM" | "regression";
    rmse: number; rmse_lo: number; rmse_hi: number;
    mdape: number; mdape_lo: number; mdape_hi: number;
  }[];
  curves: {
    population: Population; feature: string; region: string; x: number; shap: number; n: number; low_n: boolean;
  }[];
}

export type Boundaries = FeatureCollection<Geometry, { id: string }>;

export interface AppData {
  counties: Boundaries;
  zips: Boundaries;
  countyPanels: ByPopulation<CountyPanel>;
  zipValues: ByPopulation<ZipValue>;
  charts: Charts;
  sales: Sales;
}

/** sale_detail/<fips>.json as written: columnar, houses stored once. */
export interface SaleDetailFile {
  features: string[];
  types: string[];
  houses: {
    address: string[];
    type: number[];
    sqft: (number | null)[];
    beds: (number | null)[];
    baths: (number | null)[];
    year_built: (number | null)[];
  };
  sales: {
    row: number[];
    house: number[];
    month: number[];
    /** [feature position, hundreds of dollars]; a negative position -N means "N smaller". */
    waterfall: [number, number][][];
  };
}

export interface WaterfallStep {
  label: string;
  dollars: number;
}

/** One clicked sale's details. Prices and predictions come from sales.bin by `row`. */
export interface SaleDetail {
  row: number;
  address: string;
  propertyType: string;
  sqft: number | null;
  beds: number | null;
  baths: number | null;
  yearBuilt: number | null;
  saleMonth: string;
  waterfall: WaterfallStep[];
}
