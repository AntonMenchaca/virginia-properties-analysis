// Test-only: a made-up three-sale dataset.
import type { Sales, SalesManifest } from "../data/types";
import { SALE_COLUMNS } from "../data/types";

// three sales: rows 0 and 2 are All types, row 1 is Single Family
export function fixtureSales(): Sales {
  const manifest: SalesManifest = {
    n: 3, dtype: "float32", byte_order: "little", columns: [...SALE_COLUMNS],
    counties: ["51001", "51059"], populations: ["All types", "Single Family"],
  };
  const col = (v: number[]) => new Float32Array(v);
  return {
    manifest,
    columns: {
      lon: col([-77.3, -77.2, -76.3]), lat: col([38.8, 38.9, 37.0]),
      actual_price: col([712000, 450000, 300000]),
      pred_lgbm_valuation: col([688000, 470000, 280000]), pred_lgbm_forecast: col([680000, 460000, 290000]),
      pred_regression_valuation: col([651000, 430000, 310000]), pred_regression_forecast: col([640000, 425000, 305000]),
      county_index: col([1, 1, 0]), population_index: col([0, 1, 0]),
    },
  };
}
