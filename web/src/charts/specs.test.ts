import { describe, expect, it } from "vitest";
import type { Charts } from "../data/types";
import { comparisonSpec, curvesSpec, splitSpec } from "./specs";

const charts: Charts = {
  split: [
    { population: "Single Family", piece: "House", share: 39.4 },
    { population: "Single Family", piece: "Location: neighborhood traits", share: 20.4 },
    { population: "Single Family", piece: "Location: PDC", share: 23.1 },
    { population: "Single Family", piece: "Location: local", share: 5.4 },
    { population: "Single Family", piece: "Sale month", share: 3.3 },
    { population: "Single Family", piece: "Not explained", share: 8.4 },
    { population: "All types", piece: "House", share: 50 },
    { population: "All types", piece: "Not explained", share: 50 },
  ],
  comparison: (["Single Family", "All types"] as const).flatMap((population) =>
    (["valuation", "forecast"] as const).flatMap((framing) =>
      (["regression", "LightGBM"] as const).map((model) => ({
        population, framing, model, rmse: 0.28, rmse_lo: 0.26, rmse_hi: 0.3, mdape: 0.11, mdape_lo: 0.1, mdape_hi: 0.12,
      })))),
  curves: [
    { population: "Single Family", feature: "Size (log sqft)", region: "Central", x: 7.0, shap: -0.2, n: 200, low_n: false },
    { population: "Single Family", feature: "Size (log sqft)", region: "Southwest", x: 7.0, shap: -0.3, n: 4, low_n: true },
    { population: "Single Family", feature: "Age", region: "Central", x: 10, shap: 0.1, n: 200, low_n: false },
    { population: "All types", feature: "Size (log sqft)", region: "Central", x: 7.0, shap: -0.1, n: 200, low_n: false },
  ],
};

type Rows = { values: Record<string, unknown>[] };
const rows = (spec: object) => ((spec as { data: Rows }).data.values);

describe("chart specs", () => {
  it("splitSpec shares sum to 100", () => {
    const values = rows(splitSpec(charts, "Single Family"));
    expect(values).toHaveLength(6);
    expect(values.reduce((s, r) => s + (r.share as number), 0)).toBeCloseTo(100, 6);
  });

  it("comparisonSpec filters to the chosen framing", () => {
    const values = rows(comparisonSpec(charts, "forecast"));
    expect(values).toHaveLength(4);
    expect(values.every((r) => r.framing === "forecast")).toBe(true);
  });

  it("curvesSpec keeps one feature and population, drops low-n bins, and shows % effects", () => {
    const spec = curvesSpec(charts, "Size (log sqft)", ["Central"], "Single Family");
    const values = rows(spec);
    expect(values).toHaveLength(1);
    expect(values[0].effect).toBeCloseTo(Math.expm1(-0.2), 10);
    expect(values[0].value).toBeCloseTo(Math.exp(7.0), 6);   // back from log sqft
  });

  it("no chart uses a second y scale", () => {
    for (const spec of [splitSpec(charts, "All types"), comparisonSpec(charts, "valuation"),
      curvesSpec(charts, "Age", ["Central"], "Single Family")]) {
      expect(JSON.stringify(spec)).not.toContain("independent");
    }
  });
});
