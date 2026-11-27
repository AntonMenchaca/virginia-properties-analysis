// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { CountyPanel as CountyPanelData } from "../data/types";
import { CountyPanel } from "./CountyPanel";

afterEach(cleanup);

const lynchburg: CountyPanelData = {
  name: "Lynchburg city", pdc: "Central Virginia Planning District Commission", region: "Central", n: 3891,
  growth: { value: 0.49662, lo: 0.46592, hi: 0.52795, weight: 0.85753, source: "mostly own", own: 0.49772, own_se: 0.01673 },
  typical_price_2020: 178000, typical_price_2024: 265000,
  model_error: { lgbm: 0.11559, regression: 0.13187, statewide_lgbm: 0.08114, statewide_regression: 0.11089, n: 922, low_n: false },
  drivers: [
    { feature: "County", mean_shap: -0.355, mean_abs_shap: 0.355 },
    { feature: "Size (log sqft)", mean_shap: -0.122, mean_abs_shap: 0.187 },
  ],
  traits: { detached_owned: -1.6, affluence: 0.02, newer_long_commute: -0.5 },
  index: { source: "PDC", months: ["2020-01", "2020-02"], level: [0, 0.01], valuation_months: ["2024-01"], valuation_2024: [0.3] },
};

const dickenson: CountyPanelData = {
  ...lynchburg, name: "Dickenson County", pdc: "Cumberland Plateau Planning District Commission", n: 29,
  growth: { value: 0.36799, lo: 0.25468, hi: 0.49155, weight: 0, source: "no estimate", own: null, own_se: null },
  typical_price_2024: null,
  model_error: { lgbm: 0.85, regression: 0.8, statewide_lgbm: 0.081, statewide_regression: 0.111, n: 2, low_n: true },
};

describe("CountyPanel", () => {
  it("CountyPanel shows interval and source band", () => {
    render(<CountyPanel county={lynchburg} population="Single Family" onShowSales={() => {}} />);
    expect(screen.getByRole("heading", { name: "Lynchburg city" })).toBeTruthy();
    expect(screen.getByText("49.7%")).toBeTruthy();
    expect(screen.getByText("(46.6–52.8%)")).toBeTruthy();
    expect(screen.getByText(/mostly its own estimate \(weight 0\.86\)/)).toBeTruthy();
    expect(screen.getByText("$265k")).toBeTruthy();
    expect(screen.getByText(/statewide 8\.1%/)).toBeTruthy();
    expect(screen.getByText("County")).toBeTruthy();
  });

  it("CountyPanel shows PDC figure when county has no estimate", () => {
    render(<CountyPanel county={dickenson} population="Single Family" onShowSales={() => {}} />);
    expect(screen.getByText(/no estimate of its own/i)).toBeTruthy();
    expect(screen.getByText("36.8%")).toBeTruthy();
    expect(screen.getByText(/Cumberland Plateau Planning District Commission's figure/)).toBeTruthy();
    expect(screen.getByText(/too few sales/i)).toBeTruthy();   // the low-n model error is flagged
    expect(screen.queryByText(/NaN|null|undefined/)).toBeNull();
  });
});
