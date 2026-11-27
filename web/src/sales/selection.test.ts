import { describe, expect, it } from "vitest";
import { fixtureSales } from "./fixtures";
import { saleSummary } from "./summary";
import { nextSelection } from "./selection";

describe("nextSelection", () => {
  it("selection clears when population changes", () => {
    const sales = fixtureSales();
    expect(nextSelection("1", "All types", sales)).toBeUndefined();     // row 1 is Single Family
    expect(nextSelection("0", "All types", sales)).toBe("0");
    expect(nextSelection("1", "Single Family", sales)).toBe("1");
  });

  it("clears a row that doesn't exist (a stale link)", () => {
    expect(nextSelection("3", "All types", fixtureSales())).toBeUndefined();
    expect(nextSelection(undefined, "All types", fixtureSales())).toBeUndefined();
  });
});

describe("saleSummary", () => {
  it("reads one sale's row", () => {
    const s = saleSummary(fixtureSales(), 0);
    expect(s).toMatchObject({ row: 0, fips: "51059", population: "All types", actual: 712000 });
    expect(s.pred.lgbm.valuation).toBe(688000);
    expect(s.pred.regression.forecast).toBe(640000);
  });
});
