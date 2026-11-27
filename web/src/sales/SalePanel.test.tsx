// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { SaleDetail } from "../data/types";
import { SalePanel } from "./SalePanel";
import { fixtureSales } from "./fixtures";
import { saleSummary } from "./summary";
import { Waterfall } from "./Waterfall";

afterEach(cleanup);

const detail: SaleDetail = {
  row: 0, address: "1234 Example Rd, Fairfax, VA 22030", propertyType: "Single Family", sqft: 2150, beds: 4,
  baths: 3, yearBuilt: 1987, saleMonth: "2024-06",
  waterfall: [
    { label: "County", dollars: 190000 }, { label: "Size (log sqft)", dollars: 70000 },
    { label: "Age", dollars: -12000 }, { label: "6 smaller", dollars: 35000 },
  ],
};

describe("SalePanel", () => {
  it("shows the sale, both models and the waterfall", () => {
    render(<SalePanel sale={saleSummary(fixtureSales(), 0)} framing="valuation" countyName="Fairfax County" detail={detail} />);
    expect(screen.getByRole("heading", { name: "1234 Example Rd, Fairfax, VA 22030" })).toBeTruthy();
    expect(screen.getByText(/2,150 sqft · 4 bd \/ 3 ba · built 1987 · sold Jun 2024/)).toBeTruthy();
    expect(screen.getByText("$712k")).toBeTruthy();
    expect(screen.getByText("$688k")).toBeTruthy();
    expect(screen.getByText("(−3.4%)")).toBeTruthy();
    expect(screen.getByText("County: Fairfax County")).toBeTruthy();
  });

  it("SalePanel handles detail fetch failure", () => {
    render(<SalePanel sale={saleSummary(fixtureSales(), 0)} framing="forecast" countyName="Fairfax County" error="HTTP 404" />);
    expect(screen.getByText("$712k")).toBeTruthy();            // the summary still shows
    expect(screen.getByText("$680k")).toBeTruthy();            // forecast framing
    expect(screen.getByText(/details unavailable/i)).toBeTruthy();
  });

  it("shows a loading state while the detail is on its way", () => {
    render(<SalePanel sale={saleSummary(fixtureSales(), 0)} framing="valuation" countyName="Fairfax County" />);
    expect(screen.getByText(/loading details/i)).toBeTruthy();
  });
});

describe("Waterfall", () => {
  it("Waterfall steps sum to the predicted price", () => {
    render(<Waterfall prediction={688000} steps={detail.waterfall} countyName="Fairfax County" saleMonth="2024-06" />);
    // start = 688,000 − (190,000 + 70,000 − 12,000 + 35,000) = 405,000
    expect(screen.getByText("$405k")).toBeTruthy();
    expect(screen.getByText("= $688k")).toBeTruthy();
    expect(screen.getByText("+$190k")).toBeTruthy();
    expect(screen.getByText("−$12k")).toBeTruthy();
  });
});
