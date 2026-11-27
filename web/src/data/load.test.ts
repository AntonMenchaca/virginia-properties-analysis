import { afterEach, describe, expect, it, vi } from "vitest";
import { loadSaleDetail } from "./load";

const file = {
  features: ["Size (log sqft)", "County"],
  types: ["Condo", "Single Family"],
  houses: {
    address: ["1 Example Rd, Town, VA 20000"], type: [1], sqft: [2150], beds: [4], baths: [2.5], year_built: [1987],
  },
  sales: { row: [7, 9], house: [0, 0], month: [6, 11], waterfall: [[[1, 1747], [0, -851]], [[0, 120], [-3, -5]]] },
};

afterEach(() => vi.unstubAllGlobals());

describe("loadSaleDetail", () => {
  it("loadSaleDetail fetches once per county", async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify(file)));
    vi.stubGlobal("fetch", fetchMock);
    const a = await loadSaleDetail("/t1", "51001");
    const b = await loadSaleDetail("/t1", "51001");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith("/t1/sale_detail/51001.json");
    expect(b).toBe(a);
  });

  it("expands the columnar file into one record per sale", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(file))));
    const [first, second] = await loadSaleDetail("/t2", "51001");
    expect(first).toEqual({
      row: 7, address: "1 Example Rd, Town, VA 20000", propertyType: "Single Family", sqft: 2150, beds: 4,
      baths: 2.5, yearBuilt: 1987, saleMonth: "2024-06",
      waterfall: [{ label: "County", dollars: 174700 }, { label: "Size (log sqft)", dollars: -85100 }],
    });
    expect(second.waterfall[1]).toEqual({ label: "3 smaller", dollars: -500 });
  });

  it("forgets a failed fetch so it can be retried", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("nope", { status: 404 })));
    await expect(loadSaleDetail("/t3", "51001")).rejects.toThrow(/404/);
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(file))));
    await expect(loadSaleDetail("/t3", "51001")).resolves.toHaveLength(2);
  });
});
