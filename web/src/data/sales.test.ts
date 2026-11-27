import { describe, expect, it } from "vitest";
import { decodeSales } from "./sales";
import type { SalesManifest } from "./types";
import { SALE_COLUMNS } from "./types";

function manifest(n: number): SalesManifest {
  return {
    n, dtype: "float32", byte_order: "little", columns: [...SALE_COLUMNS],
    counties: ["51001", "51003"], populations: ["All types", "Single Family"],
  };
}

// columns packed one after another, as export_web writes them
function pack(cols: number[][]): ArrayBuffer {
  const n = cols[0].length;
  const view = new DataView(new ArrayBuffer(cols.length * n * 4));
  cols.forEach((col, c) => col.forEach((v, i) => view.setFloat32((c * n + i) * 4, v, true)));
  return view.buffer;
}

describe("decodeSales", () => {
  it("decodeSales round-trips a packed buffer", () => {
    const cols = SALE_COLUMNS.map((_, c) => [c * 10 + 0.5, c * 10 + 1.5, c * 10 + 2.5]);
    cols[0] = [-77.41369, -76.34848, -81.26985];
    const out = decodeSales(pack(cols), manifest(3));
    expect(Array.from(out.lon)).toEqual(cols[0].map(Math.fround));
    expect(Array.from(out.pred_regression_forecast)).toEqual([60.5, 61.5, 62.5]);
    expect(out.population_index).toHaveLength(3);
  });

  it("decodeSales rejects a wrong-size buffer", () => {
    expect(() => decodeSales(new ArrayBuffer(4 * 9 * 3 - 4), manifest(3))).toThrow(/size/);
  });
});
