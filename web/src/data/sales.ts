import type { SaleColumn, SalesColumns, SalesManifest } from "./types";

/** Views over sales.bin: little-endian float32 columns stored one after another. The views share the
 * buffer (no copy), which assumes a little-endian machine, as every browser platform is. */
export function decodeSales(buf: ArrayBuffer, manifest: SalesManifest): SalesColumns {
  const { n, columns } = manifest;
  const expected = n * columns.length * 4;
  if (buf.byteLength !== expected) {
    throw new Error(`sales.bin size ${buf.byteLength} bytes, manifest expects ${expected}`);
  }
  const out: Partial<SalesColumns> = {};
  columns.forEach((name: SaleColumn, c) => {
    out[name] = new Float32Array(buf, c * n * 4, n);
  });
  return out as SalesColumns;
}

/** Where a sale's waterfall starts: the prediction minus its steps, so the steps land on the prediction. */
export function waterfallStart(prediction: number, steps: { dollars: number }[]): number {
  return steps.reduce((p, s) => p - s.dollars, prediction);
}
