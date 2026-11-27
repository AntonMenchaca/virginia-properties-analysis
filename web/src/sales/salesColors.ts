import type { LegendProps } from "../components/Legend";
import { BLUES, DIVERGING, PRICE_RANGE, ramp } from "../county/colors";
import type { ColorBy } from "../state/url";

/** Error colours span a model miss of ±0.5 log points (about −39% to +65% of the sale price). */
export const ERROR_LIMIT = 0.5;

/** A 256-step lookup table of a ramp, as RGB bytes, so 157k dots colour without string work. */
function lut(stops: string[]): Uint8Array {
  const out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const hex = ramp(stops, i / 255);
    const n = parseInt(hex.slice(1), 16);
    out.set([(n >> 16) & 255, (n >> 8) & 255, n & 255], i * 3);
  }
  return out;
}

const PRICE_LUT = lut(BLUES);
const ERROR_LUT = lut(DIVERGING);

/** Position on the colour scale, 0–1: price on a log scale; error = log(predicted / sold), centred on 0. */
export function salePosition(colorBy: ColorBy, actual: number, predicted: number): number {
  const t = colorBy === "price"
    ? Math.log(actual / PRICE_RANGE[0]) / Math.log(PRICE_RANGE[1] / PRICE_RANGE[0])
    : (Math.log(predicted / actual) + ERROR_LIMIT) / (2 * ERROR_LIMIT);
  return Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0.5));
}

/** RGBA bytes for each listed row. */
export function saleFillColors(rows: Uint32Array, actual: Float32Array, predicted: Float32Array,
                               colorBy: ColorBy): Uint8Array {
  const table = colorBy === "price" ? PRICE_LUT : ERROR_LUT;
  const out = new Uint8Array(rows.length * 4);
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const k = Math.round(salePosition(colorBy, actual[r], predicted[r]) * 255) * 3;
    out[i * 4] = table[k];
    out[i * 4 + 1] = table[k + 1];
    out[i * 4 + 2] = table[k + 2];
    out[i * 4 + 3] = 230;
  }
  return out;
}

export function salesLegend(colorBy: ColorBy, modelLabel: string, framing: string): LegendProps {
  if (colorBy === "price") {
    return { title: "Sale price 2024", stops: BLUES, ticks: ["≤$100k", "$300k", "≥$900k"] };
  }
  const lo = Math.round(Math.expm1(-ERROR_LIMIT) * 100);
  const hi = Math.round(Math.expm1(ERROR_LIMIT) * 100);
  return {
    title: `${modelLabel} vs the sale price (${framing})`, stops: DIVERGING,
    ticks: [`≤−${Math.abs(lo)}%`, "0", `≥+${hi}%`], note: "Orange: model too low · blue: model too high",
  };
}
