import type { LegendProps } from "../components/Legend";
import type { Measure } from "../state/url";

// Map colour scales: the same ramps and ranges as the analysis notebooks' maps, so the page and the slides agree.

/** Sequential blues (magnitude). */
export const BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"];
/** Sequential oranges, for model error, so it never reads as the blue growth or price scales. */
export const ORANGES = ["#fbe0d3", "#f6bfa5", "#f19a74", "#eb6834", "#c9501f", "#9e3d16", "#6f2a0e"];
/** Diverging orange – gray – blue, for trait scores (SD units). */
export const DIVERGING = ["#eb6834", "#f4b896", "#eceae4", "#9ec5f4", "#2a78d6"];
/** No value for this measure: neutral, never a colour that reads as zero. */
export const NO_DATA_GRAY = "#c3c2b7";

export const GROWTH_RANGE: [number, number] = [0.25, 0.6];
export const PRICE_RANGE: [number, number] = [100_000, 900_000];
export const ERROR_RANGE: [number, number] = [0.05, 0.3];
export const TRAIT_LIMIT = 2.5;

function hexToRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function rgbToHex([r, g, b]: number[]): string {
  return `#${[r, g, b].map((v) => Math.round(Math.min(255, Math.max(0, v))).toString(16).padStart(2, "0")).join("")}`;
}

/** The ramp's colour at t in [0, 1] (clamped), linear between its stops. */
export function ramp(stops: string[], t: number): string {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.floor(x);
  if (i >= stops.length - 1) return stops[stops.length - 1];
  const f = x - i;
  if (f === 0) return stops[i];
  const a = hexToRgb(stops[i]);
  const b = hexToRgb(stops[i + 1]);
  return rgbToHex(a.map((v, k) => v + (b[k] - v) * f));
}

function position(measure: Measure, value: number): number {
  switch (measure) {
    case "growth":
      return (value - GROWTH_RANGE[0]) / (GROWTH_RANGE[1] - GROWTH_RANGE[0]);
    case "price":
      return Math.log(value / PRICE_RANGE[0]) / Math.log(PRICE_RANGE[1] / PRICE_RANGE[0]);
    case "error":
      return (value - ERROR_RANGE[0]) / (ERROR_RANGE[1] - ERROR_RANGE[0]);
    default:
      return (value + TRAIT_LIMIT) / (2 * TRAIT_LIMIT);
  }
}

export function stopsFor(measure: Measure): string[] {
  if (measure === "error") return ORANGES;
  if (measure.startsWith("trait:")) return DIVERGING;
  return BLUES;
}

export function colorFor(measure: Measure, value: number | null): string {
  if (value === null || !Number.isFinite(value) || (measure === "price" && value <= 0)) return NO_DATA_GRAY;
  return ramp(stopsFor(measure), position(measure, value));
}

/** A colour grayed and pulled partway toward the surface: still ordered by value, but it recedes. Gray rather
 * than a lighter shade, so it doesn't read as a lower value. Used for counties shown with their PDC's figure. */
export function muted(hex: string, surface: string): string {
  const [r, g, b] = hexToRgb(hex).map((v) => v / 255);
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  // desaturate in HSV: keep value (max), cut saturation to a quarter
  const s = max === 0 ? 0 : ((max - min) / max) * 0.25;
  const grayed = [r, g, b].map((c) => (max === min ? c : max - ((max - c) / (max - min)) * s * max));
  const bg = hexToRgb(surface).map((v) => v / 255);
  return rgbToHex(grayed.map((c, k) => (0.6 * c + 0.4 * bg[k]) * 255));
}

const pct = (x: number) => `${Math.round(x * 100)}%`;

export function legendFor(measure: Measure): LegendProps {
  const stops = stopsFor(measure);
  switch (measure) {
    case "growth":
      return {
        title: "Price growth 2020–24", stops, ticks: [`≤${pct(GROWTH_RANGE[0])}`, "40%", `≥${pct(GROWTH_RANGE[1])}`],
        note: "Grayed: mostly its PDC's figure (too few sales of its own)",
      };
    case "price":
      return { title: "Typical price 2024 (median sale)", stops, ticks: ["≤$100k", "$300k", "≥$900k"] };
    case "error":
      return {
        title: "LightGBM error (median, valuation)", stops,
        ticks: [`≤${pct(ERROR_RANGE[0])}`, `${pct((ERROR_RANGE[0] + ERROR_RANGE[1]) / 2)}`, `≥${pct(ERROR_RANGE[1])}`],
        note: "Zoom in for zips",
      };
    default:
      return {
        title: "Neighborhood trait score (SD from the state average)", stops,
        ticks: [`≤−${TRAIT_LIMIT}`, "0", `≥+${TRAIT_LIMIT}`], note: "Zoom in for zips",
      };
  }
}
