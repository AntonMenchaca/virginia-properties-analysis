import type { CountyPanel, Traits, ZipValue } from "../data/types";
import { dollars, pct, pctRange, signedScore } from "../format";
import type { Measure } from "../state/url";

/** Zoom from which traits and model error switch from counties to zips. */
export const ZIP_ZOOM = 8.5;

export function isZipMeasure(measure: Measure): boolean {
  return measure === "error" || measure.startsWith("trait:");
}

function traitKey(measure: Measure): keyof Traits {
  return measure.slice("trait:".length) as keyof Traits;
}

export function countyValue(panel: CountyPanel | undefined, measure: Measure): number | null {
  if (!panel) return null;
  switch (measure) {
    case "growth":
      return panel.growth.value;
    case "price":
      return panel.typical_price_2024;
    case "error":
      return panel.model_error?.lgbm ?? null;
    default:
      return panel.traits?.[traitKey(measure)] ?? null;
  }
}

export function zipValue(zip: ZipValue | undefined, measure: Measure): number | null {
  if (!zip) return null;
  if (measure === "error") return zip.error_lgbm;
  if (measure.startsWith("trait:")) return zip[traitKey(measure)];
  return null;
}

/** Growth shown with mostly its PDC's figure: drawn grayed, as on the analysis maps. */
export function isPdcDriven(panel: CountyPanel | undefined): boolean {
  return panel?.growth.source === "mostly PDC" || panel?.growth.source === "no estimate";
}

/** The tooltip's value line for a county. */
export function countyTooltip(panel: CountyPanel | undefined, measure: Measure): string {
  const v = countyValue(panel, measure);
  if (!panel || v === null) return "no data";
  switch (measure) {
    case "growth": {
      const g = panel.growth;
      const range = g.lo !== null && g.hi !== null ? ` ${pctRange(g.lo, g.hi)}` : "";
      const src = g.source === "no estimate" ? "its PDC's figure" : g.source;
      return `growth ${pct(v)}${range} · ${src}`;
    }
    case "price":
      return `typical price ${dollars(v)}`;
    case "error": {
      const few = panel.model_error?.low_n ? " · few sales" : "";
      return `LightGBM error ${pct(v)}${few}`;
    }
    default:
      return `${traitKey(measure).replaceAll("_", " ")} ${signedScore(v)} SD`;
  }
}

export function zipTooltip(zip: ZipValue | undefined, measure: Measure): string {
  const v = zipValue(zip, measure);
  if (!zip || v === null) return "no data";
  if (measure === "error") return `LightGBM error ${pct(v)} · ${zip.n} sales${zip.low_n ? " (few)" : ""}`;
  return `${traitKey(measure).replaceAll("_", " ")} ${signedScore(v)} SD`;
}
