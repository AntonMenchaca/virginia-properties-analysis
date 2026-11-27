import type { LngLatBoundsLike } from "maplibre-gl";
import type { ZoomPreset } from "./url";

// Zoom presets stand in for map insets: Northern Virginia and Hampton Roads are one click away.
export const PRESETS: Record<ZoomPreset, { label: string; bounds: LngLatBoundsLike }> = {
  state: { label: "Statewide", bounds: [[-83.68, 36.54], [-75.24, 39.47]] },
  nova: { label: "Northern Virginia", bounds: [[-77.96, 38.53], [-77.03, 39.33]] },
  hampton: { label: "Hampton Roads", bounds: [[-77.15, 36.54], [-75.87, 37.45]] },
  richmond: { label: "Richmond", bounds: [[-77.9, 37.2], [-77.1, 37.85]] },
};
