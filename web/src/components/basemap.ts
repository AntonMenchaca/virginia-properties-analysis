import type { Map as MapLibreMap, StyleSpecification } from "maplibre-gl";
import { cssVar } from "../state/theme";

// The basemap: OpenFreeMap's free OpenStreetMap vector tiles (no token). The style itself is inline, so the
// map and our own layers load even if the tile server is slow or down; only these extra layers go blank.
// Water sits above the county colours (lakes aren't land), roads above them too but faint, labels on top.

const TILES = "https://tiles.openfreemap.org/planet";
const GLYPHS = "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf";
const FONT = ["Noto Sans Regular"];

/** Our layers go in below these: county fills under water, outlines and selection under the labels. */
export const BELOW_WATER = "basemap-water";
export const BELOW_LABELS = "basemap-places";

export function baseStyle(): StyleSpecification {
  return {
    version: 8,
    glyphs: GLYPHS,
    sources: { osm: { type: "vector", url: TILES } },
    layers: [
      { id: "background", type: "background", paint: { "background-color": cssVar("--surface-0") } },
      {
        id: "basemap-water", type: "fill", source: "osm", "source-layer": "water",
        filter: ["!=", ["get", "brunnel"], "tunnel"],
        paint: { "fill-color": cssVar("--water") },
      },
      {
        id: "basemap-roads-minor", type: "line", source: "osm", "source-layer": "transportation", minzoom: 11,
        filter: ["match", ["get", "class"], ["secondary", "tertiary", "minor", "service"], true, false],
        paint: {
          "line-color": cssVar("--road"), "line-opacity": 0.55,
          "line-width": ["interpolate", ["linear"], ["zoom"], 11, 0.4, 15, 2],
        },
      },
      {
        id: "basemap-roads-major", type: "line", source: "osm", "source-layer": "transportation", minzoom: 7,
        filter: ["match", ["get", "class"], ["motorway", "trunk", "primary"], true, false],
        paint: {
          "line-color": cssVar("--road"), "line-opacity": 0.7,
          "line-width": ["interpolate", ["linear"], ["zoom"], 7, 0.5, 12, 1.6, 15, 3.5],
        },
      },
      {
        id: "basemap-road-names", type: "symbol", source: "osm", "source-layer": "transportation_name", minzoom: 13,
        layout: { "symbol-placement": "line", "text-field": ["get", "name"], "text-font": FONT, "text-size": 11 },
        paint: { "text-color": cssVar("--text-secondary"), "text-halo-color": cssVar("--surface-1"), "text-halo-width": 1.2 },
      },
      {
        id: "basemap-places", type: "symbol", source: "osm", "source-layer": "place",
        filter: ["match", ["get", "class"], ["city", "town", "village"], true, false],
        layout: {
          "text-field": ["get", "name"], "text-font": FONT,
          "text-size": ["match", ["get", "class"], "city", 13, "town", 11.5, 10.5],
          "symbol-sort-key": ["match", ["get", "class"], "city", 0, "town", 1, 2],
        },
        minzoom: 6,
        paint: { "text-color": cssVar("--text-primary"), "text-halo-color": cssVar("--surface-1"), "text-halo-width": 1.4 },
      },
    ],
  };
}

/** Re-applies the theme colours to the basemap layers (after a light / dark switch). */
export function paintBasemap(map: MapLibreMap): void {
  map.setPaintProperty("background", "background-color", cssVar("--surface-0"));
  map.setPaintProperty("basemap-water", "fill-color", cssVar("--water"));
  for (const id of ["basemap-roads-minor", "basemap-roads-major"]) map.setPaintProperty(id, "line-color", cssVar("--road"));
  for (const id of ["basemap-road-names", "basemap-places"]) {
    map.setPaintProperty(id, "text-halo-color", cssVar("--surface-1"));
  }
  map.setPaintProperty("basemap-road-names", "text-color", cssVar("--text-secondary"));
  map.setPaintProperty("basemap-places", "text-color", cssVar("--text-primary"));
}
