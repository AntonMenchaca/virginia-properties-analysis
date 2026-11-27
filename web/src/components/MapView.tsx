import { AttributionControl, Map as MapLibreMap, NavigationControl, setWorkerUrl } from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import type { StyleSpecification } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import { useEffect, useRef } from "react";
import type { ReactNode } from "react";
import type { Boundaries } from "../data/types";
import type { ZoomPreset } from "../state/url";
import { PRESETS } from "../state/presets";

// MapLibre finds its worker relative to its own module, which breaks once Vite bundles it; let Vite bundle
// the worker and hand MapLibre the URL instead.
setWorkerUrl(workerUrl);

// No basemap: an inline style with only a background, so the map never waits on (or breaks with) an
// outside tile server during a talk. The county outlines carry the orientation.
function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function baseStyle(): StyleSpecification {
  return {
    version: 8,
    sources: {},
    layers: [{ id: "background", type: "background", paint: { "background-color": cssVar("--surface-0") } }],
  };
}

interface Props {
  counties: Boundaries;
  zoom?: ZoomPreset;
  children?: ReactNode;
}

export function MapView({ counties, zoom, children }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const initialZoom = useRef(zoom); // where the map opens; later zoom changes are handled below

  useEffect(() => {
    if (!container.current) return;
    const map = new MapLibreMap({
      container: container.current,
      style: baseStyle(),
      bounds: PRESETS[initialZoom.current ?? "state"].bounds,
      fitBoundsOptions: { padding: 24 },
      attributionControl: false,
      dragRotate: false,
      pitchWithRotate: false,
    });
    map.touchZoomRotate.disableRotation();
    map.addControl(new NavigationControl({ showCompass: false }), "top-right");
    map.addControl(new AttributionControl({ compact: true, customAttribution: "Boundaries: US Census Bureau" }));

    const paint = () => {
      map.setPaintProperty("background", "background-color", cssVar("--surface-0"));
      map.setPaintProperty("county-fill", "fill-color", cssVar("--land"));
      map.setPaintProperty("county-line", "line-color", cssVar("--outline"));
    };
    map.on("load", () => {
      map.addSource("counties", { type: "geojson", data: counties, promoteId: "id" });
      map.addLayer({ id: "county-fill", type: "fill", source: "counties", paint: { "fill-color": cssVar("--land") } });
      map.addLayer({
        id: "county-line", type: "line", source: "counties",
        paint: { "line-color": cssVar("--outline"), "line-width": ["interpolate", ["linear"], ["zoom"], 6, 0.6, 10, 1.5] },
      });
    });
    // repaint when the OS switches between light and dark
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const onScheme = () => map.isStyleLoaded() && paint();
    media.addEventListener("change", onScheme);

    mapRef.current = map;
    return () => {
      media.removeEventListener("change", onScheme);
      map.remove();
      mapRef.current = null;
    };
  }, [counties]);

  useEffect(() => {
    if (zoom) mapRef.current?.fitBounds(PRESETS[zoom].bounds, { padding: 24, duration: 800 });
  }, [zoom]);

  return (
    <div className="map-wrap">
      <div ref={container} className="map" data-testid="map" />
      {children}
    </div>
  );
}
