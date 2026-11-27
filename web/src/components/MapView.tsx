import { AttributionControl, Map as MapLibreMap, NavigationControl, setWorkerUrl } from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import "maplibre-gl/dist/maplibre-gl.css";
import { useEffect, useRef } from "react";
import type { ReactNode } from "react";
import { PRESETS } from "../state/presets";
import { useColorScheme } from "../state/theme";
import type { ZoomPreset } from "../state/url";
import { baseStyle, paintBasemap } from "./basemap";

// MapLibre finds its worker relative to its own module, which breaks once Vite bundles it; let Vite bundle
// the worker and hand MapLibre the URL instead.
setWorkerUrl(workerUrl);

interface Props {
  zoom?: ZoomPreset;
  /** Changes on every preset click, so clicking the active preset again still re-fits the map. */
  zoomRequest: number;
  /** Called once the style has loaded, so layers can be added; null when the map goes away. */
  onMap: (map: MapLibreMap | null) => void;
  children?: ReactNode;
}

export function MapView({ zoom, zoomRequest, onMap, children }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const initialZoom = useRef(zoom); // where the map opens; later zoom changes are handled below
  const scheme = useColorScheme();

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
    map.on("load", () => onMap(map));
    mapRef.current = map;
    return () => {
      onMap(null);
      map.remove();
      mapRef.current = null;
    };
  }, [onMap]);

  useEffect(() => {
    const map = mapRef.current;
    if (map?.isStyleLoaded()) paintBasemap(map);
  }, [scheme]);

  useEffect(() => {
    if (zoom) mapRef.current?.fitBounds(PRESETS[zoom].bounds, { padding: 24, duration: 800 });
  }, [zoom, zoomRequest]);

  return (
    <div className="map-wrap">
      <div ref={container} className="map" data-testid="map" />
      {children}
    </div>
  );
}
