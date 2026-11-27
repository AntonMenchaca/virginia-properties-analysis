import type { ExpressionSpecification, Map as MapLibreMap, MapMouseEvent } from "maplibre-gl";
import { useEffect, useRef, useState } from "react";
import { BELOW_LABELS, BELOW_WATER } from "../components/basemap";
import type { Boundaries, CountyPanel, ZipValue } from "../data/types";
import { cssVar, useColorScheme } from "../state/theme";
import type { Measure } from "../state/url";
import { NO_DATA_GRAY, colorFor, muted } from "./colors";
import { ZIP_ZOOM, countyTooltip, countyValue, isPdcDriven, isZipMeasure, zipTooltip, zipValue } from "./values";

interface Props {
  map: MapLibreMap;
  counties: Boundaries;
  zips: Boundaries;
  panels: Record<string, CountyPanel>;
  zipValues: Record<string, ZipValue>;
  measure: Measure;
  /** Fills off (outlines kept) when another view is showing. */
  showFills: boolean;
  selected?: string;
  onSelect: (fips: string | undefined) => void;
}

interface Tip {
  x: number;
  y: number;
  title: string;
  value: string;
}

const FILL_LAYERS = ["county-fill", "zip-fill"];

/** A match expression giving each feature id its colour. */
function colorExpression(ids: string[], color: (id: string) => string): ExpressionSpecification {
  const pairs = ids.flatMap((id) => [id, color(id)]);
  return ["match", ["get", "id"], ...pairs, NO_DATA_GRAY] as unknown as ExpressionSpecification;
}

export function CountyLayer(props: Props) {
  const { map, counties, zips, panels, zipValues, measure, showFills, selected } = props;
  const scheme = useColorScheme();
  const [tip, setTip] = useState<Tip | null>(null);
  const latest = useRef(props); // the map's event handlers read the current props from here
  useEffect(() => {
    latest.current = props;
  });

  // sources and layers, added once per map
  useEffect(() => {
    map.addSource("counties", { type: "geojson", data: counties });
    map.addSource("zips", { type: "geojson", data: zips });
    map.addLayer({ id: "county-fill", type: "fill", source: "counties", paint: { "fill-color": NO_DATA_GRAY } }, BELOW_WATER);
    map.addLayer(
      { id: "zip-fill", type: "fill", source: "zips", minzoom: ZIP_ZOOM, paint: { "fill-color": NO_DATA_GRAY } },
      BELOW_WATER,
    );
    map.addLayer({
      id: "zip-line", type: "line", source: "zips", minzoom: ZIP_ZOOM,
      paint: { "line-color": cssVar("--outline"), "line-width": 0.5, "line-opacity": 0.7 },
    }, BELOW_LABELS);
    map.addLayer({
      id: "county-line", type: "line", source: "counties",
      paint: { "line-color": cssVar("--outline"), "line-width": ["interpolate", ["linear"], ["zoom"], 6, 0.6, 10, 1.8] },
    }, BELOW_LABELS);
    map.addLayer({
      id: "county-selected", type: "line", source: "counties", filter: ["==", ["get", "id"], ""],
      paint: { "line-color": cssVar("--text-primary"), "line-width": 2.5 },
    }, BELOW_LABELS);
    return () => {
      if (!map.getStyle()) return; // the map itself is already gone
      for (const id of ["county-selected", "county-line", "zip-line", "zip-fill", "county-fill"]) map.removeLayer(id);
      map.removeSource("zips");
      map.removeSource("counties");
    };
  }, [map, counties, zips]);

  // colours for the measure and population (and theme, for the grayed counties and outlines)
  useEffect(() => {
    const surface = cssVar("--surface-0");
    const countyIds = counties.features.map((f) => f.properties.id);
    map.setPaintProperty("county-fill", "fill-color", colorExpression(countyIds, (id) => {
      const c = colorFor(measure, countyValue(panels[id], measure));
      return measure === "growth" && isPdcDriven(panels[id]) ? muted(c, surface) : c;
    }));
    const zipIds = zips.features.map((f) => f.properties.id);
    map.setPaintProperty("zip-fill", "fill-color", colorExpression(zipIds, (id) => colorFor(measure, zipValue(zipValues[id], measure))));
    const zipped = isZipMeasure(measure);
    map.setLayoutProperty("zip-fill", "visibility", showFills && zipped ? "visible" : "none");
    map.setLayoutProperty("zip-line", "visibility", showFills && zipped ? "visible" : "none");
    // counties stay queryable for clicks at zip zoom, just transparent
    map.setPaintProperty("county-fill", "fill-opacity", zipped ? ["step", ["zoom"], 1, ZIP_ZOOM, 0] : 1);
    map.setLayoutProperty("county-fill", "visibility", showFills ? "visible" : "none");
    // over colour fills the outlines are surface-coloured; over the bare basemap (sales view) they need contrast
    map.setPaintProperty("county-line", "line-color", cssVar(showFills ? "--outline" : "--text-muted"));
    map.setPaintProperty("zip-line", "line-color", cssVar("--outline"));
    map.setPaintProperty("county-selected", "line-color", cssVar("--text-primary"));
  }, [map, counties, zips, panels, zipValues, measure, showFills, scheme]);

  useEffect(() => {
    map.setFilter("county-selected", ["==", ["get", "id"], selected ?? ""]);
  }, [map, selected]);

  // hover tooltip and click to select
  useEffect(() => {
    const onMove = (e: MapMouseEvent) => {
      const p = latest.current;
      if (!p.showFills) return;
      const layers = FILL_LAYERS.filter((id) => map.getLayoutProperty(id, "visibility") !== "none");
      const hits = map.queryRenderedFeatures(e.point, { layers });
      const county = hits.find((h) => h.layer.id === "county-fill");
      const zip = hits.find((h) => h.layer.id === "zip-fill");
      map.getCanvas().style.cursor = county ? "pointer" : "";
      if (!county) return setTip(null);
      const fips = String(county.properties.id);
      const panel = p.panels[fips];
      const name = panel?.name ?? fips;
      if (zip && map.getZoom() >= ZIP_ZOOM && isZipMeasure(p.measure)) {
        const z = String(zip.properties.id);
        setTip({ x: e.point.x, y: e.point.y, title: `ZIP ${z} · ${name}`, value: zipTooltip(p.zipValues[z], p.measure) });
      } else {
        setTip({ x: e.point.x, y: e.point.y, title: name, value: countyTooltip(panel, p.measure) });
      }
    };
    const onLeave = () => setTip(null);
    const onClick = (e: MapMouseEvent) => {
      const p = latest.current;
      if (!p.showFills) return;
      const hit = map.queryRenderedFeatures(e.point, { layers: ["county-fill"] })[0];
      p.onSelect(hit ? String(hit.properties.id) : undefined);
    };
    map.on("mousemove", onMove);
    map.on("mouseout", onLeave);
    map.on("click", onClick);
    return () => {
      map.off("mousemove", onMove);
      map.off("mouseout", onLeave);
      map.off("click", onClick);
    };
  }, [map]);

  if (!tip) return null;
  return (
    <div className="tooltip" style={{ left: tip.x + 14, top: tip.y + 14 }} role="tooltip">
      <div className="tooltip-title">{tip.title}</div>
      <div>{tip.value}</div>
    </div>
  );
}
