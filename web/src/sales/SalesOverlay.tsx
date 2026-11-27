import type { PickingInfo } from "@deck.gl/core";
import { MapboxOverlay } from "@deck.gl/mapbox";
import type { MapMouseEvent, Map as MapLibreMap } from "maplibre-gl";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Sales } from "../data/types";
import { dollars } from "../format";
import { cssVar, useColorScheme } from "../state/theme";
import type { PopulationSales, SalesLayerOptions } from "./SalesLayer";
import { salesColors, salesLayer, selectedLayer } from "./SalesLayer";
import type { Model } from "./summary";

interface Props extends SalesLayerOptions {
  map: MapLibreMap;
  sales: Sales;
  ps: PopulationSales;
  countyNames: Record<string, string>;
  selected?: string;
  onSelect: (row: string | undefined) => void;
}

interface Tip {
  x: number;
  y: number;
  title: string;
  value: string;
}

/** Pixels around the pointer that count as hitting a dot (dots can be 3 px across). */
const PICK_RADIUS = 6;

const MODEL_LABEL: Record<Model, string> = { lgbm: "LightGBM", regression: "Regression" };

function rgb(hex: string): [number, number, number] {
  const n = parseInt(hex.replace("#", ""), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function SalesOverlay(props: Props) {
  const { map, sales, ps, colorBy, model, framing, selected } = props;
  const scheme = useColorScheme();
  const [tip, setTip] = useState<Tip | null>(null);
  const overlay = useRef<MapboxOverlay | null>(null);
  const latest = useRef(props); // deck's event handlers read the current props from here
  useEffect(() => {
    latest.current = props;
  });

  useEffect(() => {
    const onHover = (info: PickingInfo) => {
      const p = latest.current;
      if (info.index < 0) return setTip(null);
      const row = p.ps.rows[info.index];
      const c = p.sales.columns;
      const actual = c.actual_price[row];
      const pred = c[`pred_${p.model}_${p.framing}`][row];
      const off = ((pred - actual) / actual) * 100;
      const fips = p.sales.manifest.counties[c.county_index[row]];
      setTip({
        x: info.x, y: info.y, title: `Sold ${dollars(actual)} · ${p.countyNames[fips] ?? fips}`,
        value: `${MODEL_LABEL[p.model]} ${dollars(pred)} (${off >= 0 ? "+" : "−"}${Math.abs(off).toFixed(1)}%)`,
      });
    };
    const o = new MapboxOverlay({
      // drawn over the map: deck.gl's interleaved mode (dots under the place names) errors on every frame
      // with this MapLibre version
      interleaved: false,
      pickingRadius: PICK_RADIUS,
      onHover,
      getCursor: ({ isHovering }) => (isHovering ? "pointer" : "grab"),
    });
    // deck's onClick only fires on a dot; MapLibre's click fires everywhere, so an empty click deselects
    const onMapClick = (e: MapMouseEvent) => {
      const p = latest.current;
      const hit = o.pickObject({ x: e.point.x, y: e.point.y, radius: PICK_RADIUS, layerIds: ["sales"] });
      p.onSelect(hit && hit.index >= 0 ? String(p.ps.rows[hit.index]) : undefined);
    };
    map.addControl(o);
    map.on("click", onMapClick);
    overlay.current = o;
    return () => {
      map.off("click", onMapClick);
      map.removeControl(o);
      overlay.current = null;
    };
  }, [map]);

  const colorKey = `${colorBy}|${model}|${framing}`;
  const colors = useMemo(() => salesColors(sales, ps, { colorBy, model, framing }), [sales, ps, colorBy, model, framing]);
  const dots = useMemo(() => salesLayer(ps, colors, colorKey), [ps, colors, colorKey]);

  useEffect(() => {
    const row = selected !== undefined ? Number(selected) : -1;
    const pos: [number, number] | null = row >= 0 ? [sales.columns.lon[row], sales.columns.lat[row]] : null;
    overlay.current?.setProps({ layers: [dots, selectedLayer(pos, rgb(cssVar("--text-primary")))] });
  }, [dots, selected, sales, scheme]);

  if (!tip) return null;
  return (
    <div className="tooltip" style={{ left: tip.x + 14, top: tip.y + 14 }} role="tooltip">
      <div className="tooltip-title">{tip.title}</div>
      <div>{tip.value}</div>
    </div>
  );
}
