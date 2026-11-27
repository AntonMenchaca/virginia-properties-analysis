import { ScatterplotLayer } from "@deck.gl/layers";
import type { Population, Sales } from "../data/types";
import type { ColorBy } from "../state/url";
import { saleFillColors } from "./salesColors";
import type { Framing, Model } from "./summary";

/** One population's sales, ready for deck.gl: the sales.bin rows it covers and interleaved lon/lat. */
export interface PopulationSales {
  rows: Uint32Array;
  positions: Float32Array;
}

export function populationSales(sales: Sales, population: Population): PopulationSales {
  const code = sales.manifest.populations.indexOf(population);
  const { population_index: pop, lon, lat } = sales.columns;
  const rows: number[] = [];
  for (let i = 0; i < sales.manifest.n; i++) if (pop[i] === code) rows.push(i);
  const positions = new Float32Array(rows.length * 2);
  rows.forEach((r, i) => {
    positions[i * 2] = lon[r];
    positions[i * 2 + 1] = lat[r];
  });
  return { rows: Uint32Array.from(rows), positions };
}

export interface SalesLayerOptions {
  colorBy: ColorBy;
  model: Model;
  framing: Framing;
}

export function salesColors(sales: Sales, ps: PopulationSales, opts: SalesLayerOptions): Uint8Array {
  const predicted = sales.columns[`pred_${opts.model}_${opts.framing}`];
  return saleFillColors(ps.rows, sales.columns.actual_price, predicted, opts.colorBy);
}

/** The sale dots, from binary attributes (no per-dot objects). Dots stay at least 3 px across; picking
 * uses a wider radius than the dot (set on the overlay). A picked index is a position in `ps.rows`. */
export function salesLayer(ps: PopulationSales, colors: Uint8Array, colorKey: string): ScatterplotLayer {
  return new ScatterplotLayer({
    id: "sales",
    data: {
      length: ps.rows.length,
      attributes: {
        getPosition: { value: ps.positions, size: 2 },
        getFillColor: { value: colors, size: 4, normalized: true },
      },
    },
    radiusUnits: "meters",
    getRadius: 35,
    radiusMinPixels: 1.6,
    radiusMaxPixels: 8,
    pickable: true,
    updateTriggers: { getFillColor: colorKey },
  });
}

/** A ring around the selected sale. */
export function selectedLayer(position: [number, number] | null, ring: [number, number, number]): ScatterplotLayer {
  return new ScatterplotLayer<{ position: [number, number] }>({
    id: "sales-selected",
    data: position ? [{ position }] : [],
    getPosition: (d) => d.position,
    radiusUnits: "pixels",
    getRadius: 8,
    filled: false,
    stroked: true,
    lineWidthUnits: "pixels",
    getLineWidth: 2.5,
    getLineColor: ring,
  });
}
