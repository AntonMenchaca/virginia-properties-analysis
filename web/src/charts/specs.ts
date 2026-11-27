import type { TopLevelSpec } from "vega-lite";
import type { Charts, Population } from "../data/types";
import type { Framing } from "../sales/summary";

// Vega-Lite specs for the charts drawer. Each carries its rows inline (already filtered), uses the project
// palette, and keeps one y scale (two measures of different scale go side by side, never on a dual axis).

const BLUE = "#2a78d6";
const ORANGE = "#eb6834";
const AQUA = "#1baf7a";
const GRAY = "#c3c2b7";
const SCHEMA = "https://vega.github.io/schema/vega-lite/v6.json";

/** The split's pieces in reading order, with the location pieces as shades of one hue. */
const PIECES: [string, string][] = [
  ["House", BLUE],
  ["Location: neighborhood traits", ORANGE],
  ["Location: PDC", "#f19a74"],
  ["Location: local", "#f6bfa5"],
  ["Sale month", AQUA],
  ["Not explained", GRAY],
];

export function splitSpec(data: Charts, population: Population): TopLevelSpec {
  const values = data.split.filter((r) => r.population === population);
  return {
    $schema: SCHEMA,
    data: { values },
    width: "container",
    height: { step: 30 },
    encoding: {
      y: { field: "piece", type: "nominal", sort: PIECES.map(([p]) => p), title: null },
      x: { field: "share", type: "quantitative", title: "Share of the variation in log price (%)", axis: { tickCount: 5 } },
      tooltip: [{ field: "piece", title: "Piece" }, { field: "share", title: "Share (%)", format: ".1f" }],
    },
    layer: [
      {
        mark: { type: "bar", cornerRadiusEnd: 4, height: { band: 0.7 } },
        encoding: {
          color: {
            field: "piece", type: "nominal", legend: null,
            scale: { domain: PIECES.map(([p]) => p), range: PIECES.map(([, c]) => c) },
          },
        },
      },
      {
        mark: { type: "text", align: "left", dx: 4, fontSize: 12 },
        encoding: { text: { field: "share", type: "quantitative", format: ".1f" } },
      },
    ],
  };
}

const MODEL_COLORS = { scale: { domain: ["LightGBM", "regression"], range: [BLUE, ORANGE] } };

function metricPanel(field: "rmse" | "mdape", title: string, format: string) {
  return {
    width: 220,
    height: { step: 26 },
    encoding: {
      y: { field: "population", type: "nominal" as const, title: null, sort: ["Single Family", "All types"] },
      yOffset: { field: "model", type: "nominal" as const, sort: ["LightGBM", "regression"] },
      color: {
        field: "model", type: "nominal" as const, title: "Model", ...MODEL_COLORS,
        legend: { labelExpr: "datum.label === 'regression' ? 'Regression' : datum.label" },
      },
      tooltip: [
        { field: "population", title: "Homes" }, { field: "model", title: "Model" },
        { field, title, format }, { field: `${field}_lo`, title: "95% low", format },
        { field: `${field}_hi`, title: "95% high", format },
      ],
    },
    layer: [
      {
        mark: { type: "rule" as const, strokeWidth: 2 },
        encoding: {
          x: { field: `${field}_lo`, type: "quantitative" as const, title, axis: { format }, scale: { zero: false } },
          x2: { field: `${field}_hi` },
        },
      },
      {
        mark: { type: "point" as const, filled: true, size: 70 },
        encoding: { x: { field, type: "quantitative" as const } },
      },
    ],
  };
}

export function comparisonSpec(data: Charts, framing: Framing): TopLevelSpec {
  return {
    $schema: SCHEMA,
    data: { values: data.comparison.filter((r) => r.framing === framing) },
    hconcat: [
      metricPanel("rmse", "RMSE (log points)", ".2f"),
      metricPanel("mdape", "Median miss", ".0%"),
    ],
  };
}

const LOG_FEATURES: Record<string, string> = { "Size (log sqft)": "Size (sqft)", "Lot (log)": "Lot (sqft)" };
const HIGHLIGHT = [BLUE, ORANGE, AQUA];

/** How a feature moves price, by region: every region as a thin gray line, up to three in colour. Effects
 * are % of price (SHAP is in log points); log-scale features are shown in their own units on a log axis. */
export function curvesSpec(data: Charts, feature: string, regions: string[], population: Population): TopLevelSpec {
  const logged = feature in LOG_FEATURES;
  const values = data.curves
    .filter((r) => r.population === population && r.feature === feature && !r.low_n)
    .map((r) => ({ region: r.region, value: logged ? Math.exp(r.x) : r.x, effect: Math.expm1(r.shap), n: r.n }));
  const shown = regions.slice(0, HIGHLIGHT.length);
  const x = {
    field: "value", type: "quantitative" as const, title: LOG_FEATURES[feature] ?? feature,
    scale: logged ? { type: "log" as const } : { zero: false },
  };
  const y = { field: "effect", type: "quantitative" as const, title: "Effect on price", axis: { format: "+.0%" } };
  return {
    $schema: SCHEMA,
    data: { values },
    width: "container",
    height: 260,
    layer: [
      {
        mark: { type: "line", strokeWidth: 1, color: GRAY, opacity: 0.7 },
        encoding: { x, y, detail: { field: "region" } },
      },
      {
        transform: [{ filter: { field: "region", oneOf: shown } }],
        mark: { type: "line", strokeWidth: 2.5, point: { size: 30, filled: true } },
        encoding: {
          x, y,
          color: { field: "region", type: "nominal", title: "Region", scale: { domain: shown, range: HIGHLIGHT.slice(0, shown.length) } },
          tooltip: [
            { field: "region", title: "Region" }, { field: "value", title: x.title, format: ",.4~r" },
            { field: "effect", title: "Effect on price", format: "+.1%" }, { field: "n", title: "Sales in bin" },
          ],
        },
      },
    ],
  };
}

export function curveFeatures(data: Charts): string[] {
  return [...new Set(data.curves.map((r) => r.feature))];
}

export function curveRegions(data: Charts): string[] {
  return [...new Set(data.curves.map((r) => r.region))].sort();
}
