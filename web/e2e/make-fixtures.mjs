// Writes a tiny made-up dataset for the end-to-end test into e2e/fixtures/public/e2e-data/, in the same
// formats src/build/export_web.py writes. Nothing here is real data. Run: node e2e/make-fixtures.mjs
//
// Layout, chosen so the test can click the map's centre:
// - 51001 "Alpha County" covers the centre of the statewide view; one Single Family sale (row 0) sits at
//   the centre of Alpha, so after "show this county's sales" the map's centre is that sale.
// - 51003 "Beta County" has no growth estimate of its own (shows its PDC's figure).
// - 51005 "Gamma city" has no sale_detail file, so clicking its sale shows "details unavailable".
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const OUT = join(dirname(fileURLToPath(import.meta.url)), "fixtures", "public", "e2e-data");
rmSync(OUT, { recursive: true, force: true });
mkdirSync(join(OUT, "sale_detail"), { recursive: true });
const write = (name, value) => writeFileSync(join(OUT, name), typeof value === "string" ? value : JSON.stringify(value));

const square = (w, s, e, n) => ({ type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] });
const ALPHA = [-80.2, 37.4, -78.7, 38.6];
const counties = [
  { id: "51001", name: "Alpha County", geometry: square(...ALPHA) },
  { id: "51003", name: "Beta County", geometry: square(-78.7, 37.4, -77.4, 38.6) },
  { id: "51005", name: "Gamma city", geometry: square(-81.5, 37.4, -80.2, 38.6) },
];
const fc = (features) => ({
  type: "FeatureCollection",
  features: features.map((f) => ({ type: "Feature", properties: { id: f.id }, geometry: f.geometry })),
});
write("counties.geojson", fc(counties));
write("zips.geojson", fc([
  { id: "20001", geometry: square(-80.2, 37.4, -79.45, 38.6) },
  { id: "20002", geometry: square(-79.45, 37.4, -78.7, 38.6) },
]));

const months = Array.from({ length: 48 }, (_, i) => `${2020 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, "0")}`);
const index = {
  source: "PDC", months, level: months.map((_, i) => +(i * 0.008).toFixed(5)),
  valuation_months: Array.from({ length: 12 }, (_, i) => `2024-${String(i + 1).padStart(2, "0")}`),
  valuation_2024: Array.from({ length: 12 }, (_, i) => +(0.39 + i * 0.002).toFixed(5)),
};
const panel = (name, growth, extra = {}) => ({
  name, pdc: "Example Planning District Commission", region: "Central", n: 400,
  growth, typical_price_2020: 200000, typical_price_2024: 290000,
  model_error: { lgbm: 0.09, regression: 0.12, statewide_lgbm: 0.081, statewide_regression: 0.111, n: 120, low_n: false },
  drivers: [
    { feature: "County", mean_shap: 0.2, mean_abs_shap: 0.2 },
    { feature: "Size (log sqft)", mean_shap: -0.05, mean_abs_shap: 0.15 },
  ],
  traits: { detached_owned: 0.5, affluence: 1.2, newer_long_commute: -0.4 }, index, ...extra,
});
const own = { value: 0.45, lo: 0.41, hi: 0.49, weight: 0.9, source: "mostly own", own: 0.452, own_se: 0.02 };
const none = { value: 0.37, lo: 0.25, hi: 0.49, weight: 0, source: "no estimate", own: null, own_se: null };
const blend = { value: 0.52, lo: 0.46, hi: 0.58, weight: 0.6, source: "blend", own: 0.55, own_se: 0.04 };
const panels = {
  "51001": panel("Alpha County", own),
  "51003": panel("Beta County", none, { typical_price_2024: null }),
  "51005": panel("Gamma city", blend),
};
write("county_panels.json", { "Single Family": panels, "All types": panels });
const zip = (affluence) => ({ error_lgbm: 0.08, error_regression: 0.1, n: 40, low_n: false, detached_owned: 0.3, affluence, newer_long_commute: 0.1 });
const zips = { "20001": zip(1.5), "20002": zip(-1.0) };
write("zip_values.json", { "Single Family": zips, "All types": zips });

const pieces = [["House", 40], ["Location: neighborhood traits", 20], ["Location: PDC", 23], ["Location: local", 5], ["Sale month", 4], ["Not explained", 8]];
write("charts.json", {
  split: ["Single Family", "All types"].flatMap((population) => pieces.map(([piece, share]) => ({ population, piece, share }))),
  comparison: ["Single Family", "All types"].flatMap((population) => ["valuation", "forecast"].flatMap((framing) =>
    [["regression", 0.28, 0.11], ["LightGBM", 0.25, 0.081]].map(([model, rmse, mdape]) => ({
      population, framing, model, rmse, rmse_lo: rmse - 0.02, rmse_hi: rmse + 0.02, mdape, mdape_lo: mdape - 0.005, mdape_hi: mdape + 0.005,
    })))),
  curves: ["Central", "Southwest"].flatMap((region) => [6.8, 7.2, 7.6, 8.0].map((x, bin) => ({
    population: "Single Family", feature: "Size (log sqft)", region, x, shap: (x - 7.4) * 0.5, n: 50 + bin, low_n: false,
  }))),
});

// 20 sales: rows 0–9 Single Family, 10–19 All types; county codes index ["51001", "51003", "51005"]
const COLUMNS = ["lon", "lat", "actual_price", "pred_lgbm_valuation", "pred_lgbm_forecast",
  "pred_regression_valuation", "pred_regression_forecast", "county_index", "population_index"];
const POPS = ["All types", "Single Family"];
const centre = [(ALPHA[0] + ALPHA[2]) / 2, (ALPHA[1] + ALPHA[3]) / 2];
const sales = Array.from({ length: 20 }, (_, i) => {
  const county = i === 0 || i === 10 ? 0 : [0, 1, 2][i % 3];
  const [w, s] = [[-80.2, 37.4], [-78.7, 37.4], [-81.5, 37.4]][county];
  const pos = i === 0 ? centre : [w + 0.15 + (i % 5) * 0.25, s + 0.15 + Math.floor(i / 5) * 0.25];
  const actual = 250000 + i * 20000;
  return {
    lon: pos[0], lat: pos[1], actual_price: actual, pred_lgbm_valuation: actual * 1.05, pred_lgbm_forecast: actual * 1.07,
    pred_regression_valuation: actual * 0.92, pred_regression_forecast: actual * 0.94,
    county_index: county, population_index: i < 10 ? POPS.indexOf("Single Family") : POPS.indexOf("All types"),
  };
});
const buf = new DataView(new ArrayBuffer(COLUMNS.length * sales.length * 4));
COLUMNS.forEach((c, k) => sales.forEach((s, i) => buf.setFloat32((k * sales.length + i) * 4, s[c], true)));
writeFileSync(join(OUT, "sales.bin"), new Uint8Array(buf.buffer));
write("sales.json", { n: sales.length, dtype: "float32", byte_order: "little", columns: COLUMNS, counties: ["51001", "51003", "51005"], populations: POPS });

// detail files for Alpha and Beta only (Gamma's is missing on purpose)
const FEATURES = ["Size (log sqft)", "Age", "County"];
for (const [fips, code] of [["51001", 0], ["51003", 1]]) {
  const rows = sales.map((s, i) => (s.county_index === code ? i : -1)).filter((i) => i >= 0);
  write(`sale_detail/${fips}.json`, {
    features: FEATURES, types: ["Single Family"],
    houses: {
      address: rows.map((r) => `${100 + r} Example Rd, Exampletown, VA 2${String(r).padStart(4, "0")}`),
      type: rows.map(() => 0), sqft: rows.map((r) => 1500 + r * 10), beds: rows.map(() => 3), baths: rows.map(() => 2), year_built: rows.map(() => 1990),
    },
    sales: {
      row: rows, house: rows.map((_, j) => j), month: rows.map(() => 6),
      // [feature, hundreds of dollars]; −1 = "1 smaller"
      waterfall: rows.map((r) => [[2, Math.round(sales[r].pred_lgbm_valuation * 0.3 / 100)], [0, 450], [1, -200], [-1, 50]]),
    },
  });
}
console.log(`wrote fixtures to ${OUT}`);
