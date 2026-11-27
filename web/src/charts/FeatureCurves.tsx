import { useMemo, useState } from "react";
import type { Charts, Population } from "../data/types";
import { curveFeatures, curveRegions, curvesSpec } from "./specs";
import { VegaChart } from "./VegaChart";

const MAX_HIGHLIGHT = 3;
const DEFAULT_REGIONS = ["Northern Virginia", "Hampton Roads", "Southwest"];

export function FeatureCurves({ charts, population }: { charts: Charts; population: Population }) {
  const features = useMemo(() => curveFeatures(charts), [charts]);
  const regions = useMemo(() => curveRegions(charts), [charts]);
  const [feature, setFeature] = useState(features.includes("Size (log sqft)") ? "Size (log sqft)" : features[0]);
  const [picked, setPicked] = useState<string[]>(DEFAULT_REGIONS.filter((r) => regions.includes(r)));
  const spec = useMemo(() => curvesSpec(charts, feature, picked, population), [charts, feature, picked, population]);

  const toggle = (r: string) =>
    setPicked((p) => (p.includes(r) ? p.filter((x) => x !== r) : p.length < MAX_HIGHLIGHT ? [...p, r] : p));

  return (
    <section className="chart-section">
      <div className="chart-head">
        <h3>How a feature moves price, by region</h3>
        <label className="inline-select">
          Feature
          <select value={feature} onChange={(e) => setFeature(e.target.value)}>
            {features.map((f) => <option key={f} value={f}>{f}</option>)}
          </select>
        </label>
      </div>
      <p className="note">
        LightGBM's average effect at each value ({population.toLowerCase()}). Gray: all regions; pick up to three to
        colour.
      </p>
      <fieldset className="region-picks">
        <legend className="sr-only">Regions to highlight</legend>
        {regions.map((r) => (
          <label key={r}>
            <input
              type="checkbox"
              checked={picked.includes(r)}
              disabled={!picked.includes(r) && picked.length >= MAX_HIGHLIGHT}
              onChange={() => toggle(r)}
            />
            {r}
          </label>
        ))}
      </fieldset>
      <VegaChart spec={spec} label={`Effect of ${feature} on price by region`} />
    </section>
  );
}
