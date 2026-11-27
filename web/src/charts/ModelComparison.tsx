import { useMemo, useState } from "react";
import type { Charts } from "../data/types";
import type { Framing } from "../sales/summary";
import { comparisonSpec } from "./specs";
import { VegaChart } from "./VegaChart";

const FRAMING_NOTE: Record<Framing, string> = {
  valuation: "Valuation: each 2024 sale priced knowing its month's market level (from other 2024 sales).",
  forecast: "Forecast: each 2024 sale priced with the market level projected from the 2020–23 trend.",
};

export function ModelComparison({ charts }: { charts: Charts }) {
  const [framing, setFraming] = useState<Framing>("valuation");
  const spec = useMemo(() => comparisonSpec(charts, framing), [charts, framing]);
  return (
    <section className="chart-section">
      <div className="chart-head">
        <h3>LightGBM vs regression on 2024 sales</h3>
        <div className="segmented small" role="group" aria-label="Framing">
          {(["valuation", "forecast"] as const).map((f) => (
            <button key={f} type="button" aria-pressed={framing === f} onClick={() => setFraming(f)}>
              {f === "valuation" ? "Valuation" : "Forecast"}
            </button>
          ))}
        </div>
      </div>
      <p className="note">{FRAMING_NOTE[framing]} Lower is better; lines are 95% intervals.</p>
      <VegaChart spec={spec} label={`Model comparison, ${framing}`} />
    </section>
  );
}
