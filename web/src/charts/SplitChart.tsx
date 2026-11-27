import { useMemo } from "react";
import type { Charts, Population } from "../data/types";
import { splitSpec } from "./specs";
import { VegaChart } from "./VegaChart";

export function SplitChart({ charts, population }: { charts: Charts; population: Population }) {
  const spec = useMemo(() => splitSpec(charts, population), [charts, population]);
  return (
    <section className="chart-section">
      <h3>What a price is made of</h3>
      <p className="note">
        How much of the spread in 2020–24 {population.toLowerCase()} prices each piece accounts for.
      </p>
      <VegaChart spec={spec} label={`What a price is made of, ${population}`} />
    </section>
  );
}
