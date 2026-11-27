import { POPULATIONS } from "../data/types";
import type { Population } from "../data/types";
import { MEASURES } from "../state/url";
import type { Measure, View } from "../state/url";
import { MEASURE_LABELS } from "../state/labels";

interface Props {
  view: View;
  measure: Measure;
  population: Population;
  onChange: (patch: { measure?: Measure; population?: Population }) => void;
}

export function ControlsRow({ view, measure, population, onChange }: Props) {
  return (
    <div className="controls">
      {view === "counties" && (
        <label>
          Show
          <select value={measure} onChange={(e) => onChange({ measure: e.target.value as Measure })}>
            {MEASURES.map((m) => (
              <option key={m} value={m}>{MEASURE_LABELS[m]}</option>
            ))}
          </select>
        </label>
      )}
      <span className="spacer" />
      <label>
        Homes
        <select value={population} onChange={(e) => onChange({ population: e.target.value as Population })}>
          {POPULATIONS.map((p) => (
            <option key={p} value={p}>{p}</option>
          ))}
        </select>
      </label>
    </div>
  );
}
