import { POPULATIONS } from "../data/types";
import type { Population } from "../data/types";
import type { Framing, Model } from "../sales/summary";
import { MEASURE_LABELS } from "../state/labels";
import { COLOR_BYS, FRAMINGS, MEASURES, MODELS } from "../state/url";
import type { ColorBy, Measure, UrlState } from "../state/url";

const COLOR_LABELS: Record<ColorBy, string> = { price: "Sale price", error: "Model error" };
const MODEL_LABELS: Record<Model, string> = { lgbm: "LightGBM", regression: "Regression" };
const FRAMING_LABELS: Record<Framing, string> = { valuation: "Valuation", forecast: "Forecast" };

interface SelectProps<T extends string> {
  label: string;
  value: T;
  options: readonly T[];
  labels: Record<T, string>;
  onChange: (v: T) => void;
}

function Select<T extends string>({ label, value, options, labels, onChange }: SelectProps<T>) {
  return (
    <label>
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value as T)}>
        {options.map((o) => (
          <option key={o} value={o}>{labels[o]}</option>
        ))}
      </select>
    </label>
  );
}

const POPULATION_LABELS = Object.fromEntries(POPULATIONS.map((p) => [p, p])) as Record<Population, string>;

interface Props {
  state: UrlState;
  onChange: (patch: Partial<UrlState>) => void;
}

export function ControlsRow({ state, onChange }: Props) {
  return (
    <div className="controls">
      {state.view === "counties" ? (
        <Select<Measure> label="Show" value={state.measure} options={MEASURES} labels={MEASURE_LABELS}
          onChange={(measure) => onChange({ measure })} />
      ) : (
        <>
          <Select<ColorBy> label="Color dots by" value={state.colorBy} options={COLOR_BYS} labels={COLOR_LABELS}
            onChange={(colorBy) => onChange({ colorBy })} />
          <Select<Model> label="Model" value={state.model} options={MODELS} labels={MODEL_LABELS}
            onChange={(model) => onChange({ model })} />
          <Select<Framing> label="Framing" value={state.framing} options={FRAMINGS} labels={FRAMING_LABELS}
            onChange={(framing) => onChange({ framing })} />
        </>
      )}
      <span className="spacer" />
      <Select<Population> label="Homes" value={state.population} options={POPULATIONS} labels={POPULATION_LABELS}
        onChange={(population) => onChange({ population })} />
    </div>
  );
}
