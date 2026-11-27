import { waterfallStart } from "../data/sales";
import type { WaterfallStep } from "../data/types";
import { dollars, signedDollars } from "../format";

interface Props {
  prediction: number;
  steps: WaterfallStep[];
  countyName: string;
  saleMonth: string;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "Why LightGBM priced it there": from the average home at this sale's market and month to the prediction,
 * one step per input (largest first), each bar spanning the running price before and after it. */
export function Waterfall({ prediction, steps, countyName, saleMonth }: Props) {
  const start = waterfallStart(prediction, steps);
  const running = steps.reduce<number[]>((acc, s) => [...acc, acc[acc.length - 1] + s.dollars], [start]);
  const lo = Math.min(...running, 0);
  const hi = Math.max(...running);
  const scale = (v: number) => ((v - lo) / (hi - lo || 1)) * 100;
  const month = MONTHS[Number(saleMonth.slice(5, 7)) - 1];
  const label = (s: WaterfallStep) => (s.label === "County" ? `County: ${countyName}` : s.label);

  return (
    <div className="waterfall">
      <div className="wf-row wf-total">
        <span className="wf-label">Average home, {month} 2024 market</span>
        <span className="wf-track"><span className="wf-bar total" style={{ left: 0, width: `${scale(start)}%` }} /></span>
        <span className="wf-value">{dollars(start)}</span>
      </div>
      {steps.map((s, i) => {
        const a = running[i];
        const b = running[i + 1];
        return (
          <div className="wf-row" key={s.label}>
            <span className="wf-label">{label(s)}</span>
            <span className="wf-track">
              <span
                className={`wf-bar ${s.dollars >= 0 ? "up" : "down"}`}
                style={{ left: `${scale(Math.min(a, b))}%`, width: `${Math.max(0.5, Math.abs(scale(b) - scale(a)))}%` }}
              />
            </span>
            <span className="wf-value">{signedDollars(s.dollars)}</span>
          </div>
        );
      })}
      <div className="wf-row wf-total">
        <span className="wf-label">LightGBM prediction</span>
        <span className="wf-track"><span className="wf-bar total" style={{ left: 0, width: `${scale(prediction)}%` }} /></span>
        <span className="wf-value">= {dollars(prediction)}</span>
      </div>
    </div>
  );
}
