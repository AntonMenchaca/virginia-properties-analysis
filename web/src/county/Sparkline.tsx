import type { CountyPanel } from "../data/types";
import { signedPct } from "../format";

const W = 340;
const H = 70;
const PAD = { l: 4, r: 48, t: 8, b: 14 };

/** The market's monthly level (2020–23 index, solid) and the 2024 valuation level (dashed), as % change
 * since January 2020. Levels are log points, so the % is exp(level) − 1. */
export function Sparkline({ index }: { index: NonNullable<CountyPanel["index"]> }) {
  const train = index.level.map((l) => Math.expm1(l));
  const val = index.valuation_2024.map((l) => Math.expm1(l));
  const all = [...train, ...val];
  const n = all.length;
  const lo = Math.min(0, ...all);
  const hi = Math.max(...all);
  const x = (i: number) => PAD.l + (i / Math.max(1, n - 1)) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - (v - lo) / (hi - lo || 1)) * (H - PAD.t - PAD.b);
  const path = (vals: number[], offset: number) =>
    vals.map((v, i) => `${i === 0 ? "M" : "L"}${x(i + offset).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const last = all[n - 1];
  // the dashed 2024 segment starts from the last 2023 point so the two read as one line
  const bridge = val.length ? [train[train.length - 1], ...val] : [];
  const label = `Market level since Jan 2020: ${signedPct(last)} by ${val.length ? "Dec 2024" : "Dec 2023"}`;
  return (
    <figure className="sparkline">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
        <title>{label}</title>
        <line x1={PAD.l} x2={W - PAD.r} y1={y(0)} y2={y(0)} className="baseline" />
        <path d={path(train, 0)} className="line" />
        {bridge.length > 0 && <path d={path(bridge, train.length - 1)} className="line dashed" />}
        <circle cx={x(n - 1)} cy={y(last)} r={3} className="dot" />
        <text x={x(n - 1) + 6} y={y(last) + 4} className="end-label">{signedPct(last)}</text>
        <text x={PAD.l} y={H - 2} className="axis-label">2020</text>
        <text x={x(train.length - 1)} y={H - 2} className="axis-label" textAnchor="middle">2024</text>
      </svg>
      <figcaption>
        Monthly market level, {index.source === "PDC" ? "its PDC" : "its region"} (dashed: 2024 valuation level)
      </figcaption>
    </figure>
  );
}
