// Number formats shared by the panels, tooltips and legends.

const MINUS = "−";

export function pct(x: number, digits = 1): string {
  return `${(x * 100).toFixed(digits)}%`;
}

/** An interval as "(46.6–52.8%)". */
export function pctRange(lo: number, hi: number, digits = 1): string {
  return `(${(lo * 100).toFixed(digits)}–${(hi * 100).toFixed(digits)}%)`;
}

export function signedPct(x: number, digits = 0): string {
  const v = Math.abs(x * 100).toFixed(digits);
  if (Number(v) === 0) return `${v}%`;
  return x > 0 ? `+${v}%` : `${MINUS}${v}%`;
}

export function dollars(x: number): string {
  if (Math.abs(x) >= 1_000_000) return `$${(x / 1_000_000).toFixed(2)}M`;
  return `$${Math.round(x / 1000)}k`;
}

export function signedDollars(x: number): string {
  const s = dollars(Math.abs(x));
  return x < 0 ? `${MINUS}${s}` : `+${s}`;
}

export function signedScore(x: number): string {
  const v = Math.abs(x).toFixed(1);
  if (Number(v) === 0) return "0.0";
  return x > 0 ? `+${v}` : `${MINUS}${v}`;
}
