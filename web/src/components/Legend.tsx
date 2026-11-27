export interface LegendProps {
  title: string;
  /** Colours left to right, drawn as an even ramp. */
  stops: string[];
  ticks: string[];
  note?: string;
}

export function Legend({ title, stops, ticks, note }: LegendProps) {
  return (
    <div className="legend" aria-label={`Legend: ${title}`}>
      <div className="title">{title}</div>
      <div className="ramp" style={{ background: `linear-gradient(to right, ${stops.join(", ")})` }} />
      <div className="ticks">
        {ticks.map((t) => <span key={t}>{t}</span>)}
      </div>
      {note && <div className="note">{note}</div>}
    </div>
  );
}
