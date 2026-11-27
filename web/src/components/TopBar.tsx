import { VIEWS } from "../state/url";
import type { View } from "../state/url";

const VIEW_LABELS: Record<View, string> = { counties: "Counties", sales: "Sales" };

interface Props {
  view: View;
  onView: (v: View) => void;
  onCharts: () => void;
}

export function TopBar({ view, onView, onCharts }: Props) {
  return (
    <header className="topbar">
      <h1>Virginia housing 2020–24</h1>
      <span className="spacer" />
      <div className="segmented" role="group" aria-label="View">
        {VIEWS.map((v) => (
          <button key={v} type="button" aria-pressed={view === v} onClick={() => onView(v)}>
            {VIEW_LABELS[v]}
          </button>
        ))}
      </div>
      <button type="button" className="charts-button" onClick={onCharts}>Charts ▸</button>
    </header>
  );
}
