import { useEffect, useRef } from "react";
import type { Charts, Population } from "../data/types";
import { FeatureCurves } from "./FeatureCurves";
import { ModelComparison } from "./ModelComparison";
import { SplitChart } from "./SplitChart";

interface Props {
  charts: Charts;
  population: Population;
  onClose: () => void;
}

/** The charts, sliding over from the right. Loaded on first open (Vega is large). Esc closes it. */
export default function Drawer({ charts, population, onClose }: Props) {
  const close = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    close.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="drawer" role="dialog" aria-label="Charts">
      <div className="drawer-head">
        <h2>Charts</h2>
        <button ref={close} type="button" className="close-button" onClick={onClose} aria-label="Close charts">
          ✕
        </button>
      </div>
      <SplitChart charts={charts} population={population} />
      <ModelComparison charts={charts} />
      <FeatureCurves charts={charts} population={population} />
    </div>
  );
}
