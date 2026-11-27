import { useEffect, useRef } from "react";
import embed from "vega-embed";
import type { TopLevelSpec } from "vega-lite";
import { cssVar, useColorScheme } from "../state/theme";

/** Text, grid and axes in the theme's ink (never series colours); the series colours live in the specs. */
function themeConfig() {
  const text = cssVar("--text-secondary");
  const ink = cssVar("--text-primary");
  const grid = cssVar("--border");
  return {
    background: "transparent",
    font: getComputedStyle(document.documentElement).fontFamily,
    view: { stroke: null },
    axis: {
      labelColor: text, titleColor: text, gridColor: grid, domainColor: grid, tickColor: grid,
      labelFontSize: 12, titleFontSize: 12, titleFontWeight: 500,
    },
    legend: { labelColor: text, titleColor: text, labelFontSize: 12, titleFontSize: 12, orient: "top" as const },
    text: { color: ink },
  };
}

export function VegaChart({ spec, label }: { spec: TopLevelSpec; label: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const scheme = useColorScheme();

  useEffect(() => {
    if (!ref.current) return;
    let live = true;
    let finalize: (() => void) | undefined;
    embed(ref.current, { ...spec, config: themeConfig() } as TopLevelSpec, { actions: false, renderer: "svg" }).then(
      (result) => {
        if (live) finalize = () => result.finalize();
        else result.finalize();
      },
      (e: unknown) => {
        if (live && ref.current) ref.current.textContent = `Chart failed to draw: ${String(e)}`;
      },
    );
    return () => {
      live = false;
      finalize?.();
    };
  }, [spec, scheme]);

  return <div ref={ref} className="vega-chart" role="figure" aria-label={label} />;
}
