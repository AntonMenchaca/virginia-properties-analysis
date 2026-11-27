import { PRESETS } from "../state/presets";
import { ZOOMS } from "../state/url";
import type { ZoomPreset } from "../state/url";

export function ZoomPresets({ zoom, onZoom }: { zoom?: ZoomPreset; onZoom: (z: ZoomPreset) => void }) {
  return (
    <div className="presets" role="group" aria-label="Zoom to">
      {ZOOMS.map((z) => (
        <button key={z} type="button" aria-pressed={zoom === z} onClick={() => onZoom(z)}>
          {PRESETS[z].label}
        </button>
      ))}
    </div>
  );
}
