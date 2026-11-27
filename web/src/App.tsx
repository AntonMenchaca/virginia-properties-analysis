import type { Map as MapLibreMap } from "maplibre-gl";
import { useCallback, useEffect, useState } from "react";
import { ControlsRow } from "./components/ControlsRow";
import { Legend } from "./components/Legend";
import { MapView } from "./components/MapView";
import { Panel } from "./components/Panel";
import { TopBar } from "./components/TopBar";
import { ZoomPresets } from "./components/ZoomPresets";
import { legendFor } from "./county/colors";
import { CountyLayer } from "./county/CountyLayer";
import { CountyPanel } from "./county/CountyPanel";
import { loadAll } from "./data/load";
import type { AppData } from "./data/types";
import { bboxOf } from "./geo";
import { useUrlState } from "./state/url";

export default function App() {
  const [data, setData] = useState<AppData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [map, setMap] = useState<MapLibreMap | null>(null);
  const [state, update] = useUrlState();
  const onMap = useCallback((m: MapLibreMap | null) => setMap(m), []);

  useEffect(() => {
    loadAll().then(setData, (e: unknown) => setError(String(e)));
  }, []);

  const panels = data?.countyPanels[state.population];
  const county = state.view === "counties" && state.selected ? panels?.[state.selected] : undefined;

  const showCountySales = (fips: string) => {
    const feature = data?.counties.features.find((f) => f.properties.id === fips);
    update({ view: "sales", selected: undefined, zoom: undefined });
    if (feature && map) map.fitBounds(bboxOf(feature.geometry), { padding: 40, duration: 800 });
  };

  return (
    <div className="app">
      <TopBar view={state.view} onView={(view) => update({ view, selected: undefined })} />
      <ControlsRow view={state.view} measure={state.measure} population={state.population} onChange={update} />
      {error && <p className="status" role="alert">Couldn't load the data: {error}</p>}
      {!error && !data && <p className="status">Loading…</p>}
      {data && panels && (
        <main className="main">
          <MapView zoom={state.zoom} onMap={onMap}>
            <ZoomPresets zoom={state.zoom} onZoom={(zoom) => update({ zoom })} />
            {map && (
              <CountyLayer
                map={map}
                counties={data.counties}
                zips={data.zips}
                panels={panels}
                zipValues={data.zipValues[state.population]}
                measure={state.measure}
                showFills={state.view === "counties"}
                selected={state.view === "counties" ? state.selected : undefined}
                onSelect={(selected) => update({ selected })}
              />
            )}
            {state.view === "counties" && <Legend {...legendFor(state.measure)} />}
          </MapView>
          <Panel>
            {county && state.selected && (
              <CountyPanel
                county={county}
                population={state.population}
                onShowSales={() => showCountySales(state.selected as string)}
              />
            )}
          </Panel>
        </main>
      )}
    </div>
  );
}
