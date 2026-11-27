import { useEffect, useState } from "react";
import { ControlsRow } from "./components/ControlsRow";
import { MapView } from "./components/MapView";
import { Panel } from "./components/Panel";
import { TopBar } from "./components/TopBar";
import { ZoomPresets } from "./components/ZoomPresets";
import { loadAll } from "./data/load";
import type { AppData } from "./data/types";
import { useUrlState } from "./state/url";

export default function App() {
  const [data, setData] = useState<AppData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [state, update] = useUrlState();

  useEffect(() => {
    loadAll().then(setData, (e: unknown) => setError(String(e)));
  }, []);

  return (
    <div className="app">
      <TopBar view={state.view} onView={(view) => update({ view, selected: undefined })} />
      <ControlsRow view={state.view} measure={state.measure} population={state.population} onChange={update} />
      {error && <p className="status" role="alert">Couldn't load the data: {error}</p>}
      {!error && !data && <p className="status">Loading…</p>}
      {data && (
        <main className="main">
          <MapView counties={data.counties} zoom={state.zoom}>
            <ZoomPresets zoom={state.zoom} onZoom={(zoom) => update({ zoom })} />
          </MapView>
          <Panel />
        </main>
      )}
    </div>
  );
}
