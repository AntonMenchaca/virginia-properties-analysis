import type { Map as MapLibreMap } from "maplibre-gl";
import { Suspense, lazy, useCallback, useEffect, useMemo, useState } from "react";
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
import { SalePanel } from "./sales/SalePanel";
import { populationSales } from "./sales/SalesLayer";
import { salesLegend } from "./sales/salesColors";
import { SalesOverlay } from "./sales/SalesOverlay";
import { nextSelection } from "./sales/selection";
import { saleSummary } from "./sales/summary";
import { useSaleDetail } from "./sales/useSaleDetail";
import type { UrlState } from "./state/url";
import { useUrlState } from "./state/url";

const MODEL_LABEL = { lgbm: "LightGBM", regression: "Regression" } as const;

// Vega is large; the drawer and its charts load on first open, keeping the first view fast
const Drawer = lazy(() => import("./charts/Drawer"));

export default function App() {
  const [data, setData] = useState<AppData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [map, setMap] = useState<MapLibreMap | null>(null);
  const [state, update] = useUrlState();
  const onMap = useCallback((m: MapLibreMap | null) => setMap(m), []);
  const [chartsOpen, setChartsOpen] = useState(false);
  const [zoomRequest, setZoomRequest] = useState(0);
  const closeCharts = useCallback(() => setChartsOpen(false), []);

  useEffect(() => {
    loadAll().then(setData, (e: unknown) => setError(String(e)));
  }, []);

  const inSales = state.view === "sales";
  const panels = data?.countyPanels[state.population];
  const countyNames = useMemo(
    () => Object.fromEntries(Object.entries(panels ?? {}).map(([fips, p]) => [fips, p.name])),
    [panels],
  );
  const ps = useMemo(() => (data ? populationSales(data.sales, state.population) : null), [data, state.population]);

  // a sale link that's stale or from the other population opens with nothing selected
  const saleRow = inSales && data ? nextSelection(state.selected, state.population, data.sales) : undefined;
  useEffect(() => {
    if (data && inSales && state.selected !== undefined && saleRow === undefined) update({ selected: undefined });
  }, [data, inSales, state.selected, saleRow, update]);

  const sale = data && saleRow !== undefined ? saleSummary(data.sales, Number(saleRow)) : undefined;
  const { detail, error: detailError } = useSaleDetail(sale?.fips, sale?.row);
  const county = !inSales && state.selected ? panels?.[state.selected] : undefined;

  const onControls = (patch: Partial<UrlState>) => {
    if (patch.population && data && inSales) {
      update({ ...patch, selected: nextSelection(state.selected, patch.population, data.sales) });
    } else {
      update(patch);
    }
  };

  const showCountySales = (fips: string) => {
    const feature = data?.counties.features.find((f) => f.properties.id === fips);
    update({ view: "sales", selected: undefined, zoom: undefined });
    if (feature && map) map.fitBounds(bboxOf(feature.geometry), { padding: 40, duration: 800 });
  };

  return (
    <div className="app">
      <TopBar view={state.view} onView={(view) => update({ view, selected: undefined })} onCharts={() => setChartsOpen(true)} />
      <ControlsRow state={state} onChange={onControls} />
      {error && <p className="status" role="alert">Couldn't load the data: {error}</p>}
      {!error && !data && <p className="status">Loading…</p>}
      {data && panels && ps && (
        <main className="main">
          <MapView zoom={state.zoom} zoomRequest={zoomRequest} onMap={onMap}>
            <ZoomPresets
              zoom={state.zoom}
              onZoom={(zoom) => {
                update({ zoom });
                setZoomRequest((n) => n + 1);
              }}
            />
            {map && (
              <CountyLayer
                map={map}
                counties={data.counties}
                zips={data.zips}
                panels={panels}
                zipValues={data.zipValues[state.population]}
                measure={state.measure}
                showFills={!inSales}
                selected={!inSales ? state.selected : undefined}
                onSelect={(selected) => update({ selected })}
              />
            )}
            {map && inSales && (
              <SalesOverlay
                map={map}
                sales={data.sales}
                ps={ps}
                countyNames={countyNames}
                colorBy={state.colorBy}
                model={state.model}
                framing={state.framing}
                selected={saleRow}
                onSelect={(selected) => update({ selected })}
              />
            )}
            <Legend
              {...(inSales ? salesLegend(state.colorBy, MODEL_LABEL[state.model], state.framing) : legendFor(state.measure))}
            />
          </MapView>
          <Panel empty={inSales ? "Click a sale to see why it was priced the way it was." : "Click a county to see its details."}>
            {county && state.selected ? (
              <CountyPanel
                county={county}
                population={state.population}
                onShowSales={() => showCountySales(state.selected as string)}
              />
            ) : sale ? (
              <SalePanel
                sale={sale}
                framing={state.framing}
                countyName={countyNames[sale.fips] ?? sale.fips}
                detail={detail}
                error={detailError}
              />
            ) : undefined}
          </Panel>
          {chartsOpen && (
            <Suspense fallback={<div className="drawer"><p className="status">Loading charts…</p></div>}>
              <Drawer charts={data.charts} population={state.population} onClose={closeCharts} />
            </Suspense>
          )}
        </main>
      )}
    </div>
  );
}
