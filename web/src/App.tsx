import { useEffect, useState } from "react";
import { loadAll } from "./data/load";
import type { AppData } from "./data/types";

// Placeholder until the layout lands: proves the data loads in the browser.
export default function App() {
  const [data, setData] = useState<AppData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadAll().then(setData, (e: unknown) => setError(String(e)));
  }, []);

  if (error) return <p role="alert">Couldn't load the data: {error}</p>;
  if (!data) return <p>Loading…</p>;
  return (
    <p>
      {data.counties.features.length} counties, {data.sales.manifest.n.toLocaleString()} sales loaded.
    </p>
  );
}
