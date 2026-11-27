import { decodeSales } from "./sales";
import type {
  AppData, Boundaries, ByPopulation, Charts, CountyPanel, SaleDetail, SaleDetailFile, SalesManifest, ZipValue,
} from "./types";

export const DATA_BASE: string = import.meta.env.VITE_DATA_BASE ?? "/data";

async function fetchOk(url: string): Promise<Response> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res;
}

async function json<T>(url: string): Promise<T> {
  return (await fetchOk(url)).json() as Promise<T>;
}

/** Everything the first view needs. Sale details load later, per county, on click. */
export async function loadAll(base: string = DATA_BASE): Promise<AppData> {
  const [counties, zips, countyPanels, zipValues, charts, manifest, salesBuf] = await Promise.all([
    json<Boundaries>(`${base}/counties.geojson`),
    json<Boundaries>(`${base}/zips.geojson`),
    json<ByPopulation<CountyPanel>>(`${base}/county_panels.json`),
    json<ByPopulation<ZipValue>>(`${base}/zip_values.json`),
    json<Charts>(`${base}/charts.json`),
    json<SalesManifest>(`${base}/sales.json`),
    fetchOk(`${base}/sales.bin`).then((r) => r.arrayBuffer()),
  ]);
  return { counties, zips, countyPanels, zipValues, charts, sales: { manifest, columns: decodeSales(salesBuf, manifest) } };
}

export function expandSaleDetail(file: SaleDetailFile): SaleDetail[] {
  const { features, types, houses, sales } = file;
  return sales.row.map((row, i) => {
    const h = sales.house[i];
    return {
      row,
      address: houses.address[h],
      propertyType: types[houses.type[h]],
      sqft: houses.sqft[h],
      beds: houses.beds[h],
      baths: houses.baths[h],
      yearBuilt: houses.year_built[h],
      saleMonth: `2024-${String(sales.month[i]).padStart(2, "0")}`,
      waterfall: sales.waterfall[i].map(([pos, hundreds]) => ({
        label: pos >= 0 ? features[pos] : `${-pos} smaller`,
        dollars: hundreds * 100,
      })),
    };
  });
}

const detailCache = new Map<string, Promise<SaleDetail[]>>();

/** One county's sale details, fetched once; a failed fetch is forgotten so a later click retries. */
export function loadSaleDetail(base: string, fips: string): Promise<SaleDetail[]> {
  const key = `${base}/sale_detail/${fips}.json`;
  let p = detailCache.get(key);
  if (!p) {
    p = json<SaleDetailFile>(key).then(expandSaleDetail);
    p.catch(() => detailCache.delete(key));
    detailCache.set(key, p);
  }
  return p;
}
