import type { SaleDetail } from "../data/types";
import { dollars } from "../format";
import type { Framing, SaleSummary } from "./summary";
import { Waterfall } from "./Waterfall";

interface Props {
  sale: SaleSummary;
  framing: Framing;
  countyName: string;
  detail?: SaleDetail;
  error?: string;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function vsActual(pred: number, actual: number): string {
  const d = ((pred - actual) / actual) * 100;
  const v = Math.abs(d).toFixed(1);
  return `(${d >= 0 ? "+" : "−"}${v}%)`;
}

function houseLine(d: SaleDetail): string {
  const parts = [d.propertyType];
  if (d.sqft !== null) parts.push(`${d.sqft.toLocaleString()} sqft`);
  if (d.beds !== null && d.baths !== null) parts.push(`${d.beds} bd / ${d.baths} ba`);
  if (d.yearBuilt !== null) parts.push(`built ${d.yearBuilt}`);
  parts.push(`sold ${MONTHS[Number(d.saleMonth.slice(5, 7)) - 1]} ${d.saleMonth.slice(0, 4)}`);
  return parts.join(" · ");
}

/** A clicked sale. The prices come from sales.bin and always show; the address, house and waterfall come
 * from the county's detail file, which may still be loading or may have failed. */
export function SalePanel({ sale, framing, countyName, detail, error }: Props) {
  const lgbm = sale.pred.lgbm[framing];
  const reg = sale.pred.regression[framing];
  return (
    <div className="sale-panel">
      <h2>{detail ? detail.address : `A 2024 sale in ${countyName}`}</h2>
      {detail && <p className="subtle">{houseLine(detail)}</p>}
      {!detail && !error && <p className="muted-text">Loading details…</p>}
      {error && <p className="note warn">Details unavailable right now ({error}); prices below are complete.</p>}

      <section>
        <h3>Price and predictions ({framing})</h3>
        <dl className="prices">
          <dt>Sold</dt>
          <dd><strong>{dollars(sale.actual)}</strong></dd>
          <dt>LightGBM</dt>
          <dd><strong>{dollars(lgbm)}</strong> <span className="interval">{vsActual(lgbm, sale.actual)}</span></dd>
          <dt>Regression</dt>
          <dd><strong>{dollars(reg)}</strong> <span className="interval">{vsActual(reg, sale.actual)}</span></dd>
        </dl>
      </section>

      {detail && detail.waterfall.length > 0 && (
        <section>
          <h3>Why LightGBM priced it there</h3>
          {framing === "forecast" && (
            <p className="note">Shown for the valuation prediction ({dollars(sale.pred.lgbm.valuation)}).</p>
          )}
          <Waterfall
            prediction={sale.pred.lgbm.valuation}
            steps={detail.waterfall}
            countyName={countyName}
            saleMonth={detail.saleMonth}
          />
        </section>
      )}
    </div>
  );
}
