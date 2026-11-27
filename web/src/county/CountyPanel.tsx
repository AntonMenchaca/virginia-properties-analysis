import type { CountyPanel as CountyPanelData, Population } from "../data/types";
import { dollars, pct, pctRange } from "../format";
import { Sparkline } from "./Sparkline";

const SOURCE_TEXT = {
  "mostly own": "mostly its own estimate",
  blend: "a blend of its own estimate and its PDC's",
  "mostly PDC": "mostly its PDC's figure",
} as const;

interface Props {
  county: CountyPanelData;
  population: Population;
  onShowSales: () => void;
}

function Growth({ county }: { county: CountyPanelData }) {
  const g = county.growth;
  if (g.value === null) return <p className="muted-text">No growth figure.</p>;
  const figure = (
    <p className="headline-number">
      <strong>{pct(g.value)}</strong>{" "}
      {g.lo !== null && g.hi !== null && <span className="interval">{pctRange(g.lo, g.hi)}</span>}
    </p>
  );
  if (g.source === "no estimate") {
    return (
      <>
        <p className="note">No estimate of its own (not enough sales); showing the {county.pdc}'s figure.</p>
        {figure}
      </>
    );
  }
  return (
    <>
      {figure}
      <p className="note">
        {SOURCE_TEXT[g.source]} (weight {g.weight?.toFixed(2)})
      </p>
    </>
  );
}

export function CountyPanel({ county, population, onShowSales }: Props) {
  const e = county.model_error;
  const maxShap = Math.max(...county.drivers.map((d) => d.mean_abs_shap), 1e-9);
  return (
    <div className="county-panel">
      <h2>{county.name}</h2>
      <p className="subtle">
        {county.pdc} · {county.n.toLocaleString()} sales 2020–24 · {population}
      </p>

      <section>
        <h3>Price growth 2020 → 2024</h3>
        <Growth county={county} />
        {county.index && <Sparkline index={county.index} />}
      </section>

      <section>
        <h3>Typical home</h3>
        {county.typical_price_2024 !== null ? (
          <p className="headline-number">
            <strong>{dollars(county.typical_price_2024)}</strong>
            <span className="subtle"> median 2024 sale</span>
            {county.typical_price_2020 !== null && (
              <span className="subtle"> (2020: {dollars(county.typical_price_2020)})</span>
            )}
          </p>
        ) : (
          <p className="muted-text">No 2024 sales to take a median from.</p>
        )}
      </section>

      <section>
        <h3>Model error here</h3>
        {e && e.lgbm !== null ? (
          <>
            <p className="headline-number">
              <strong>{pct(e.lgbm)}</strong>
              {e.statewide_lgbm !== null && <span className="subtle"> (statewide {pct(e.statewide_lgbm)})</span>}
            </p>
            <p className="note">
              LightGBM, median miss on 2024 sales (valuation)
              {e.regression !== null && <>; regression {pct(e.regression)}</>}
            </p>
            {e.low_n && <p className="note warn">Too few sales here ({e.n}) to trust this figure.</p>}
          </>
        ) : (
          <p className="muted-text">No 2024 test sales here.</p>
        )}
      </section>

      {county.drivers.length > 0 && (
        <section>
          <h3>What sets prices here</h3>
          <p className="note">
            How much each moves a sale's price here, typically (LightGBM). Blue: raises prices here on average;
            orange: lowers them.
          </p>
          <ul className="drivers">
            {county.drivers.map((d) => (
              <li key={d.feature}>
                <span className="driver-name">{d.feature}</span>
                <span className="driver-bar-track">
                  <span
                    className={`driver-bar ${d.mean_shap >= 0 ? "up" : "down"}`}
                    style={{ width: `${(d.mean_abs_shap / maxShap) * 100}%` }}
                  />
                </span>
                <span className="driver-value">±{pct(Math.expm1(d.mean_abs_shap), 0)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <button type="button" className="link-button" onClick={onShowSales}>
        Show this county's sales →
      </button>
    </div>
  );
}
