import { useEffect, useState } from "react";
import { DATA_BASE, loadSaleDetail } from "../data/load";
import type { SaleDetail } from "../data/types";

interface State {
  key: string;
  detail?: SaleDetail;
  error?: string;
}

/** The clicked sale's detail, from its county's file (fetched once per county). */
export function useSaleDetail(fips: string | undefined, row: number | undefined): { detail?: SaleDetail; error?: string } {
  const key = `${fips}|${row}`;
  const [state, setState] = useState<State>({ key: "" });

  useEffect(() => {
    if (fips === undefined || row === undefined) return;
    let live = true;
    loadSaleDetail(DATA_BASE, fips).then(
      (list) => {
        if (!live) return;
        const detail = list.find((d) => d.row === row);
        setState(detail ? { key, detail } : { key, error: "not in the county's detail file" });
      },
      (e: unknown) => live && setState({ key, error: e instanceof Error ? e.message : String(e) }),
    );
    return () => {
      live = false;
    };
  }, [fips, row, key]);

  // a result for a previous click isn't shown for this one
  return state.key === key ? { detail: state.detail, error: state.error } : {};
}
