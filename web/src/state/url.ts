import { useCallback, useEffect, useState } from "react";
import { POPULATIONS } from "../data/types";
import type { Population } from "../data/types";

// The page's view lives in the URL query, so a slide can link straight to a view.

export const VIEWS = ["counties", "sales"] as const;
export type View = (typeof VIEWS)[number];

export const MEASURES = [
  "growth", "price", "trait:affluence", "trait:detached_owned", "trait:newer_long_commute", "error",
] as const;
export type Measure = (typeof MEASURES)[number];

export const ZOOMS = ["state", "nova", "hampton", "richmond"] as const;
export type ZoomPreset = (typeof ZOOMS)[number];

export interface UrlState {
  view: View;
  measure: Measure;
  population: Population;
  /** A county FIPS in the counties view, a row of sales.bin in the sales view. */
  selected?: string;
  zoom?: ZoomPreset;
}

export const DEFAULT_STATE: UrlState = { view: "counties", measure: "growth", population: "Single Family", zoom: "state" };

function oneOf<T extends string>(allowed: readonly T[], value: string | null, fallback: T): T {
  return value !== null && (allowed as readonly string[]).includes(value) ? (value as T) : fallback;
}

const SELECTION_FORMAT: Record<View, RegExp> = { counties: /^51\d{3}$/, sales: /^\d+$/ };

/** Reads the query; anything unknown or malformed falls back to its default rather than breaking the map. */
export function parseUrlState(search: string): UrlState {
  const q = new URLSearchParams(search);
  const view = oneOf(VIEWS, q.get("view"), DEFAULT_STATE.view);
  const state: UrlState = {
    view,
    measure: oneOf(MEASURES, q.get("measure"), DEFAULT_STATE.measure),
    population: oneOf(POPULATIONS, q.get("population"), DEFAULT_STATE.population),
    zoom: oneOf(ZOOMS, q.get("zoom"), "state"),
  };
  const selected = q.get("selected");
  if (selected !== null && SELECTION_FORMAT[view].test(selected)) state.selected = selected;
  return state;
}

/** The query for a state, leaving defaults out so shared links stay short. */
export function toSearch(s: UrlState): string {
  const q = new URLSearchParams();
  if (s.view !== DEFAULT_STATE.view) q.set("view", s.view);
  if (s.measure !== DEFAULT_STATE.measure) q.set("measure", s.measure);
  if (s.population !== DEFAULT_STATE.population) q.set("population", s.population);
  if (s.zoom && s.zoom !== DEFAULT_STATE.zoom) q.set("zoom", s.zoom);
  if (s.selected !== undefined) q.set("selected", s.selected);
  const str = q.toString();
  return str ? `?${str}` : "";
}

/** URL-backed state: read once on load, written back (replaceState, so Back leaves the page) on change. */
export function useUrlState(): [UrlState, (patch: Partial<UrlState>) => void] {
  const [state, setState] = useState<UrlState>(() => parseUrlState(window.location.search));

  useEffect(() => {
    const url = `${window.location.pathname}${toSearch(state)}${window.location.hash}`;
    window.history.replaceState(null, "", url);
  }, [state]);

  const update = useCallback((patch: Partial<UrlState>) => setState((s) => ({ ...s, ...patch })), []);
  return [state, update];
}
