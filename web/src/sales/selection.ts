import type { Population, Sales } from "../data/types";

/** The selected sale, if it still makes sense: it must exist and belong to the population on show
 * (switching population would otherwise leave a stale panel for a dot that's no longer drawn). */
export function nextSelection(selected: string | undefined, population: Population, sales: Sales): string | undefined {
  if (selected === undefined) return undefined;
  const row = Number(selected);
  if (!Number.isInteger(row) || row < 0 || row >= sales.manifest.n) return undefined;
  const pop = sales.manifest.populations[sales.columns.population_index[row]];
  return pop === population ? selected : undefined;
}
