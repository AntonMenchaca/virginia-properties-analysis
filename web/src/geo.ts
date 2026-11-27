import type { Geometry } from "geojson";

export type BBox = [[number, number], [number, number]];

/** A polygon's or multipolygon's bounding box, as [[west, south], [east, north]]. */
export function bboxOf(geometry: Geometry): BBox {
  let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
  const visit = (c: unknown): void => {
    if (Array.isArray(c) && typeof c[0] === "number") {
      const [x, y] = c as number[];
      w = Math.min(w, x); e = Math.max(e, x); s = Math.min(s, y); n = Math.max(n, y);
    } else if (Array.isArray(c)) {
      c.forEach(visit);
    }
  };
  if ("coordinates" in geometry) visit(geometry.coordinates);
  return [[w, s], [e, n]];
}
