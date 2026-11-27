import { describe, expect, it } from "vitest";
import { MEASURES } from "../state/url";
import { BLUES, DIVERGING, NO_DATA_GRAY, colorFor, muted } from "./colors";

describe("colorFor", () => {
  it("colorFor returns no-data gray for null", () => {
    for (const m of MEASURES) expect(colorFor(m, null)).toBe(NO_DATA_GRAY);
  });

  it("colorFor clamps growth beyond 25–60%", () => {
    expect(colorFor("growth", 0.1)).toBe(colorFor("growth", 0.25));
    expect(colorFor("growth", 0.25)).toBe(BLUES[0]);
    expect(colorFor("growth", 0.9)).toBe(BLUES[BLUES.length - 1]);
    expect(colorFor("growth", 0.4)).not.toBe(colorFor("growth", 0.5));
  });

  it("puts a trait score of 0 at the gray midpoint and ±2.5 SD at the poles", () => {
    expect(colorFor("trait:affluence", 0)).toBe(DIVERGING[2]);
    expect(colorFor("trait:affluence", -4)).toBe(DIVERGING[0]);
    expect(colorFor("trait:detached_owned", 2.5)).toBe(DIVERGING[4]);
  });

  it("spaces prices on a log scale", () => {
    // $300k is the geometric midpoint of $100k–$900k, so it sits at the middle stop
    expect(colorFor("price", 300_000)).toBe(BLUES[3]);
  });
});

describe("muted", () => {
  it("grays a colour toward the surface", () => {
    expect(muted("#0d366b", "#ffffff")).not.toBe("#0d366b");
    expect(muted("#808080", "#808080")).toBe("#808080");
  });
});
