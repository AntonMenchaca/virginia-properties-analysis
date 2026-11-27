import { describe, expect, it } from "vitest";
import { DEFAULT_STATE, parseUrlState, toSearch } from "./url";
import type { UrlState } from "./url";

describe("parseUrlState", () => {
  it("parseUrlState falls back to defaults", () => {
    expect(parseUrlState("")).toEqual(DEFAULT_STATE);
    expect(DEFAULT_STATE).toEqual({
      view: "counties", measure: "growth", population: "Single Family", zoom: "state",
      colorBy: "price", model: "lgbm", framing: "valuation",
    });
    const bad = parseUrlState("?view=table&measure=rainfall&population=Condos&zoom=moon&selected=999&color=red&model=gpt&framing=x");
    expect(bad).toEqual(DEFAULT_STATE);
  });

  it("drops a selection that doesn't fit the view", () => {
    expect(parseUrlState("?view=counties&selected=51680").selected).toBe("51680");
    expect(parseUrlState("?view=counties&selected=5168").selected).toBeUndefined();
    expect(parseUrlState("?view=counties&selected=12").selected).toBeUndefined();
    expect(parseUrlState("?view=sales&selected=12").selected).toBe("12");
    expect(parseUrlState("?view=sales&selected=-3").selected).toBeUndefined();
  });

  it("keeps valid values", () => {
    expect(parseUrlState("?view=sales&measure=trait:affluence&population=All+types&zoom=nova&color=error&model=regression&framing=forecast")).toEqual({
      view: "sales", measure: "trait:affluence", population: "All types", zoom: "nova",
      colorBy: "error", model: "regression", framing: "forecast",
    });
  });
});

describe("toSearch", () => {
  it("toSearch round-trips", () => {
    const states: UrlState[] = [
      DEFAULT_STATE,
      { ...DEFAULT_STATE, measure: "error", population: "All types", zoom: "hampton", selected: "51810" },
      { ...DEFAULT_STATE, view: "sales", zoom: "richmond", selected: "157807", colorBy: "error", framing: "forecast" },
    ];
    for (const s of states) expect(parseUrlState(toSearch(s))).toEqual(s);
  });

  it("leaves defaults out of the URL", () => {
    expect(toSearch(DEFAULT_STATE)).toBe("");
    expect(toSearch({ ...DEFAULT_STATE, zoom: "nova" })).toBe("?zoom=nova");
  });
});
