import type { Measure } from "./url";

export const MEASURE_LABELS: Record<Measure, string> = {
  growth: "Price growth 2020–24",
  price: "Typical price 2024",
  "trait:detached_owned": "Trait: detached & owned",
  "trait:affluence": "Trait: affluence",
  "trait:newer_long_commute": "Trait: newer, long commute",
  error: "Model error (LightGBM)",
};
