import { expect, test } from "@playwright/test";

// Runs against the made-up fixture data (e2e/make-fixtures.mjs): Alpha County covers the map's centre and
// has a sale at its own centre; Beta has no growth estimate; Gamma's sale detail file is missing.

const panel = (page: import("@playwright/test").Page) => page.getByRole("complementary", { name: "Details" });

test("county view, sales view and charts drawer", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));

  await page.goto("/");
  await expect(page.locator(".maplibregl-canvas")).toBeVisible();
  await expect(page.getByLabel("Legend: Price growth 2020–24")).toBeVisible();

  // switch the measure: the legend follows
  await page.getByLabel("Show").selectOption("price");
  await expect(page.getByLabel("Legend: Typical price 2024 (median sale)")).toBeVisible();

  // click a county: its panel shows its growth, and the URL records the selection
  await page.waitForTimeout(500); // the county layer is added once the map style has loaded
  await page.locator(".map").click();
  await expect(panel(page).getByRole("heading", { name: "Alpha County" })).toBeVisible();
  await expect(panel(page).getByText("45.0%")).toBeVisible();
  await expect(page).toHaveURL(/selected=51001/);

  // to Sales, zoomed to Alpha; the sale at its centre is now at the map's centre
  await panel(page).getByRole("button", { name: /Show this county's sales/ }).click();
  await expect(page).toHaveURL(/view=sales/);
  await page.waitForTimeout(1500); // the zoom animation
  await page.locator(".map").click();
  await expect(panel(page).getByRole("heading", { name: "100 Example Rd, Exampletown, VA 20000" })).toBeVisible();
  await expect(panel(page).getByText("Why LightGBM priced it there")).toBeVisible();
  await expect(panel(page).getByText("= $263k")).toBeVisible(); // 250,000 × 1.05

  // the charts drawer
  await page.getByRole("button", { name: /Charts/ }).click();
  const drawer = page.getByRole("dialog", { name: "Charts" });
  await expect(drawer.getByText("What a price is made of")).toBeVisible();
  await expect(drawer.locator(".vega-chart svg").first()).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(drawer).toHaveCount(0);

  expect(errors).toEqual([]);
});

test("a county without its own estimate shows its PDC's figure", async ({ page }) => {
  await page.goto("/?selected=51003");
  await expect(panel(page).getByText(/No estimate of its own/)).toBeVisible();
  await expect(panel(page).getByText("37.0%")).toBeVisible();
});

test("a sale whose detail file is missing still shows its prices", async ({ page }) => {
  await page.goto("/?view=sales&selected=2"); // row 2 is in Gamma, which has no detail file
  await expect(panel(page).getByText(/Details unavailable/)).toBeVisible();
  await expect(panel(page).getByText("$290k")).toBeVisible(); // sold: 250,000 + 2 × 20,000
});

test("a malformed link falls back to the default view", async ({ page }) => {
  await page.goto("/?view=table&measure=rainfall&selected=abc");
  await expect(page.getByLabel("Legend: Price growth 2020–24")).toBeVisible();
  await expect(panel(page).getByText("Click a county to see its details.")).toBeVisible();
});
