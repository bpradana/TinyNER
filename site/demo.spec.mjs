import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
test("local inference matches Python", async ({ page }) => {
  const requests = [];
  page.on("request", (r) => requests.push(r));
  page.on("console", (msg) => {
    if (msg.type() === "error") console.log(msg.text());
  });
  page.on("pageerror", console.error);
  await page.goto("./");
  await expect(page.locator("mark")).toHaveCount(4, { timeout: 20000 });
  for (const width of [320, 360, 375, 430, 768, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    if (width <= 800) {
      const sizes = await page
        .locator("#samples button")
        .evaluateAll((buttons) =>
          buttons.map((button) => [
            button.offsetWidth,
            button.offsetHeight,
            button.scrollWidth,
          ]),
        );
      for (const [w, h, content] of sizes) {
        expect(Math.abs(w - sizes[0][0])).toBeLessThanOrEqual(1);
        expect(h).toBeGreaterThanOrEqual(44);
        expect(content).toBeLessThanOrEqual(w);
      }
    }
    if (width === 375 || width === 1440)
      await page.screenshot({
        path: "test-results/preview-" + width + ".png",
        fullPage: true,
      });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBe(width);
  }
  const extra = [
    "🧭 Éka Straße\nRizky Pratama bekerja di Bandung.",
    "Jakarta. ".repeat(161) + "Contact Emma Wilson at emma@example.org.",
    "<img src=x onerror=alert(1)>",
  ];
  for (const name of ["base", "small", "nano"]) {
    await page
      .getByRole("button", { name: new RegExp("^" + name + "$", "i") })
      .click();
    const examples = ["manual", "regressions"].flatMap(
      (s) =>
        JSON.parse(readFileSync("../releases/" + name + "/" + s + ".json"))
          .examples,
    );
    const live = JSON.parse(
      execFileSync(
        "python3",
        [
          "-c",
          `import sys,json,dataclasses
from tinyner.runtime import Runtime
model=Runtime('../releases/${name}', portable=True)
print(json.dumps([dict(input=t,predictions=[dataclasses.asdict(e) for e in model.extract(t)]) for t in json.load(sys.stdin)]))`,
        ],
        { input: JSON.stringify([...examples.map((e) => e.input), ...extra]) },
      ),
    );
    for (const { input, predictions } of live) {
      await page.locator("textarea").fill(input);
      await page.locator("#run").click();
      await expect(page.locator("#status")).toContainText(name);
      expect(
        await page.locator("mark").evaluateAll((ms) =>
          ms.map((m) => ({
            text: m.firstChild.textContent,
            start: +m.dataset.start,
            end: +m.dataset.end,
            type: m.dataset.type,
          })),
        ),
      ).toEqual(predictions);
    }
  }
  await page.locator("#clear").click();
  await expect(page.locator("#run")).toBeDisabled();
  for (const req of requests) {
    expect(req.method()).toBe("GET");
    expect(req.url()).toMatch(
      /^http:\/\/127\.0\.0\.1:4173\/tinyner\/[\w./-]*$/,
    );
  }
});
