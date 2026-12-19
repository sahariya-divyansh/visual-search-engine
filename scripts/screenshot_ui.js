// Take the README screenshot of the web UI with a headless browser (Playwright).
//
// Start the server first (`make serve`), then:
//   node scripts/screenshot_ui.js --image data/instance_queries/0365.jpg --pick pottedplant --verify
//
// --pick clicks the proposal whose label starts with that word; without it the UI's
// default (the first proposal) is searched.
const { chromium } = require("playwright");
const { mkdirSync } = require("node:fs");
const { dirname } = require("node:path");
const { parseArgs } = require("node:util");

const { values: args } = parseArgs({
  options: {
    url: { type: "string", default: "http://127.0.0.1:8000" },
    image: { type: "string" },
    pick: { type: "string" },
    verify: { type: "boolean", default: false },
    out: { type: "string", default: "assets/ui.jpg" },
  },
});
if (!args.image) throw new Error("--image is required");
async function main() {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1360, height: 860 }, deviceScaleFactor: 2 });
  await page.goto(args.url);
  await page.waitForFunction(() => document.getElementById("status").textContent.length > 0);
  if (args.verify) await page.check("#verify");

  let searched = page.waitForResponse("**/api/search");
  await page.setInputFiles("#file", args.image);
  await searched;

  if (args.pick) {
    // A click selects the smallest proposal under the cursor (app.js), so look for a point
    // inside the wanted box that no smaller proposal covers.
    const target = await page.evaluate((pick) => {
      const p = proposals.find((q) => q.label.startsWith(pick));
      if (!p) return { error: `no proposal labelled ${pick}; got ${proposals.map((q) => q.label).join(", ")}` };
      const area = (b) => (b[2] - b[0]) * (b[3] - b[1]);
      const fractions = [0.5, 0.35, 0.65, 0.2, 0.8, 0.1, 0.9];
      for (const fy of fractions) {
        for (const fx of fractions) {
          const x = p.box[0] + fx * (p.box[2] - p.box[0]), y = p.box[1] + fy * (p.box[3] - p.box[1]);
          const under = proposals.filter((q) => x >= q.box[0] && x <= q.box[2] && y >= q.box[1] && y <= q.box[3]);
          if (under.every((q) => q === p || area(q.box) > area(p.box))) return { x, y };
        }
      }
      return { error: `every point of the ${pick} box is covered by a smaller proposal` };
    }, args.pick);
    if (target.error) throw new Error(target.error);
    const [x0, y0, s] = await page.$eval("#canvas", (c) => {
      const r = c.getBoundingClientRect();
      return [r.x, r.y, r.width / c.width];
    });
    searched = page.waitForResponse("**/api/search");
    await page.mouse.click(x0 + target.x * s, y0 + target.y * s);
    await searched;
  }

  await page.waitForFunction(() => {
    const imgs = [...document.querySelectorAll("#results .card img")];
    return imgs.length > 0 && imgs.every((i) => i.complete);
  });
  mkdirSync(dirname(args.out), { recursive: true });
  await page.screenshot({ path: args.out, ...(/\.jpe?g$/i.test(args.out) ? { quality: 85 } : {}) });
  await browser.close();
  console.log(`wrote ${args.out}`);
}

main().catch((e) => {
  console.error(e.message);
  process.exit(1);
});
