// Exercise the offline file, export and all views. Requires Playwright and Edge or Chrome.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const { pathToFileURL } = require("node:url");
const root = path.resolve(__dirname, "..");
const target = pathToFileURL(path.join(root, "index.html")).href;
const dir = path.resolve(process.argv[2] || "runs/qa-" + Date.now());
fs.mkdirSync(dir, { recursive: true });
const options = { headless: true, args: ["--disable-background-networking", "--disable-gpu"] };
if (process.env.BROWSER_PATH) options.executablePath = process.env.BROWSER_PATH;
else options.channel = "msedge";
async function run() {
  const b = await chromium.launch(options);
  try {
    const p = await b.newPage({ acceptDownloads: true });
    p.setDefaultTimeout(4000);
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("request", (r) => {
      if (/^https?:/.test(r.url())) errors.push(r.url());
    });
    p.on("console", (e) => {
      if (e.type() === "error") errors.push(e.text());
    });
    let tests = 0;
    const view = async (id) => {
      await p.locator('button[data-page="' + id + '"]').click();
      await p.locator('button[data-page="' + id + '"][aria-current]').waitFor();
    };
    const check = async () => {
      const s = await p.evaluate(() => ({
        overflow: document.documentElement.scrollWidth - innerWidth,
        invalid: /undefined|NaN|Infinity|__PAYLOAD__|\[object Object\]/.test(document.body.innerText),
        missing: !document.querySelector("h1") || ![...document.querySelectorAll("main h2")].length,
        controls: [...document.querySelectorAll("button,select")].filter(
          (e) => e.offsetWidth && e.getBoundingClientRect().right > innerWidth + 1,
        ).length,
      }));
      assert.deepEqual(s, { overflow: 0, invalid: false, missing: false, controls: 0 });
      assert.deepEqual(errors, []);
      tests++;
    };
    const download = async (selector, name) => {
      const pending = p.waitForEvent("download");
      await p.locator(selector).click();
      const d = await pending;
      const out = path.join(dir, name);
      await d.saveAs(out);
      assert(fs.statSync(out).size > 30);
      return out;
    };
    for (const width of [1360, 1024, 768, 390, 320]) {
      await p.setViewportSize({ width, height: 1000 });
      await p.goto(target);
      await p.reload();
      if (errors.length) throw Error(errors.join(" | "));
      const keys = await p.locator("nav button").evaluateAll((a) => a.map((b) => b.dataset.page));
      assert(keys.length >= 3);
      for (const lang of ["en", "zh"]) {
        if (lang === "zh") await p.locator("#lang").click();
        for (const k of keys) {
          await view(k);
          await check();
          if ([1360, 390].includes(width)) {
            await p.screenshot({
              path: path.join(dir, [width, lang, k].join("-") + ".png"),
              fullPage: true,
            });
          }
          if (width === 1360 && lang === "en") {
            if (await p.locator("#export").count()) {
              const csv = await download("#export", k + ".csv");
              const s = fs.readFileSync(csv, "utf8");
              assert(!s.includes("undefined") && !s.includes("[object Object]"));
              assert(s.trim().split("\n").length > 1);
            }
          }
        }
      }
    }
    await p.setViewportSize({ width: 1270, height: 980 });
    await p.goto(target);
    await p.reload();
    for (const k of await p.locator("nav button").evaluateAll((a) => a.map((b) => b.dataset.page))) {
      await view(k);
      const controls = await p.evaluate(() =>
        [
          ...document.querySelectorAll(
            "main button[data-key]:not(:disabled),main select[data-key] option",
          ),
        ].map((el) => [
          el.dataset.key || el.parentElement.dataset.key,
          el.dataset.val || el.value,
          el.tagName === "OPTION",
        ]),
      );
      for (const [key, v, select] of controls) {
        if (select) await p.locator('select[data-key="' + key + '"]').selectOption(v);
        else {
          const a = p.locator('button[data-key="' + key + '"][data-val="' + v + '"]');
          if ((await a.count()) && (await a.isEnabled())) await a.click();
        }
        await check();
      }
    }
    p.setDefaultTimeout(18000);
    await p.goto(target);
    await p.reload();
    const saved = await download("#downloadModel", "model.par3");
    const source = JSON.parse(fs.readFileSync(path.join(root, "results", "portable.json"), "utf8"));
    const example = source.models.find((m) => m.id === "pen-4096-refined-221");
    assert.equal(fs.readFileSync(saved).toString("base64"), example.base64);
    const originalPoint = await p.evaluate(() => sample[0]);
    const next = (originalPoint + 1) % 101;
    await p.locator('[data-point="0"]').fill(String(next));
    await p.locator('[data-point="0"]').press("Tab");
    assert.equal(await p.evaluate(() => sample[0]), next);
    await p.locator("#reset").click();
    assert.equal(await p.evaluate(() => sample[0]), originalPoint);
    await p.locator('button[data-key="dataset"][data-val="optical"]').click();
    const pixel = await p.evaluate(() => sample.findIndex((i) => i !== state.stamp));
    const originalPixel = await p.evaluate((i) => sample[i], pixel);
    await p.locator('[data-pixel="' + pixel + '"]').click();
    assert(await p.evaluate((i) => sample[i] === state.stamp, pixel));
    await p.locator("#reset").click();
    assert.equal(await p.evaluate((i) => sample[i], pixel), originalPixel);
    await check();
    const { execFileSync } = require("node:child_process");
    const python = process.env.PYTHON || "python";
    const py = [
      "from parity.evaluate import locked, RESULTS, load",
      "from parity.codec import decode",
      "from parity.metrics import unpack",
      "import base64, json",
      "locked(RESULTS)",
      "X={k:load(k, 'test').raw for k in ['pen','optical']}",
      "catalog=json.loads((RESULTS/'portable.json').read_text(encoding='utf8'))",
      "raw=b''.join(decode(unpack(m)).scores(X[m['dataset']]).astype('<f8').tobytes() for m in catalog['models'])",
      "print(base64.b64encode(raw).decode())",
    ];
    const ref = Buffer.from(
      execFileSync(python, ["-c", py.join("\n")], {
        cwd: root,
        encoding: "utf8",
        maxBuffer: 4e6,
      }).trim(),
      "base64",
    );
    const vals = await p.evaluate(() =>
      D.models.flatMap((r) => {
        const f = compiled(r).predict;
        return Array.from({ length: D.data[r.dataset].count }, (_, i) => f(datum(r.dataset, i).row));
      }),
    );
    assert.equal(vals.length, 127080);
    assert.equal(ref.length, 8 * vals.length);
    let peak = 0;
    for (let j = 0; j < vals.length; j++) {
      const v = ref.readDoubleLE(8 * j);
      assert.equal(vals[j] > 0, v > 0);
      peak = Math.max(peak, Math.abs(v - vals[j]));
    }
    assert(peak < 1e-7);
    const flips = await p.evaluate(() => {
      let valid = 0;
      for (const w of D.witnesses) {
        const a = datum("optical", w.row),
          f = compiled(pick(D.models, w.method, "optical", 4096)).predict;
        const b = [...w.example].map((ch) => parseInt(ch, 17));
        if (
          a.digit !== w.digit ||
          b.some((x, i) => Math.abs(x - a.row[i]) > 1) ||
          f(b) > 0 === f(a.row) > 0
        )
          throw Error("Invalid flip");
        valid++;
      }
      return valid;
    });
    assert.equal(flips, 807);
    console.log(
      vals.length,
      "labels matched. Max score delta",
      peak,
      ". Verified",
      flips,
      "flips and both editors.",
    );
    assert.deepEqual(errors, []);
    console.log(
      "Passed",
      tests,
      "view/control checks, two languages, five widths and CSV export. No external requests.",
    );
  } finally {
    await b.close();
  }
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
