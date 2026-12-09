#!/usr/bin/env node
// Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
/* Browser smoke test of customer onboarding (round 19): a new organisation's first run, end to end, at desktop and
   phone width. Not part of pytest (it needs Chromium and a running server).

   Start a server, then run (Node with the `playwright` package):
     SAI_PLATFORM_DATA=$(mktemp -d) SAI_PLATFORM_ADMIN_EMAIL=admin@x.test SAI_PLATFORM_ADMIN_PASSWORD=admin-pass-123 \
       uvicorn backend.app:app --port 8765 &
     BASE_URL=http://127.0.0.1:8765 ADMIN_EMAIL=admin@x.test ADMIN_PASSWORD=admin-pass-123 OUT=/tmp/onb \
       node tools/onboarding_smoke.js

   It creates an organisation and an admin user in it, screenshots the empty states of the main pages, then walks
   the guide: lands on Getting started, picks a board with the keyboard, takes a sample, trains, waits for the
   results (estimates when the server has no compiler) and finishes. Exit code 0 when every check passed. */
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

const BASE = process.env.BASE_URL || "http://127.0.0.1:8765";
const OUT = process.env.OUT || "onboarding-shots";
const SAMPLE = process.env.SAMPLE || "gas-sensing";
const BOARD = process.env.BOARD || "md6605";
const TRAIN_TIMEOUT_MS = +(process.env.TRAIN_TIMEOUT_S || 900) * 1000;
fs.mkdirSync(OUT, { recursive: true });

const fails = [];
const check = (ok, what) => { console.log(`${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) fails.push(what); };

async function adminSetup(request) {
  const login = await request.post(`${BASE}/api/auth/login`, { data: { email: process.env.ADMIN_EMAIL, password: process.env.ADMIN_PASSWORD } });
  if (!login.ok()) throw new Error(`admin login failed: ${login.status()} ${await login.text()}`);
  const h = { Authorization: `Bearer ${(await login.json()).token}` };
  const tag = Math.random().toString(16).slice(2, 8);
  const org = await (await request.post(`${BASE}/api/admin/orgs`, { headers: h, data: { name: `Onboarding smoke ${tag}`, tier: "professional" } })).json();
  const email = `new-${tag}@onboarding-${tag}.test`, password = "password-123";
  const u = await request.post(`${BASE}/api/admin/users`, { headers: h, data: { email, name: "New customer", role: "admin", password, org_id: org.id } });
  if (!u.ok()) throw new Error(`user create failed: ${u.status()} ${await u.text()}`);
  return { email, password };
}

async function signIn(page, who) {
  await page.goto(`${BASE}/#/`);
  await page.fill("#le", who.email);
  await page.fill("#lp", who.password);
  await page.click('#lf button[type="submit"]');
}

async function shot(page, name) {
  const f = path.join(OUT, `${name}.png`);
  await page.screenshot({ path: f, fullPage: true });
  return f;
}

async function noHorizontalScroll(page, what) {
  const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  check(over <= 1, `${what}: no horizontal page scroll (overflow ${over}px)`);
}

(async () => {
  const browser = await chromium.launch();
  const ctxApi = await browser.newContext();
  const who = await adminSetup(ctxApi.request);
  const errors = [];
  for (const [label, viewport] of [["desktop", { width: 1280, height: 900 }], ["phone", { width: 390, height: 844 }]]) {
    const ctx = await browser.newContext({ viewport, deviceScaleFactor: 1 });
    const page = await ctx.newPage();
    page.on("pageerror", (e) => errors.push(`${label}: ${e.message} ${(e.stack || "").split("\n").slice(1, 3).join(" ")} at ${page.url()}`));
    page.on("console", (m) => { if (m.type() === "error" && !/status of 40[149]/.test(m.text())) errors.push(`${label}: ${m.text()}`); });
    await signIn(page, who);
    if (label === "desktop") {
      // a brand-new user lands on the guide
      await page.waitForSelector("h1:has-text('Getting started')", { timeout: 15000 });
      check(page.url().endsWith("#/start"), "new user is taken to #/start");
      check(await page.locator("ol.steps.onb li[aria-current='step']").count() === 1, "stepper marks the current step");
      await shot(page, `${label}-01-board`);
      // empty states of the main pages, each with a primary action and a guide link
      for (const [hash, name] of [["#/data", "data"], ["#/projects", "projects"], ["#/automl", "automl"], ["#/boards", "boards"], ["#/studio", "studio"], ["#/packages", "packages"], ["#/jobs", "jobs"], ["#/admin", "admin"]]) {
        await page.goto(`${BASE}/${hash}`);
        if (name === "admin") { await page.waitForSelector("button.tab[data-t='users']"); await page.click("button.tab[data-t='users']"); }
        await page.waitForSelector("#main .page-h", { timeout: 20000 });
        await page.waitForSelector("#main .empty-state, #main .callout.info:has(a[href^='/docs/getting-started'])", { timeout: 8000 }).catch(() => {});
        const help = await page.locator(`a[href^="/docs/getting-started#"]`).count();
        const es = await page.locator(".empty-state, .callout.info:has(a[href^='/docs/getting-started'])").count();
        check(help > 0, `${name}: links to the getting-started guide`);
        if (name !== "boards" || await page.locator(".empty-state").count()) check(es > 0, `${name}: empty state with help`);
        await shot(page, `${label}-empty-${name}`);
      }
      const doc = await ctx.request.get(`${BASE}/docs/getting-started`);
      check(doc.ok() && (await doc.text()).includes('id="sample-projects"'), "the guide is served with section anchors");
      await page.goto(`${BASE}/docs/getting-started#boards`);
      await shot(page, `${label}-guide`);
      // step 1 with the keyboard: focus the first radio, arrow to the board, continue
      await page.goto(`${BASE}/#/start`);
      await page.waitForSelector("input[name='board']");
      await page.focus("input[name='board']");
      await page.keyboard.press(BOARD === (await page.locator("input[name='board']").first().getAttribute("value")) ? "Space" : "ArrowDown");
      check(await page.locator(`input[name='board'][value='${BOARD}']`).isChecked(), "board chosen with the keyboard");
      await page.click("#obnext");
      await page.waitForSelector("h2:has-text('Get data')");
      await shot(page, `${label}-02-data`);
      // step 2: one-click sample (double click: the server makes one dataset)
      const btn = page.locator(`[data-sample='${SAMPLE}']`);
      await btn.dblclick();
      await page.waitForSelector("h2:has-text('Train a first model')", { timeout: 60000 });
      check(await page.locator("text=synthetic demo data").count() > 0, "sample data is labelled synthetic");
      const ds = await (await ctx.request.get(`${BASE}/api/datasets`)).json();
      check(ds.filter((d) => d.sample_id === SAMPLE).length === 1, "double click made one sample dataset");
      await shot(page, `${label}-03-train`);
      // step 3: train
      const t0 = Date.now();
      await page.click("#obtrain");
      await page.waitForSelector("#objob [role='progressbar']", { timeout: 15000 });
      await shot(page, `${label}-03b-training`);
      await page.waitForSelector("h2:has-text('Your first model on')", { timeout: TRAIN_TIMEOUT_MS });
      console.log(`     trained in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
      check(await page.locator(".kpi:has-text('RAM') .meter").count() === 1, "results: RAM against the board budget");
      check(await page.locator(".kpi:has-text('Flash') .meter").count() === 1 || await page.locator(".kpi:has-text('Flash'):has-text('not measured on this server')").count() === 1,
        "results: flash against the board budget (or why it is unknown)");
      check(await page.locator(".nexts .next").count() === 4, "results: next steps");
      await shot(page, `${label}-04-results`);
    } else {
      for (const [hash, name, wait] of [["#/start", "results", "h2:has-text('Your first model on')"], ["#/projects", "projects", "#samples"], ["#/", "dashboard", "h1"]]) {
        await page.goto(`${BASE}/${hash}`);
        await page.waitForSelector(wait, { timeout: 20000 });
        // not "networkidle": API answers carry Cache-Control: no-store, and Chromium then never reports the page idle
        await page.waitForLoadState("load");
        await page.waitForTimeout(800);   // let the page finish its follow-up renders
        await noHorizontalScroll(page, `phone ${name}`);
        await shot(page, `${label}-${name}`);
      }
      await page.goto(`${BASE}/#/start`);
      await page.waitForSelector("h2:has-text('Your first model on')");
      await page.click("#obback");                    // back to step 3, 2, 1 on the phone
      await page.waitForSelector("h2:has-text('Train a first model')");
      await noHorizontalScroll(page, "phone train step");
      await shot(page, `${label}-train`);
      await page.click("#obback");
      await page.waitForSelector("h2:has-text('Get data')");
      await noHorizontalScroll(page, "phone data step");
      await shot(page, `${label}-data`);
      await page.click("#obback");
      await page.waitForSelector("h2:has-text('Which board')");
      await noHorizontalScroll(page, "phone board step");
      await shot(page, `${label}-board`);
      // finish: back on results, press Finish; the guide is no longer shown on the dashboard
      await page.request.put(`${BASE}/api/onboarding`, { data: { step: "results" } });
      await page.goto(`${BASE}/#/data`);
      await page.goto(`${BASE}/#/start`);
      await page.waitForSelector("#obdone");
      await page.click("#obdone");
      await page.waitForURL(/#\/projects$/);
      const ob = await (await page.request.get(`${BASE}/api/onboarding`)).json();
      check(ob.state.completed === true && ob.show === false, "Finish completes the guide");
      await page.goto(`${BASE}/#/`);
      await page.waitForSelector("h1");
      check(await page.locator(".onb-banner").count() === 0, "no guide banner after finishing");
    }
    await ctx.close();
  }
  check(errors.length === 0, `no page errors${errors.length ? ": " + errors.join(" | ") : ""}`);
  await browser.close();
  console.log(fails.length ? `\n${fails.length} check(s) failed` : "\nall checks passed");
  process.exit(fails.length ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(2); });
