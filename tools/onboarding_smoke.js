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
   results (estimates when the server has no compiler) and finishes. Round 20: the in-app tours (first visit,
   keyboard, Esc, Done, remembered on the server, replay from "Take the tour" at phone width; no horizontal scroll),
   and the Onboarding tab of the Admin page with the funnel this run produced. Exit code 0 when every check passed. */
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

// ---- round 20: in-app tours and the onboarding analytics view ----------------------------------------------------
const TOUR_PAGES = [["#/boards", "boards"], ["#/automl", "automl"], ["#/studio", "studio"]];

async function viewShot(page, name) {         // the tour card is fixed to the viewport: a viewport screenshot shows it
  const f = path.join(OUT, `${name}.png`);
  await page.screenshot({ path: f });
  return f;
}

async function tourState(page) {
  return (await (await page.request.get(`${BASE}/api/tours`)).json()).tours;
}

async function tourStep(page) {
  return (await page.textContent(".tour-pop .tour-h")).replace(/\s+/g, " ").trim();
}

async function checkTourOpen(page, label, id) {
  await page.waitForSelector(".tour-pop h2#tour-t", { timeout: 10000 });
  check(await page.evaluate(() => !!(document.activeElement && document.activeElement.closest(".tour-pop"))), `${label} ${id} tour: focus moves into the tour card`);
  check(await page.getAttribute(".tour-pop", "role") === "dialog" && !!(await page.getAttribute(".tour-pop", "aria-labelledby")), `${label} ${id} tour: a labelled dialog`);
  // the page stays usable: the highlight ring takes no clicks
  const free = await page.evaluate(() => {
    const ring = document.querySelector(".tour-ring");
    if (!ring || ring.hidden) return true;
    const r = ring.getBoundingClientRect();
    const x = r.left + r.width / 2, y = Math.min(r.top + 12, window.innerHeight - 4);
    const e = document.elementFromPoint(x, y);
    return !!e && !e.closest(".tour-ring");
  });
  check(free, `${label} ${id} tour: the highlighted element can still be clicked`);
  await noHorizontalScroll(page, `${label} ${id} tour`);
}

async function runToursFirstVisit(page, label) {
  // a user's first visit starts the page's tour by itself; how it ends is remembered on the server
  await page.goto(`${BASE}/#/boards`);
  await checkTourOpen(page, label, "boards");
  const first = await tourStep(page);
  check(/1 of 4/.test(first), `boards tour skips the step whose button this role does not have (${first})`);
  await viewShot(page, `${label}-tour-boards-1`);
  await page.keyboard.press("ArrowRight");
  await page.waitForFunction(() => /2 of/.test(document.querySelector(".tour-pop .tour-h").textContent));
  await page.keyboard.press("ArrowLeft");
  await page.waitForFunction(() => /1 of/.test(document.querySelector(".tour-pop .tour-h").textContent));
  check(true, "boards tour: arrow keys move next and back");
  for (let i = 0; i < 8 && await page.locator(".tour-pop [data-tg='next']").count(); i++) await page.click(".tour-pop [data-tg='next']");
  await viewShot(page, `${label}-tour-boards-last`);
  await page.click(".tour-pop [data-tg='done']");
  await page.waitForSelector(".tour-pop", { state: "detached" });
  check((await tourState(page)).boards.status === "completed", "boards tour: Done is remembered as completed");

  await page.goto(`${BASE}/#/automl`);
  await checkTourOpen(page, label, "automl");
  await viewShot(page, `${label}-tour-automl-1`);
  await page.keyboard.press("Escape");
  await page.waitForSelector(".tour-pop", { state: "detached" });
  check((await tourState(page)).automl.status === "dismissed", "automl tour: Esc closes it and is remembered as dismissed");

  await page.goto(`${BASE}/#/studio`);
  await checkTourOpen(page, label, "studio");
  await page.click(".tour-pop [data-tg='next']");
  await viewShot(page, `${label}-tour-studio-2`);
  await page.click(".tour-pop [data-tg='close']");
  await page.waitForSelector(".tour-pop", { state: "detached" });

  // seen once: not shown again on the next visit
  await page.goto(`${BASE}/#/data`);
  await page.goto(`${BASE}/#/boards`);
  await page.waitForSelector("#farm-boards");
  await page.waitForTimeout(1500);
  check(await page.locator(".tour-pop").count() === 0, "a finished tour does not start again by itself");
}

async function runToursReplay(page, label) {
  // "Take the tour" next to Help replays it (here at phone width: the card docks at the bottom)
  for (const [hash, id] of TOUR_PAGES) {
    await page.goto(`${BASE}/${hash}`);
    await page.waitForSelector(`#main [data-tour='${id}']`);
    await page.waitForTimeout(700);                      // past the first-visit check
    if (await page.locator(".tour-pop").count() === 0) await page.click(`#main [data-tour='${id}']`);
    await checkTourOpen(page, label, id);
    await page.keyboard.press("ArrowRight");
    await page.waitForTimeout(300);
    await noHorizontalScroll(page, `${label} ${id} tour step 2`);
    await viewShot(page, `${label}-tour-${id}`);
    await page.keyboard.press("Escape");
    await page.waitForSelector(".tour-pop", { state: "detached" });
  }
  // from Getting started: the link opens the page and starts its tour
  await page.goto(`${BASE}/#/start`);
  await page.click("#main .page-h [data-tour='automl']");
  await page.waitForURL(/#\/automl$/);
  await checkTourOpen(page, label, "automl (from Getting started)");
  await page.keyboard.press("Escape");
}

async function checkAnalytics(page, label) {
  // the organisation admin's Onboarding tab: the funnel this run walked through, and the user's own progress
  const r = await (await page.request.get(`${BASE}/api/admin/onboarding`)).json();
  const by = Object.fromEntries(r.steps.map((s) => [s.event, s.users]));
  check(["shown", "started", "board", "data", "train_started", "train_finished", "results_viewed", "finished"].every((k) => by[k] === 1),
    `funnel: every step reached once (${JSON.stringify(by)})`);
  check(r.by_board.length === 1 && r.by_board[0].key === BOARD && r.by_data[0].key === `sample: ${SAMPLE}`, "funnel: by board and by sample");
  check(r.users_progress && r.users_progress.some((u) => u.furthest === "finished" && u.trained), "funnel: the user's progress for their admin");
  const csv = await page.request.get(`${BASE}/api/admin/onboarding/export`);
  check(csv.ok() && csv.headers()["content-type"].startsWith("text/csv") && (await csv.text()).includes("funnel,train_finished,1"), "funnel CSV export");
  await page.goto(`${BASE}/#/admin`);
  await page.waitForSelector("button.tab[data-t='onboarding']");
  await page.click("button.tab[data-t='onboarding']");
  await page.waitForSelector("table.funnel tbody tr");
  check(await page.locator("table.funnel tbody tr").count() === 8, "admin Onboarding tab shows the funnel");
  await page.waitForTimeout(300);
  await noHorizontalScroll(page, `${label} admin onboarding`);
  await shot(page, `${label}-admin-onboarding`);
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
        if (["automl", "boards", "studio"].includes(name)) {    // the first visit starts the page's tour by itself
          check(await page.waitForSelector(".tour-pop", { timeout: 8000 }).then(() => true).catch(() => false), `${name}: its tour starts on the first visit`);
        }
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
      // tours: forget the starts of the empty-state visits above, then walk them as a first visit
      for (const [, id] of TOUR_PAGES) await page.request.put(`${BASE}/api/tours`, { data: { tour: id, status: "new" } });
      await runToursFirstVisit(page, label);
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
      await runToursReplay(page, label);
      await checkAnalytics(page, label);
    }
    await ctx.close();
  }
  {                                                     // the Onboarding tab at desktop width
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 });
    const page = await ctx.newPage();
    page.on("pageerror", (e) => errors.push(`admin: ${e.message}`));
    await signIn(page, who);
    await page.waitForSelector("h1");
    await checkAnalytics(page, "desktop");
    await ctx.close();
  }
  check(errors.length === 0, `no page errors${errors.length ? ": " + errors.join(" | ") : ""}`);
  await browser.close();
  console.log(fails.length ? `\n${fails.length} check(s) failed` : "\nall checks passed");
  process.exit(fails.length ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(2); });
