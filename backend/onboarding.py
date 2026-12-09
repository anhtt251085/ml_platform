# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Customer onboarding (round 19): the guided first-run flow, its per-user state, the board catalog in plain
language, one-click sample projects (synthetic demo data from the model pool's templates) and the first-model
summary (accuracy and RAM / flash / latency on the chosen board against that board's budget).

The flow is four steps: pick a board, get data (upload, record live or a sample), train a first model with small
defaults, see the results with next steps. Its state lives in the `onboarding` table, one row per user."""

from __future__ import annotations

import html
import re

from . import catalog, config, db, sai_engine

STEPS = ("board", "data", "train", "results")

# The first model: the smallest size, a short run without the small-data epoch extension, early stopping on. It
# trains in well under a minute on a laptop CPU for every sample; compile and verification add their own time.
FIRST_MODEL = {"sizes": ["tiny"], "epochs": 12, "goal": "balanced",
               "training": {"extend_small_data": False, "patience": 4, "qat": "off"}}
SAMPLE_WINDOWS_PER_CLASS = 150          # sample datasets: enough for a meaningful first model, fast to generate

# Board catalog in plain language. Numbers come from sai_engine.TARGETS (the budgets the platform plans against).
BOARD_TEXT = {
    "md6605": {"family": "Small RISC-V power-control MCU",
               "good_for": "Simple sensor models: gas sensing, motor current, small vibration and power-stage models.",
               "tradeoff": "Very little RAM: models must be tiny. Lowest cost and power."},
    "cortex-m7": {"family": "High-performance Arm Cortex-M7 MCU (NUCLEO-H753ZI)",
                  "good_for": "Audio (keyword spotting), larger vibration and activity models, several models at once.",
                  "tradeoff": "Plenty of headroom; higher cost and power than a small MCU."},
}

# Sample projects: one per use case the templates support, the headline ones first. Every sample is synthetic
# demo data (backend/synth.py) and says so in its name, its card and its dataset.
SAMPLES = [
    {"id": "vibration-bearing", "template_id": "bearing-fault", "title": "Vibration: bearing fault",
     "use_case": "Detect inner-race, outer-race and ball defects of a rolling bearing from a 3-axis accelerometer."},
    {"id": "keyword-spotting", "template_id": "kws", "title": "Audio: keyword spotting",
     "use_case": "Recognise a few spoken command words (yes, no, up, down) in 1 s of 16 kHz audio."},
    {"id": "gas-sensing", "template_id": "gas-sense", "title": "Gas sensing: odour classes",
     "use_case": "Tell clean air, ethanol, ammonia, CO and smoke apart from an 8-sensor metal-oxide array."},
    {"id": "vibration-anomaly", "template_id": "vibration-anomaly", "title": "Vibration: anomaly detection",
     "use_case": "Learn what a healthy machine sounds like and flag anything unusual; no fault history needed."},
    {"id": "motor-current", "template_id": "motor-current", "title": "Motor current: drive faults",
     "use_case": "Broken rotor bar, eccentricity and winding faults from the phase currents, no extra sensor."},
    {"id": "dc-arc-fault", "template_id": "dc-arc-fault", "title": "Power: DC arc fault",
     "use_case": "Spot series arcs in PV strings and DC buses from the current waveform."},
    {"id": "dcdc-fault", "template_id": "dcdc-fault", "title": "Power: DC/DC converter faults",
     "use_case": "Classify overload, short, open load and oscillation from output voltage and inductor current."},
    {"id": "battery-soh", "template_id": "battery-soh", "title": "Battery: state of health",
     "use_case": "Estimate a cell's state of health (%) from a load pulse (regression)."},
    {"id": "activity-imu", "template_id": "har-imu", "title": "Wearables: activity and falls",
     "use_case": "Walking, running, sitting, standing, stairs and falls from a 6-axis IMU."},
    {"id": "ecg-rhythm", "template_id": "ecg-rhythm", "title": "Health: ECG rhythm",
     "use_case": "Normal beats, PVCs, atrial fibrillation and noise from a single-lead ECG (pre-screening demo)."},
    {"id": "thermal-presence", "template_id": "thermal-presence", "title": "Building: thermal presence",
     "use_case": "Count people and detect falls on a 24x32 thermal array, without a camera."},
]
_BY_ID = {s["id"]: s for s in SAMPLES}


class OnboardingError(ValueError):
    pass


# ---- boards --------------------------------------------------------------------------------------------------------
def _kb(n):
    return None if n is None else round(n / 1024, 1)


def boards(farm: list[dict] | None = None) -> list[dict]:
    """The MCU targets with their RAM / flash / clock in plain language, the model budget the platform plans
    against, and how many board-farm boards of that target are online. Roadmap targets come last, not selectable."""
    out = []
    for tid in sai_engine.MCU_TARGETS:
        t = sai_engine.TARGETS[tid]
        b = t.get("budget") or {}
        txt = BOARD_TEXT.get(tid, {})
        online = [x for x in (farm or []) if x.get("target") == tid and x.get("online")]
        ram_budget = (b.get("workspace") or 0) + (b.get("stack") or 0)
        out.append({
            "id": tid, "name": t["name"], "family": txt.get("family") or t.get("core") or "",
            "core": t.get("core"), "clock_mhz": round(t["clock_hz"] / 1e6, 1) if t.get("clock_hz") else None,
            "ram_kb": _kb(t.get("ram_total")), "flash_kb": _kb(t.get("flash_total")),
            "model_ram_kb": _kb(ram_budget), "model_flash_kb": _kb(b.get("flash")),
            "budget": {"ram": ram_budget, "flash": b.get("flash")},
            "summary": (f"{_kb(t.get('ram_total')):g} KB RAM, {_kb(t.get('flash_total')):g} KB flash, "
                        f"{round(t['clock_hz'] / 1e6, 1):g} MHz. A model may use up to {_kb(ram_budget):g} KB of RAM "
                        f"and {_kb(b.get('flash')):g} KB of flash."),
            "good_for": txt.get("good_for", ""), "tradeoff": txt.get("tradeoff", ""),
            "farm_online": len(online), "farm_kinds": sorted({x.get("kind") or "" for x in online} - {""}),
            "selectable": True,
        })
    for r in sai_engine.ROADMAP_TARGETS:
        out.append({"id": r["id"], "name": r["name"], "family": "Coming soon", "selectable": False,
                    "summary": "On the roadmap: not available for training yet."})
    return out


def board_ok(target: str) -> bool:
    return target in sai_engine.MCU_TARGETS


# ---- samples ---------------------------------------------------------------------------------------------------------
def samples(templates: dict | None = None) -> list[dict]:
    """The sample projects whose template exists and generates synthetic data, with the template's facts."""
    tpls = templates if templates is not None else catalog.builtin()
    out = []
    for s in SAMPLES:
        t = tpls.get(s["template_id"])
        if not t or not t.get("synth"):
            continue
        inp = t.get("input") or {}
        out.append({**s, "synthetic": True, "icon": t.get("icon"), "template_name": t["name"], "task": t["task"],
                    "domain": t.get("domain"), "labels": t.get("labels") or [],
                    "boards": list(t.get("targets") or sai_engine.MCU_TARGETS),
                    "input": f"{inp.get('channels', 1)} channel(s) x "
                             + (f"{inp.get('height')}x{inp.get('width')}" if (inp.get("height") or 1) > 1
                                else f"{inp.get('width')} samples")
                             + (f" at {inp['sample_rate_hz']:g} Hz" if inp.get("sample_rate_hz") else ""),
                    "note": "Synthetic demo data: the pipeline and the resource numbers are real; the accuracy "
                            "says nothing about field accuracy."})
    return out


def sample(sid: str) -> dict:
    s = _BY_ID.get(sid)
    if not s:
        raise OnboardingError(f"unknown sample {sid}")
    return s


def find_sample_dataset(sid: str, org_id: str) -> dict | None:
    """The newest dataset this organisation made from the sample (reused on a second click)."""
    from . import store
    for d in store.datasets(org_id=org_id):
        if d.get("sample_id") == sid:
            return d
    return None


def project_body(template: dict, dataset_id: str, board: str | None, name: str) -> dict:
    """A first project: the FIRST_MODEL defaults on the chosen board plus the template's own boards (the platform
    selects among boards that fit; the results page reads the chosen board's numbers)."""
    targets = list(dict.fromkeys(([board] if board else []) + list(template.get("targets") or sai_engine.MCU_TARGETS)))
    targets = [t for t in targets if t in sai_engine.MCU_TARGETS] or list(sai_engine.MCU_TARGETS)
    return {"name": name[:120], "template_id": template["id"], "dataset_id": dataset_id, "targets": targets,
            "goal": FIRST_MODEL["goal"], "sizes": list(FIRST_MODEL["sizes"]), "epochs": FIRST_MODEL["epochs"],
            "training": dict(FIRST_MODEL["training"])}


# ---- per-user state ------------------------------------------------------------------------------------------------
DEFAULT = {"step": "board", "board": None, "template_id": None, "dataset_id": None, "sample_id": None,
           "project_id": None, "job_id": None, "dismissed": False, "completed": False}
FIELDS = set(DEFAULT)


def get_state(user_id: str) -> dict | None:
    with db.conn() as c:
        r = c.execute("SELECT state, created, updated FROM onboarding WHERE user_id=?", (user_id,)).fetchone()
    if not r:
        return None
    return {**DEFAULT, **(db.uj(r[0]) or {}), "created": r[1], "updated": r[2]}


def save_state(user_id: str, org_id: str | None, changes: dict) -> dict:
    """Merge `changes` into the user's state (insert on first save). Read-modify-write in one transaction."""
    bad = set(changes) - FIELDS
    if bad:
        raise OnboardingError(f"unknown onboarding field(s): {', '.join(sorted(bad))}")
    if "step" in changes and changes["step"] not in STEPS:
        raise OnboardingError(f"step must be one of {', '.join(STEPS)}")
    with db.conn() as c:
        r = c.execute("SELECT state FROM onboarding WHERE user_id=?", (user_id,)).fetchone()
        cur = {**DEFAULT, **((db.uj(r[0]) or {}) if r else {})}
        cur.update(changes)
        cur = {k: cur[k] for k in DEFAULT}
        if r:
            c.execute("UPDATE onboarding SET state=?, org_id=?, updated=? WHERE user_id=?",
                      (db.j(cur), org_id, db.now(), user_id))
        else:
            try:
                c.execute("INSERT INTO onboarding (user_id, org_id, state, created, updated) VALUES (?,?,?,?,?)",
                          (user_id, org_id, db.j(cur), db.now(), db.now()))
            except db.IntegrityError:        # a second request inserted first: theirs plus ours
                c.execute("UPDATE onboarding SET state=?, org_id=?, updated=? WHERE user_id=?",
                          (db.j(cur), org_id, db.now(), user_id))
    return get_state(user_id)


def should_show(state: dict | None, org_has_projects: bool) -> bool:
    """Shown to a new user until dismissed or completed. A user who never opened it, in an organisation that
    already has projects, is not new: they get the 'Getting started' link, not the takeover."""
    if state is None:
        return not org_has_projects
    return not state["dismissed"] and not state["completed"]


# ---- results ---------------------------------------------------------------------------------------------------------
def _budget(target: str) -> dict:
    b = sai_engine.TARGETS[target].get("budget") or {}
    return {"ram": (b.get("workspace") or 0) + (b.get("stack") or 0), "flash": b.get("flash")}


def _realtime_ms(template: dict) -> float | None:
    """Time between two model calls in streaming use: the window hop (or the whole input) at the sample rate."""
    inp = template.get("input") or {}
    rate = inp.get("sample_rate_hz")
    fe = template.get("frontend") or {}
    step = template.get("hop") or fe.get("raw_length") or template.get("window")
    if template.get("synth") == "thermal" and rate:          # one frame per call
        return round(1000.0 / rate, 3)
    return round(step / rate * 1000.0, 3) if rate and step else None


def _vs(value, budget):
    if value is None or not budget:
        return {"value": value, "budget": budget, "fraction": None, "fits": None}
    return {"value": value, "budget": budget, "fraction": round(value / budget, 4), "fits": value <= budget}


def _from_result(r: dict, target: str) -> dict | None:
    """The chosen board's numbers from a finished training: the selected model if it was built for that board,
    else the best plan of the same size on it (fitting first, then least RAM)."""
    sel = r.get("selected") or {}
    variants = r.get("variants") or []
    if sel.get("target") == target:
        c = sel
    else:
        v = next((x for x in variants if x.get("size") == sel.get("size")), variants[0] if variants else None)
        cands = [c for c in ((v or {}).get("plans") or {}).get("candidates", []) if c.get("target") == target]
        if not cands:
            return None
        c = min(cands, key=lambda x: (not x.get("fits"), x.get("ram") or 1e18))
    lat = c.get("latency") or {}
    return {"size": c.get("size") or sel.get("size"), "ram": c.get("ram"), "flash": c.get("flash"),
            "latency_ms": lat.get("ms"), "evidence": {"ram": c.get("workspace_evidence"),
                                                       "flash": c.get("flash_evidence"),
                                                       "latency": lat.get("evidence")},
            "fits_plan": c.get("fits"), "violations": c.get("violations") or [], "estimated": False,
            "selected_here": sel.get("target") == target}


def _estimate(job: dict, template: dict, dataset: dict | None, target: str) -> dict | None:
    """Without the compiler (the training finished but planning could not run): a rough estimate from the model's
    shape. RAM: input plus two activation buffers; flash: one byte per parameter (a lower bound: no code, no int32 biases);
    latency: MACs x the planning heuristic's cycles per MAC at the board's clock."""
    from . import archspec
    size = ((job.get("params") or {}).get("sizes") or ["tiny"])[0]
    layers = (template.get("variants") or {}).get(size)
    shape = (dataset or {}).get("shape")
    if layers is None or not shape:
        return None
    c, h, w = (int(v) for v in shape)
    task = template["task"]
    labels = (dataset or {}).get("labels") or template.get("labels") or []
    n_out = len(labels) if task == "classification" else 1 if task == "regression" else c * h * w
    try:
        spec = archspec.normalize({"input": {"channels": c, "height": h, "width": w}, "layers": layers,
                                   "outputs": n_out})
    except (archspec.SpecError, ValueError, TypeError):
        return None
    s = archspec.summary(spec)
    ram = int(s["input_bytes"] + 2 * s["peak_activation_bytes"])
    flash = int(s["weight_bytes_int8"])
    lat = sai_engine.latency(target, "fast", int(s["macs"]), None, None)
    return {"size": size, "ram": ram, "flash": flash, "latency_ms": lat["ms"],
            "evidence": {"ram": "estimate", "flash": "estimate", "latency": "heuristic"}, "fits_plan": None,
            "violations": [], "estimated": True, "selected_here": False,
            "macs": s["macs"], "params": s["params"]}


def _metric_from_series(job: dict) -> dict | None:
    """Validation accuracy (or loss) of the first training run, from the live training monitor."""
    best = None
    for m in job.get("metrics") or []:
        if not str(m.get("series", "")).startswith("train:"):
            continue
        if best is None or (m.get("val_loss") is not None and m["val_loss"] < (best.get("val_loss") or 1e18)):
            best = m
    if not best:
        return None
    if best.get("val_acc") is not None:
        return {"headline": "accuracy", "value": best["val_acc"], "basis": "validation split, float model"}
    return {"headline": "validation loss", "value": best.get("val_loss"), "basis": "validation split, float model",
            "lower_is_better": True}


def results(job: dict, template: dict, dataset: dict | None, target: str) -> dict:
    """Accuracy and the model's RAM / flash / latency on `target` against that board's budget, for a train job."""
    if not board_ok(target):
        raise OnboardingError(f"board must be one of {', '.join(sai_engine.MCU_TARGETS)}")
    status = job.get("status")
    r = job.get("result") if status == "succeeded" else None
    out = {"job_id": job["id"], "status": status, "progress": job.get("progress"), "stage": job.get("stage"),
           "error": job.get("error") if status == "failed" else None, "board": target,
           "board_name": sai_engine.TARGETS[target]["name"], "synthetic": bool((dataset or {}).get("synthetic")),
           "task": template["task"], "budget": _budget(target), "realtime_ms": _realtime_ms(template),
           "accuracy": None, "resources": None, "compiler": None}
    if r:
        ex = r.get("exact") or {}
        sel = r.get("selected") or {}
        v = next((x for x in r.get("variants") or [] if x.get("size") == sel.get("size")), {})
        out["accuracy"] = {"headline": ex.get("headline") or (v.get("int8") or {}).get("headline"),
                           "value": ex.get("value") if ex.get("value") is not None else (v.get("int8") or {}).get("value"),
                           "float": (v.get("float") or {}).get("value"), "int8": (v.get("int8") or {}).get("value"),
                           "basis": "test split, the deployed INT8 C program (bit-exact)"}
        out["resources"] = _from_result(r, target)
        out["compiler"] = "used"
        out["downloads"] = r.get("downloads") or []
    elif status in ("failed", "succeeded"):
        out["accuracy"] = _metric_from_series(job)
        out["resources"] = _estimate(job, template, dataset, target)
        out["compiler"] = "unavailable" if not sai_engine.available() else "failed"
    if out["resources"]:
        res = out["resources"]
        res["ram_vs_budget"] = _vs(res.get("ram"), out["budget"]["ram"])
        res["flash_vs_budget"] = _vs(res.get("flash"), out["budget"]["flash"])
        res["latency_vs_realtime"] = _vs(res.get("latency_ms"), out["realtime_ms"])
        res["fits"] = all(x["fits"] is not False for x in (res["ram_vs_budget"], res["flash_vs_budget"]))
    return out


# ---- the getting-started guide, served as HTML --------------------------------------------------------------------
GUIDE = config.ROOT / "docs" / "GETTING_STARTED.md"


def _inline(s: str) -> str:
    s = html.escape(s, quote=True)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?!\w)", r"<i>\1</i>", s)

    def link(m):
        text, href = m.group(1), html.unescape(m.group(2))
        if not re.match(r"^(#|/|https://)", href):           # relative / other schemes: shown as text
            return text
        return f'<a href="{html.escape(href, quote=True)}">{text}</a>'
    return re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, s)


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def guide_html(path=None) -> str:
    """docs/GETTING_STARTED.md as a standalone page: headings get ids (the app links to #sections), paragraphs,
    lists and code. Everything is escaped; links are kept only for in-page, same-site and https targets."""
    text = (path or GUIDE).read_text(encoding="utf-8")
    out, para, lst, code = [], [], None, None

    def flush():
        nonlocal para, lst
        if para:
            out.append(f"<p>{_inline(' '.join(para))}</p>")
            para = []
        if lst:
            out.append(f"<{lst[0]}>" + "".join(f"<li>{_inline(x)}</li>" for x in lst[1]) + f"</{lst[0]}>")
            lst = None
    for ln in text.splitlines():
        if code is not None:
            if ln.startswith("```"):
                out.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
                code = None
            else:
                code.append(ln)
            continue
        if ln.startswith("```"):
            flush()
            code = []
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m:
            flush()
            n, title = len(m.group(1)), m.group(2).strip()
            out.append(f'<h{n} id="{slug(title)}">{_inline(title)}</h{n}>')
            continue
        m = re.match(r"^\s*(?:([-*])|(\d+)\.)\s+(.*)$", ln)
        if m:
            kind = "ul" if m.group(1) else "ol"
            if para:
                flush()
            if lst and lst[0] != kind:
                flush()
            lst = lst or (kind, [])
            lst[1].append(m.group(3))
            continue
        if not ln.strip():
            flush()
            continue
        if lst and ln.startswith("  "):                # continuation of a list item
            lst[1][-1] += " " + ln.strip()
            continue
        if lst:
            flush()
        para.append(ln.strip())
    flush()
    body = "\n".join(out)
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>Getting started - {html.escape(config.BRAND_NAME)}</title>"
            "<link rel=\"stylesheet\" href=\"/style.css\"></head><body>"
            "<main class=\"main doc\" style=\"margin:0 auto;max-width:820px\">"
            "<p><a href=\"/#/\">&larr; Back to the app</a></p>" + body + "</main></body></html>")
