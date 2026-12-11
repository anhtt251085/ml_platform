# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: AutoML engine."""

from __future__ import annotations

from pathlib import Path
from fastapi import Depends, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel
import numpy as np
from .. import approvals, archspec, auth, boards, commercial, config, data, db, features, opgaps, pipeline, sai_engine, store
from ..web import _approval_call, _bad, _busy, _one_start, _job, _strip_paths, app
from .projects import ProjectIn, project_create
from .datasets import _ds

# ---- AutoML engine ------------------------------------------------------------------------------------------------
@app.get("/api/automl/capabilities")
def automl_capabilities(u: dict = Depends(auth.require("research"))):
    from .. import automl_bridge
    eng = automl_bridge.engine()
    return {"engine": eng.__version__, **eng.capabilities(), "sai": sai_engine.available()}


class AutoMLIn(BaseModel):
    dataset_id: str
    preset: str = "smoke"
    models: list[str] | None = None
    deployable_only: bool = True
    targets: list[str] = []
    constraints: dict = {}
    max_trials: int | None = None
    max_minutes: float | None = None
    seeds: list[int] = [17]
    primary_metric: str | None = None
    sampler: str = "tpe"
    scheduler: str | None = None              # none | median | asha (N4)
    objectives: list[str] = []                # extra objectives: ram_bytes, flash_bytes, latency_ms (N2)
    pick: str = "primary"                     # primary | pareto_knee
    quantization: str = "ptq"                 # none | ptq | qat (N3)
    qat: str | None = None                    # round 18: auto (INT8 loses > qat_min_drop) | always | off
    qat_min_drop: float | None = None         # auto threshold in metric units (0.01 = 1 point of accuracy)
    qat_epochs: int | None = None             # QAT fine-tune epochs (default 3)
    front_end: dict = {}                      # {"window": [...], "decimate": [...]} (N5)
    anomaly_far: float = 0.01                 # target false-alarm rate per window (N6 / N7)
    ensemble: bool = False                    # resource-aware post-hoc ensemble (X2)
    distill: bool = False                     # teacher -> deployable student distillation (X1)
    warm_start: int = 0                       # configurations from this organisation's past studies (X6)
    advisor: bool = False                     # rule-based advisor proposes search settings, recorded (L3)
    int4: bool = False                        # also report simulated INT4 weights (research only, L6)
    augment: bool = False                     # train on field-perturbed copies (noise, drift, speed, physics)
    robust_select: bool = False               # select on the mean of clean + field-perturbed validation scores
    horizon: int | None = None                # forecasting (time-series datasets): steps ahead
    season: int | None = None                 # forecasting: season length in steps (12 for monthly data)
    context: int | None = None                # forecasting: history the global models read
    pin: dict = {}                            # fixed values per candidate: {"minirocket": {"features": 840}}
    # custom architectures searched next to the built-in families (backend/automl_spec): library ids, model-pool
    # template sizes [{"template": id, "size": "small"}] (Studio-published ones too), inline [{"name", "layers"}]
    architectures: list[str] = []
    templates: list[dict] = []
    custom_specs: list[dict] = []
    arch_structure: bool = True               # also search their depth / kernel sizes / dilation (not only width)


class AutoMLPreviewIn(BaseModel):
    dataset_id: str
    targets: list[str] = []
    constraints: dict = {}
    models: list[str] | None = None
    deployable_only: bool = True


@app.post("/api/automl/preview")
def automl_preview(body: AutoMLPreviewIn, u: dict = Depends(auth.require("research"))):
    """Before a study starts: the candidate families it would try (defaults-stage order and configuration), each
    with its pre-screen board fit and an accuracy prior from the benchmark (backend/automl_preview)."""
    import math
    import shutil
    import tempfile

    from .. import automl_bridge, automl_preview as ap
    d = _ds(body.dataset_id, u)
    try:                                      # shapes and classes from meta.json: the samples are never read here
        h, task = automl_bridge.light_handle(body.dataset_id, d)
    except (ValueError, data.DataError) as e:
        _bad(automl_bridge.scrub(e))
    cons = {k: v for k, v in (body.constraints or {}).items() if v}
    bad = [k for k, v in cons.items() if k not in ("max_ram_bytes", "max_flash_bytes", "max_latency_ms", "max_params")
           or not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0]
    if bad:
        raise HTTPException(400, f"constraints: unknown or not a positive number: {', '.join(map(str, bad))[:200]}")
    models = list(dict.fromkeys(body.models)) if body.models else None      # each candidate once
    if models and len(models) > automl_bridge.LIMITS["models"]:
        raise HTTPException(400, f"models: at most {automl_bridge.LIMITS['models']}")
    targets = list(dict.fromkeys(t for t in body.targets if t in sai_engine.MCU_TARGETS))
    base = config.DATA_DIR / "automl_preview" / str(u.get("org_id") or "default")
    base.mkdir(parents=True, exist_ok=True)
    wd = Path(tempfile.mkdtemp(prefix="pv_", dir=base))   # one directory per request, removed after it
    try:
        return ap.preview(h, task, targets, cons, models, body.deployable_only, workdir=wd)
    finally:
        shutil.rmtree(wd, ignore_errors=True)


@app.post("/api/automl/studies")
def automl_start(body: AutoMLIn, u: dict = Depends(auth.require("research"))):
    from .. import automl_bridge
    d = _ds(body.dataset_id, u)
    try:                                      # the task from meta.json: the samples are read by the job, not here
        h, task = automl_bridge.light_handle(body.dataset_id, d)
    except (ValueError, data.DataError) as e:
        _bad(automl_bridge.scrub(e))
    if body.preset not in ("smoke", "standard", "thorough"):
        raise HTTPException(400, "preset: smoke, standard or thorough")
    targets = list(dict.fromkeys(t for t in body.targets if t in sai_engine.MCU_TARGETS))
    if body.models:
        body.models = list(dict.fromkeys(body.models))
    # round 21: bounds that hold for every plan (the plan's own bounds clamp further below)
    bad = automl_bridge.check_request(body.model_dump())
    if bad:
        raise HTTPException(400, "; ".join(bad)[:800])
    commercial.check_automl(u)                    # studies per month of the plan
    body.max_trials, body.max_minutes, body.seeds = commercial.automl_bounds(u, body.max_trials, body.max_minutes,
                                                                             body.seeds)
    p = body.model_dump()
    p["targets"] = targets
    p["_drafts"] = auth.has(u, "studio")          # draft model-pool templates: Model Studio only
    try:
        automl_bridge.engine().validate(automl_bridge.study_config("job_validation", {**p, "_org": u["org_id"], "_template": store.template(d.get("template") or "") or {}}, task))
        customs, skipped = automl_bridge.custom_models({**p, "_org": u["org_id"]}, task)
    except Exception as e:                    # noqa: BLE001 - ConfigError lists every problem
        _bad(automl_bridge.scrub(e))
    if (body.architectures or body.templates or body.custom_specs) and not customs:
        raise HTTPException(400, "none of the chosen architectures builds on this dataset: "
                                 + "; ".join(f"{s['name']}: {s['reason']}" for s in skipped)[:600])
    with _one_start():
        _busy(pipeline.active_jobs("automl", lambda q: q.get("dataset_id") == body.dataset_id, u["org_id"]),
              "an AutoML study on this dataset")
        active = pipeline.active_jobs("automl", lambda q: True, u["org_id"])
        cap = automl_bridge.max_active_per_org()
        if len(active) >= cap and not u.get("staff"):     # shared workers: one tenant cannot fill them
            raise HTTPException(429, f"your organisation already has {len(active)} AutoML studies queued or running "
                                     f"(at most {cap} at once); wait for one to finish or cancel one")
        j = pipeline.create("automl", {**p, "template_id": d.get("template")}, org_id=u["org_id"], user_id=u["id"])
    auth.audit(u, "automl_started", j["id"], {"dataset": body.dataset_id, "preset": body.preset,
                                               "architectures": [m["options"]["name"] for m in customs]})
    return {**j, "architectures": [{"id": m["id"], "name": m["options"]["name"]} for m in customs],
            "architectures_skipped": skipped}


def _automl_job(jid: str, u: dict) -> dict:
    j = _job(jid, u)
    if j["kind"] != "automl":
        raise HTTPException(404, "not an AutoML study")
    return j


def _study(jid: str):
    """The engine study of a job, or 409 while it has none (queued, or failed before its split)."""
    from .. import automl_bridge
    try:
        return automl_bridge.open_study(jid)
    except Exception:                         # noqa: BLE001 - StudyError: no study (yet) at this job
        raise HTTPException(409, "the study has no results yet (it is queued, or it failed before its data "
                                 "split; see the job's error)") from None


def _err(e: Exception, code: int = 400):
    """An engine error as the customer sees it: the reason, without server paths."""
    from .. import automl_bridge
    raise HTTPException(code, automl_bridge.scrub(e)[:1000]) from None


@app.get("/api/automl/studies")
def automl_list(u: dict = Depends(auth.require("research"))):
    return [_strip_paths(j) for j in pipeline.list_jobs("automl", org_id=auth.scope(u))]


@app.get("/api/automl/studies/{jid}")
def automl_get(jid: str, u: dict = Depends(auth.require("research"))):
    from .. import automl_bridge
    j = _automl_job(jid, u)
    out = {"job": {k: j.get(k) for k in ("id", "status", "stage", "progress", "error", "params", "created")}}
    try:
        st = _study(jid)
    except Exception:                         # noqa: BLE001 - not created yet (queued) or failed before the split
        return out
    import json as _json
    out.update(status=st.status(), leaderboard=st.leaderboard(), objectives=st.objectives,
               trials=[{k: t[k] for k in ("id", "stage", "candidate", "config", "status")}
                       | {"reason": automl_bridge.scrub(t["reason"]) if t["reason"] else t["reason"]}
                       | {"primary": (t["result"] or {}).get("primary"), "primary_std": (t["result"] or {}).get("primary_std"),
                          "cost": (t["result"] or {}).get("cost")} for t in st.store.trials()],
               splits=_json.loads((st.dir / "splits.json").read_text()),
               dataset=_json.loads((st.dir / "dataset_manifest.json").read_text()),
               environment=_json.loads((st.dir / "environment.json").read_text()))
    out["packages"] = automl_bridge.packages(jid)
    # FAILED / CANCELLED / PAUSED: why (round 21), without server paths
    if out["status"].get("state_reason"):
        out["status"]["state_reason"] = automl_bridge.scrub(out["status"]["state_reason"])
    out["ended_reason"] = st.store.get("ended_reason") or out["status"].get("state_reason")
    # display names of the study's custom architectures (library / pool / custom specs)
    out["candidate_names"] = {m["id"]: (m.get("options") or {}).get("name") for m in st.cfg.get("models") or []
                              if isinstance(m, dict) and (m.get("options") or {}).get("name")}
    if (st.dir / "advisor.json").exists():
        a = _json.loads((st.dir / "advisor.json").read_text())
        out["advisor"] = {k: a.get(k) for k in ("advisor", "accepted", "rejected", "notes")}
    for f in ("selection_manifest.json", "final_test_metrics.json"):
        if (st.dir / f).exists():
            out[f.split(".")[0]] = _json.loads((st.dir / f).read_text())
    return out


@app.post("/api/automl/studies/{jid}/freeze")
def automl_freeze(jid: str, body: dict | None = None, u: dict = Depends(auth.require("research"))):
    j = _automl_job(jid, u)
    if j["status"] != "succeeded":
        raise HTTPException(409, "the study is still running" if j["status"] in ("queued", "running")
                            else f"the study did not finish ({j['status']})")
    st = _study(jid)
    try:
        man = st.freeze((body or {}).get("trial"))
    except Exception as e:                    # noqa: BLE001 - StudyError with the reason
        _err(e)
    auth.audit(u, "automl_frozen", jid, {"trial": man["trial"], "candidate": man["candidate"]})
    return man


@app.get("/api/automl/studies/{jid}/pareto")
def automl_pareto(jid: str, u: dict = Depends(auth.require("research"))):
    """Round 18: every evaluated configuration's INT8 metric against its SAI-planned RAM / flash / latency per
    target, the non-dominated fronts, the board budget lines and which point the study picked and why."""
    from .. import automl_bridge
    j = _automl_job(jid, u)
    st = _study(jid)
    import json as _json
    f = st.dir / "selection_manifest.json"
    out = automl_bridge.pareto(st, _json.loads(f.read_text()) if f.exists() else None)
    out["can_promote"] = j["status"] == "succeeded" and not f.exists()
    return out


@app.post("/api/automl/studies/{jid}/evaluate")
def automl_evaluate(jid: str, u: dict = Depends(auth.require("research"))):
    """Open the sealed test set once, for the frozen selection."""
    _automl_job(jid, u)
    st = _study(jid)
    try:
        res = st.evaluate_sealed()
    except Exception as e:                    # noqa: BLE001
        _err(e, 409)
    auth.audit(u, "automl_test_opened", jid, {"primary": res.get("primary")})
    return res


@app.get("/api/automl/studies/{jid}/report")
def automl_report(jid: str, u: dict = Depends(auth.require("research"))):
    _automl_job(jid, u)
    st = _study(jid)
    st.write_report()
    return FileResponse(st.dir / "report.html", media_type="text/html")


@app.post("/api/automl/studies/{jid}/ensemble-package")
def automl_ensemble_package(jid: str, body: dict | None = None, u: dict = Depends(auth.require("research"))):
    """The frozen ensemble on one board in one step: a project per member (the normal train / SAI pipeline), then
    the multi-model build (one shared workspace) starts by itself when they have all finished."""
    from .. import automl_bridge, multimodel
    _automl_job(jid, u)
    st = _study(jid)
    if not (st.dir / "selection_manifest.json").exists():
        raise HTTPException(409, "freeze the selection first")
    import json as _json
    man = _json.loads((st.dir / "selection_manifest.json").read_text())
    mem = (man.get("ensemble") or {}).get("members") or []
    if len(mem) < 2:
        raise HTTPException(400, "the frozen selection is not an ensemble")
    if not multimodel.available():
        raise HTTPException(400, multimodel.why_unavailable())
    if any(st._deploy(m["candidate"]).get("sai") != "core" for m in mem):
        raise HTTPException(400, "the multi-model plugin takes SAI Core models only; this ensemble has a sequence "
                                 "(XModels) member: build its members as separate projects instead")
    target = (body or {}).get("target") or "md6605"
    if target not in sai_engine.MCU_TARGETS:
        raise HTTPException(400, f"target must be one of {sai_engine.MCU_TARGETS}")
    jobs = []
    for i in range(len(mem)):
        r = automl_project(jid, {"member": i, "targets": [target]}, u)
        jobs.append(r["job"]["id"])
    rec = automl_bridge.package_record(jid, jobs, target, f"AutoML ensemble ({jid})", u["org_id"], u["id"])
    auth.audit(u, "automl_ensemble_package", rec["id"], {"study": jid, "projects": jobs, "target": target})
    return rec


@app.post("/api/automl/studies/{jid}/c-package")
def automl_c_package(jid: str, u: dict = Depends(auth.require("research"))):
    """The frozen on-device forecaster as C (runtime, model header, example, test vectors), verified on the host."""
    import json as _json

    j = _automl_job(jid, u)
    st = _study(jid)
    if not (st.dir / "selection_manifest.json").exists():
        raise HTTPException(409, "freeze the selection first")
    try:
        r = st.export("c")
    except Exception as e:                    # noqa: BLE001 - StudyError: not an on-device forecaster
        _err(e)
    # the package of record: jobs/<id>/package.zip (approvals, downloads, board runs as for SAI packages)
    import io
    import zipfile
    jd = config.DATA_DIR / "jobs" / jid
    jd.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(Path(r["path"]).iterdir()):
            z.write(f, Path("sai_forecaster") / f.name)
    (jd / "package.zip").write_bytes(buf.getvalue())
    ds = _ds(j["params"]["dataset_id"], u) if (j.get("params") or {}).get("dataset_id") else {}
    (jd / "forecaster.json").write_text(_json.dumps({
        "family": r.get("family"), "ram_bytes_per_series": r.get("ram_bytes_per_series"),
        "host_check": r.get("host_check"), "c_dir": r["path"], "deployable": bool(ds.get("commercial_use")),
        "licence": ds.get("licence")}, default=str))
    from .. import blobstore
    blobstore.sync_job(jid)                       # the package of record, for the other machines
    auth.audit(u, "automl_c_package", jid, {"family": r.get("family")})
    return {k: r[k] for k in ("family", "ram_bytes_per_series", "host_check")} | {
        "files": sorted(p.name for p in Path(r["path"]).iterdir()),
        "download": f"/api/automl/studies/{jid}/c-package.zip", "approval": approvals.get(jid)}


@app.post("/api/automl/studies/{jid}/c-package/board-run")
def automl_c_package_board_run(jid: str, body: dict | None = None, u: dict = Depends(auth.require("research"))):
    """The exported forecaster on a farm board: the development series sample by sample, the forecast checked
    bit-exactly against the same C on the host, cycles per sample and stack measured."""
    import json as _json

    from .. import hil
    j = _automl_job(jid, u)
    jd = config.DATA_DIR / "jobs" / jid
    if not (jd / "forecaster.json").exists():
        raise HTTPException(409, "build the C forecaster package first")
    info = _json.loads((jd / "forecaster.json").read_text())
    target = (body or {}).get("target") or "md6605"
    if target not in sai_engine.MCU_TARGETS:
        raise HTTPException(400, f"target must be one of {sai_engine.MCU_TARGETS}")
    busy = "a board run of this study is already queued or running"
    if boards.open_runs(job_id=jid):        # early answer; checked again with the write below
        raise HTTPException(409, busy)
    plan = commercial.check_board_run(u, "emulated")
    allowed = None if plan["farm"] == "all" else ["emulated", "simulated"]
    try:
        exp = hil.forecaster_expected(Path(info["c_dir"]), jd / "fc_host")      # a host build: outside the lock
    except hil.HilError as e:
        raise HTTPException(400, str(e)) from None
    with _one_start():
        if boards.open_runs(job_id=jid):
            raise HTTPException(409, busy)
        r = boards.request_run(jid, target, None, {"forecaster": True, "forecaster_dir": info["c_dir"],
                                                   "expected_outputs": exp, "allowed_kinds": allowed,
                                                   "family": info.get("family")}, j.get("org_id"))
    auth.audit(u, "board_run_requested", r["id"], {"job": jid, "target": target, "forecaster": True})
    return r


@app.get("/api/automl/studies/{jid}/forecasts")
def automl_forecasts(jid: str, series: str | None = None, u: dict = Depends(auth.require("research"))):
    """Forecast view of a frozen forecasting study: history, forecast + interval, bank member, test after opening."""
    from .. import automl_bridge
    j = _automl_job(jid, u)
    st = _study(jid)
    if st.cfg["task"] != "forecasting":
        raise HTTPException(400, "not a forecasting study")
    if not (st.dir / "selection_manifest.json").exists():
        raise HTTPException(409, "freeze the selection first")
    return automl_bridge.forecast_view(st, (j["params"] or {}).get("dataset_id"), series)


@app.get("/api/automl/studies/{jid}/c-package.zip")
def automl_c_package_zip(jid: str, u: dict = Depends(auth.require("research"))):
    """The forecaster package: like every compiled package, its download needs a manager's approval."""
    _automl_job(jid, u)
    pz = config.DATA_DIR / "jobs" / jid / "package.zip"
    if not pz.exists():
        raise HTTPException(404, "build the C package first (POST .../c-package)")
    commercial.check_package_download(u)          # plan (the Free plan has no package downloads), like job_download
    _approval_call(approvals.check_download, jid)
    approvals.count_download(jid)
    auth.audit(u, "download", jid, {"file": "forecaster package"})
    auth.meter(u["org_id"], "download", 1, f"{jid}/package.zip")
    return FileResponse(pz, media_type="application/zip", filename=f"{jid}_forecaster.zip")


@app.get("/api/automl/studies/{jid}/packages")
def automl_packages(jid: str, u: dict = Depends(auth.require("research"))):
    from .. import automl_bridge
    _automl_job(jid, u)
    return automl_bridge.packages(jid)


@app.get("/api/automl/studies/{jid}/explain")
def automl_explain(jid: str, u: dict = Depends(auth.require("research"))):
    _automl_job(jid, u)
    return {"text": _study(jid).explain()}


@app.get("/api/automl/studies/{jid}/label-issues")
def automl_label_issues(jid: str, u: dict = Depends(auth.require("research"))):
    """Suspicious labels (L4) from the out-of-fold predictions of the frozen selection (or the best trial);
    `row` is the window index in the study's dataset."""
    from .. import automl_bridge
    j = _automl_job(jid, u)
    st = _study(jid)
    try:
        automl_bridge.engine()
        from sai_automl import datacentric
        out = datacentric.label_issues(st, limit=200)
    except ValueError as e:
        _err(e, 409)
    out["dataset_id"] = j["params"]["dataset_id"]
    return out


class RelabelIn(BaseModel):
    changes: list[dict]                       # [{"row": int, "label": str}]
    reason: str = "label review"


@app.post("/api/datasets/{did}/relabeled-copy")
def dataset_relabeled_copy(did: str, body: RelabelIn, u: dict = Depends(auth.current)):
    """A new dataset with some labels corrected. Datasets are immutable (studies and projects hash them), so a
    review creates a copy that records its parent and every change."""
    d = _ds(did, u)
    X, y, labels, meta = data.load(did)
    if meta.get("task") not in ("classification", "anomaly"):
        raise HTTPException(400, "label review applies to classification / anomaly datasets")
    y = np.array(y, copy=True)
    done = []
    for ch in body.changes[:5000]:
        r, lab = ch.get("row"), ch.get("label")
        if not isinstance(r, int) or not 0 <= r < len(y) or lab not in labels:
            raise HTTPException(400, f"bad change {ch}: row 0..{len(y) - 1}, label one of {labels}")
        done.append({"row": r, "from": labels[int(y[r])], "to": lab})
        y[r] = labels.index(lab)
    if not done:
        raise HTTPException(400, "no change")
    keep = {k: meta[k] for k in ("task", "template", "licence", "source", "frontend", "synthetic") if k in meta}
    new = data.save(X, y, labels, {**keep, "name": f"{d.get('name', did)} (labels reviewed)", "parent": did,
                                   "relabeled": done, "relabel_reason": body.reason[:200]},
                    groups=data.load_groups(did))
    store.add_dataset(new, d.get("org_id") or u["org_id"])
    auth.audit(u, "dataset_relabeled_copy", new["id"], {"parent": did, "changes": len(done)})
    return {"id": new["id"], "name": new["name"], "changes": len(done)}


def _project_qat(cfg: dict, man: dict) -> str:
    """The project's QAT setting from the study: off when the study turned it off, always when the frozen model was
    fine-tuned with QAT, else the pipeline's auto rule (INT8 loses more than 1 point)."""
    if ((cfg.get("quantization") or {}).get("qat")) == "off":
        return "off"
    return "always" if "QAT" in str((man.get("refit") or {}).get("quantization") or "") else "auto"


@app.post("/api/automl/studies/{jid}/project")
def automl_project(jid: str, body: dict | None = None, u: dict = Depends(auth.require("research"))):
    """A platform project from the frozen selection: the winning architecture trains, compiles with SAI and is
    packaged by the normal pipeline (SAI-deployable families only)."""
    from .. import automl_bridge
    j = _automl_job(jid, u)
    st = _study(jid)
    if not (st.dir / "selection_manifest.json").exists():
        raise HTTPException(409, "freeze the selection first")
    import json as _json
    man = _json.loads((st.dir / "selection_manifest.json").read_text())
    if man.get("ensemble"):                    # one member becomes a project; the platform's multi-model flow
        mem = man["ensemble"]["members"]       # packages several projects on one board
        i = (body or {}).get("member")
        if not isinstance(i, int) or not 0 <= i < len(mem):
            raise HTTPException(400, f"the selection is an ensemble of {len(mem)} models: choose one with "
                                     "{\"member\": index} (build one project per member, then a multi-model package)")
        man = {**man, "candidate": mem[i]["candidate"], "config": mem[i]["config"], "calibration": None}
    if st.cfg["task"] == "forecasting":
        raise HTTPException(400, "forecasters are not SAI networks: download the C forecaster package instead "
                                 "(POST /api/automl/studies/{id}/c-package)")
    automl_bridge.engine()
    from sai_automl import plugins as _plugins
    _plugins.register_config_models(st.cfg)       # the custom architectures of this study (backend/automl_spec)
    ispec = st.input_spec(man["config"])
    params = j["params"]
    dataset_id = params["dataset_id"]
    if man["config"].get("stft_nfft") or man["candidate"] in ("rocket", "minirocket"):
        # a C feature front end computes the model's input on the MCU: spectrogram, ROCKET or MiniRocket kernels
        X, y, labels, meta = data.load(dataset_id)
        if X.shape[2] != 1:
            raise HTTPException(400, "C feature front ends read 1-D windows")
        fdir = st.dir / "final"
        if man["candidate"] in ("rocket", "minirocket"):
            fe = {"type": man["candidate"], "raw_length": int(X.shape[3]), "channels": int(X.shape[1])}
            fj = fdir / "model" / "frontend.json"     # tables, pruning and the head's per-feature scaler
            if not fj.exists():
                raise HTTPException(409, f"the frozen {man['candidate']} model has no front-end tables: freeze it again")
            frozen = _json.loads(fj.read_text())
            if man["candidate"] == "rocket":
                fe.update(kernels=int(man["config"].get("kernels", 500)),
                          seed=int((man.get("refit") or {}).get("seed", 0)), standardize=frozen["standardize"])
                if frozen.get("keep") is not None:
                    fe["keep"] = [int(i) for i in frozen["keep"]]
            else:
                fe["params"] = frozen
            pj = fdir / "pipeline.json"             # the per-channel normalisation the kernels were trained on
            ps = (_json.loads(pj.read_text()).get("state") or {}) if pj.exists() else {}
            if ps.get("mean") and len(ps["mean"]) == fe["channels"]:
                fe["norm"] = {"mean": ps["mean"], "std": ps["std"]}
        else:
            fe_cfg = automl_bridge.engine().preprocess.front_end(st.cfg, man["config"])["stft"]
            fe = {"type": "logband_stft", "raw_length": int(X.shape[3]), "n_fft": fe_cfg["n_fft"],
                  "bands": fe_cfg["bands"], "channels": int(X.shape[1])}
        inp = (body or {}).get("input") or "int16"     # MCUs read int16 samples: half the input RAM, no float features
        if (fe.get("params") or {}).get("arith") == "int":
            inp = "int16"                              # integer MiniRocket starts from int16 counts
        if inp not in ("int16", "float32"):
            raise HTTPException(400, "input: int16 or float32")
        if inp == "int16":
            rfe = (man.get("refit") or {}).get("front_end") or {}
            sc = (body or {}).get("input_scale") or rfe.get("input_scale")
            if sc is not None and not (isinstance(sc, (int, float)) and sc > 0):
                raise HTTPException(400, "input_scale: sensor units per int16 count (a positive number)")
            fe.update(input="int16", input_scale=float(sc or features.choose_input_scale(X)))
        try:
            d2 = data.save(X, y, labels, {**{k: meta[k] for k in ("task", "template", "licence", "source", "synthetic")
                                             if k in meta},
                                          "name": f"{meta.get('name', dataset_id)} ({fe['type']} front end)",
                                          "parent": dataset_id},
                           groups=data.load_groups(dataset_id), template={"frontend": fe})
        except data.DataError as e:
            raise HTTPException(400, f"{fe['type']} front end: {e}") from None
        store.add_dataset(d2, _ds(dataset_id, u).get("org_id") or u["org_id"])
        dataset_id = d2["id"]
        C_, H_, W_ = (int(v) for v in d2["shape"])
        ispec = {**ispec, "kind": "image", "channels": C_, "height": H_, "width": W_, "raw_window": None,
                 "decimate": 1}
    try:
        spec = automl_bridge.to_spec(man["candidate"], man["config"], ispec)
    except (ValueError, archspec.SpecError) as e:
        if dataset_id != params["dataset_id"]:      # do not leave the derived front-end dataset behind
            store.delete_dataset(dataset_id)
        raise HTTPException(400, f"{man['candidate']} cannot become a SAI project: {e}") from None
    stored_w = _ds(params["dataset_id"], u)["shape"][-1]
    if ispec.get("raw_window") and ispec["raw_window"] != stored_w:
        raise HTTPException(400, f"the selection reads windows of {ispec['raw_window']} samples; the dataset stores "
                                 f"{stored_w}: re-window the dataset to {ispec['raw_window']} (window cropping in the "
                                 "package is ongoing)")
    pre = {"decimate": ispec["decimate"]} if ispec.get("decimate", 1) > 1 else {}
    targets = (body or {}).get("targets") or params.get("targets") or ["md6605"]
    shown = man["candidate"]
    if automl_bridge.automl_spec_name(shown):
        shown = automl_bridge.automl_spec_name(shown)
    pin = ProjectIn(name=f"AutoML {shown} ({jid})", template_id=params["template_id"],
                    dataset_id=dataset_id, targets=targets, sizes=["small"], goal="balanced",
                    custom_variants={"small": spec["layers"]}, preprocess=pre,
                    training={"lr": man["config"].get("lr", 1e-3), "batch_size": man["config"].get("batch", 64),
                              "weight_decay": man["config"].get("weight_decay", 1e-4),
                              # round 18: the study's QAT decision carries over (the pipeline still keeps QAT only
                              # when its INT8 beats PTQ on validation)
                              "qat": _project_qat(st.cfg, man)})
    pin.automl_calibration = man.get("calibration") or {}      # N7 constants ship in the package
    te = man.get("distilled_from")
    if te:                                     # the project keeps the distillation (teacher on its train split)
        tt = next((t for t in st.store.trials() if t["id"] == te.get("trial")), None)
        pin.distill = {"candidate": te["candidate"], "config": te["config"], "alpha": te.get("alpha", 0.5),
                       "temperature": te.get("temperature", 2.0),
                       "epochs": ((tt or {}).get("result") or {}).get("best_epoch") or 30}
    return project_create(pin, u)


@app.get("/api/admin/operator-gaps")
def operator_gaps(days: int = 365, u: dict = Depends(auth.current)):
    """Operators SAI refused: all organisations for SAI researchers / platform admins, own organisation for an
    organisation admin."""
    if auth.has(u, "studio") or auth.has(u, "platform_admin"):
        org = None
    elif auth.has(u, "org_admin") or auth.has(u, "research"):
        org = u["org_id"]
    else:
        raise HTTPException(403, "for researchers and admins")
    return opgaps.summary(db.now() - max(1, days) * 86400, org)


@app.get("/api/jobs/{jid}")
def job_get(jid: str, log_after: int = 0, metrics_after: int | None = None, u: dict = Depends(auth.current)):
    j = _strip_paths(_job(jid, u, log_after, metrics_after))
    # server-side paths are not the customer's business
    if isinstance(j.get("result"), dict):
        j["result"].pop("selected_model_path", None)
    return j


@app.get("/api/jobs/{jid}/log.txt")
def job_log_download(jid: str, u: dict = Depends(auth.current)):
    _job(jid, u)
    return Response(pipeline.log_text(jid), media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{jid}.log"'})


@app.get("/api/training/defaults")
def training_defaults(u: dict = Depends(auth.current)):
    from .. import trainer
    return {"defaults": trainer.TRAIN_DEFAULTS, "optimizers": trainer.OPTIMIZERS, "schedules": trainer.SCHEDULES,
            "qat": trainer.QAT_MODES}


@app.post("/api/jobs/{jid}/cancel")
def job_cancel(jid: str, u: dict = Depends(auth.current)):
    _job(jid, u)
    pipeline.cancel(jid)
    auth.audit(u, "job_cancelled", jid)
    return {"ok": True}


@app.post("/api/jobs/{jid}/rebuild")
def job_rebuild(jid: str, u: dict = Depends(auth.current)):
    src = _job(jid, u)
    if src["kind"] != "train" or src["status"] != "succeeded":
        raise HTTPException(400, "only a finished project can be rebuilt")
    commercial.check_compute(u)                   # metered monthly allowances (compute, SAI compiles)
    with _one_start():
        _busy(pipeline.active_jobs("rebuild", lambda p: p.get("job_id") == jid), "a rebuild of this project")
        j = pipeline.create("rebuild", {"job_id": jid}, org_id=u["org_id"], user_id=u["id"], priority=1)
    auth.audit(u, "rebuild_requested", jid, {"rebuild_job": j["id"]})
    return j


DOWNLOADS = {"package.zip": "application/zip", "model.onnx": "application/octet-stream",
             "report.json": "application/json", "MODEL_CARD.md": "text/markdown"}


def _file(jid: str, name: str) -> Path:
    if name not in DOWNLOADS or not jid.startswith("job_") or "/" in jid or ".." in jid:
        raise HTTPException(404, "not found")
    p = config.DATA_DIR / "jobs" / jid / name
    if not p.exists():
        raise HTTPException(404, "not built yet")
    return p
