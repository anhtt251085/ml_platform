# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Model pool (built-in + researcher templates), dataset registry and projects."""

from __future__ import annotations

import re
import uuid

from . import archspec, catalog, db

_BUILTIN = catalog.builtin()


def templates(include_drafts: bool = False) -> list[dict]:
    """Built-ins + published research templates; drafts only for researchers (include_drafts). Deprecated
    templates stay readable for old projects but are hidden from new ones unless drafts are included."""
    out = list(_BUILTIN.values())
    with db.conn() as c:
        for r in c.execute("SELECT body FROM templates ORDER BY updated DESC"):
            t = db.uj(r[0])
            if include_drafts or t.get("status") == "published":
                out.append(t)
    return out


def template(tid: str) -> dict | None:
    if tid in _BUILTIN:
        return _BUILTIN[tid]
    with db.conn() as c:
        r = c.execute("SELECT body FROM templates WHERE id=?", (tid,)).fetchone()
    return db.uj(r[0]) if r else None


def save_template(body: dict, org_id: str | None = None) -> dict:
    """Researcher create/update. Validates every variant against the input contract. Every malformed body raises
    ValueError (archspec.SpecError for the architectures) with a user-facing message, never a TypeError."""
    if not isinstance(body, dict):
        raise ValueError("a template is an object")
    for key, typ, what in (("name", str, "a string"), ("variants", dict, "an object of size -> layers"),
                           ("input", dict, "an object"), ("labels", list, "a list"), ("id", str, "a string")):
        if body.get(key) is not None and not isinstance(body[key], typ):
            raise ValueError(f"template {key} must be {what}")
    try:
        return _save_template(body, org_id)
    except archspec.SpecError:
        raise
    except (TypeError, AttributeError, OverflowError) as e:
        raise ValueError(f"template: malformed field ({type(e).__name__})") from None


def _save_template(body: dict, org_id: str | None) -> dict:
    name = (body.get("name") or "").strip()
    if not name:
        raise ValueError("name is required")
    tid = body.get("id") or re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] + "-" + uuid.uuid4().hex[:4]
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", str(tid)):
        raise ValueError("template id: lowercase letters, digits and dashes, at most 48 characters")
    if tid in _BUILTIN:
        raise ValueError("built-in templates are read-only; save a copy under a new name")
    task = body.get("task", "classification")
    if body.get("status", "draft") not in ("draft", "published", "deprecated"):
        raise ValueError("status must be draft, published or deprecated")
    if task not in ("classification", "regression", "anomaly"):
        raise ValueError("task must be classification, regression or anomaly")
    inp = body.get("input") or {}
    labels = [s.strip() for s in body.get("labels", []) if str(s).strip()] or (["value"] if task == "regression" else [])
    if task == "classification" and len(labels) < 2:
        raise ValueError("a classifier needs at least two labels")
    variants = {}
    for size, layers in (body.get("variants") or {}).items():
        if size not in ("tiny", "small", "base"):
            raise ValueError("variant sizes are tiny, small and base")
        if not layers:
            continue
        n_out = len(labels) if task == "classification" else 1 if task == "regression" else \
            int(inp.get("channels", 1)) * int(inp.get("height", 1)) * int(inp.get("width", 1))
        spec = archspec.normalize({"input": inp, "layers": layers, "outputs": n_out})   # raises SpecError
        variants[size] = spec["layers"]
    if not variants:
        raise ValueError("add at least one architecture variant")
    t = {
        "id": tid, "name": name, "domain": body.get("domain") or "Custom", "icon": body.get("icon") or "🧪",
        "task": task, "summary": body.get("summary") or "", "use_cases": body.get("use_cases") or [],
        "input": {"kind": inp.get("kind", "timeseries"), "channels": int(inp.get("channels", 1)),
                  "height": int(inp.get("height", 1)), "width": int(inp.get("width", 128)),
                  "sample_rate_hz": inp.get("sample_rate_hz"), "channel_names": inp.get("channel_names") or []},
        "labels": labels, "window": int(inp.get("width", 128)) if int(inp.get("height", 1)) == 1 else None,
        "hop": int(body.get("hop") or max(1, int(inp.get("width", 128)) // 2)),
        "synth": body.get("synth") if body.get("synth") in ("bearing", "motor_current", "arc_fault", "dcdc", "battery",
                                                            "har", "ecg", "gas", "vib_anomaly", "kws", "thermal") else None,
        "variants": variants, "targets": body.get("targets") or ["md6605", "cortex-m7"],
        "datasets_hint": body.get("datasets_hint") or "", "status": body.get("status", "draft"),
        "author": body.get("author") or "researcher", "source": "studio",
        "licence": body.get("licence") or "",
    }
    prev = template(tid)
    t["version"] = int((prev or {}).get("version", 0)) + (1 if t["status"] == "published" else 0) or 1
    t["history"] = ((prev or {}).get("history") or [])[-19:] + [{"version": t["version"], "status": t["status"],
                                                                "ts": db.now(), "author": t["author"]}]
    with db.conn() as c:
        c.execute("INSERT OR REPLACE INTO templates (id, body, status, author, updated, org_id) VALUES (?,?,?,?,?,?)",
                  (tid, db.j(t), t["status"], t["author"], db.now(), org_id))
    return t


def delete_template(tid: str):
    if tid in _BUILTIN:
        raise ValueError("built-in templates cannot be deleted")
    with db.conn() as c:
        c.execute("DELETE FROM templates WHERE id=?", (tid,))


def add_dataset(meta: dict, org_id: str | None = None):
    meta["org_id"] = org_id
    with db.conn() as c:
        c.execute("INSERT OR REPLACE INTO datasets (id, body, created, org_id) VALUES (?,?,?,?)",
                  (meta["id"], db.j(meta), db.now(), org_id))


DATASETS_MAX = 200          # rows per /api/datasets page


def datasets(template_id: str | None = None, org_id: str | None = None, limit: int | None = None,
             offset: int = 0) -> list[dict]:
    """Newest first; the template filter, limit and offset run in the database (limit None: all, for internal
    callers; the API passes at most DATASETS_MAX)."""
    where, args = [], []
    if org_id:
        where.append("org_id=?"); args.append(org_id)
    if template_id:
        where.append("(CAST(body AS json) ->> 'template')=?" if db.postgres() else "json_extract(body, '$.template')=?")
        args.append(template_id)
    q = ("SELECT id, body, created FROM datasets" + (" WHERE " + " AND ".join(where) if where else "")
         + " ORDER BY created DESC, id DESC")
    if limit is not None:
        q += " LIMIT ? OFFSET ?"
        args += [max(0, int(limit)), max(0, int(offset))]
    with db.conn() as c:
        rows = [{"id": r[0], **(db.uj(r[1]) or {}), "created": r[2]} for r in c.execute(q, args)]
    for r in rows:
        r.pop("preview", None)
    return rows


def dataset(did: str) -> dict | None:
    with db.conn() as c:
        r = c.execute("SELECT body, created FROM datasets WHERE id=?", (did,)).fetchone()
    return {**db.uj(r[0]), "created": r[1]} if r else None


def dataset_usage(did: str) -> list[dict]:
    with db.conn() as c:
        return [db.row(r) for r in c.execute("SELECT p.id, p.name, p.job_id, j.status FROM projects p LEFT JOIN jobs j"
                                             " ON j.id = p.job_id WHERE p.dataset_id=? ORDER BY p.created DESC", (did,))]


def delete_dataset(did: str):
    """Remove the dataset's rows and files. Finished projects keep their reports, models and packages."""
    import re
    import shutil
    from . import config
    if not re.fullmatch(r"ds_[0-9a-f]{10}", did):
        raise ValueError("bad dataset id")
    from . import blobstore
    blobstore.delete_dir(config.DATA_DIR / "datasets" / did)
    with db.conn() as c:
        c.execute("DELETE FROM datasets WHERE id=?", (did,))
    shutil.rmtree(config.DATA_DIR / "datasets" / did, ignore_errors=True)


def create_project(name, template_id, dataset_id, cfg, job_id, org_id=None) -> dict:
    pid = "prj_" + uuid.uuid4().hex[:10]
    with db.conn() as c:
        c.execute("INSERT INTO projects (id, name, template_id, dataset_id, config, job_id, created, org_id)"
                  " VALUES (?,?,?,?,?,?,?,?)", (pid, name, template_id, dataset_id, db.j(cfg), job_id, db.now(), org_id))
    return project(pid)


def project(pid: str) -> dict | None:
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone())
    if r:
        r["config"] = db.uj(r["config"], {})
    return r


def projects(org_id: str | None = None) -> list[dict]:
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute(
            "SELECT p.*, j.status AS job_status, j.progress AS job_progress, j.stage AS job_stage "
            "FROM projects p LEFT JOIN jobs j ON j.id = p.job_id"
            + (" WHERE p.org_id=?" if org_id else "") + " ORDER BY p.created DESC", (org_id,) if org_id else ())]
    for r in rows:
        r["config"] = db.uj(r["config"], {})
    return rows
