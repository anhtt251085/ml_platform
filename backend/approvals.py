# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Compiled packages and their release approval.

Every successful project produces release files: the compiled package (package.zip: SAI-generated C sources,
runtime library, headers, manifest, memory certificate, signature) and the trained INT8 model (model.onnx).
Downloading either of them (GATED) needs a manager's approval of the project's release. The full report
(report.json) is free to view: its content is the project page itself (GET /api/jobs/{id}), so gating the file
would protect nothing; MODEL_CARD.md (documentation) is free as well.

  not requested -> pending (an engineer or anyone with access requests it, with a note)
  pending -> approved | rejected (a manager or admin of the organisation decides, with a note; never their own
             request - separation of duties)
  approved -> revoked (a manager or admin withdraws it; downloads stop)
  rejected / revoked -> pending (requested again)

Every transition and every download is in the audit log; downloads are counted per package.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import auth, config, db

STATUSES = ("not_requested", "pending", "approved", "rejected", "revoked")
GATED = ("package.zip", "model.onnx")       # report.json and MODEL_CARD.md stay freely downloadable (see above)


class ApprovalError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def get(job_id: str) -> dict:
    with db.conn() as c:
        r = c.execute("SELECT a.*, ru.name AS requested_by_name, ru.email AS requested_by_email,"
                      " du.name AS decided_by_name, du.email AS decided_by_email FROM package_approvals a"
                      " LEFT JOIN users ru ON ru.id = a.requested_by LEFT JOIN users du ON du.id = a.decided_by"
                      " WHERE a.job_id=?", (job_id,)).fetchone()
    return db.row(r) if r else {"job_id": job_id, "status": "not_requested", "downloads": 0}


def _package_exists(job_id: str) -> bool:
    """A compiled package (SAI project, multi-model) or an exported on-device forecaster (AutoML study)."""
    return (config.DATA_DIR / "jobs" / job_id / "package.zip").exists()


def request(u: dict, job: dict, note: str = "") -> dict:
    if job["kind"] not in ("train", "multimodel", "automl") or job["status"] != "succeeded" \
            or not _package_exists(job["id"]):
        raise ApprovalError(400, "only a finished project with a compiled package can be requested")
    cur = get(job["id"])
    if cur["status"] in ("pending", "approved"):
        raise ApprovalError(409, f"already {cur['status']}")
    with db.conn() as c:
        c.execute("INSERT OR REPLACE INTO package_approvals (job_id, org_id, status, requested_by, requested_at,"
                  " request_note, decided_by, decided_at, decision_note, downloads, last_download)"
                  " VALUES (?,?,?,?,?,?,NULL,NULL,NULL,?,?)",
                  (job["id"], job["org_id"], "pending", u["id"], db.now(), (note or "")[:1000],
                   cur.get("downloads", 0), cur.get("last_download")))
    auth.audit(u, "package_requested", job["id"], {"note": note})
    return get(job["id"])


def decide(u: dict, job: dict, approve: bool, note: str = "") -> dict:
    cur = get(job["id"])
    if cur["status"] != "pending":
        raise ApprovalError(409, f"nothing to decide: the package is {cur['status'].replace('_', ' ')}")
    if cur["requested_by"] == u["id"]:
        raise ApprovalError(403, "you cannot approve or reject your own request: another manager or an admin must")
    if not approve and not (note or "").strip():
        raise ApprovalError(400, "a rejection needs a reason")
    status = "approved" if approve else "rejected"
    with db.conn() as c:          # atomic: only the pending request that was checked (two managers at once: one wins)
        n = c.execute("UPDATE package_approvals SET status=?, decided_by=?, decided_at=?, decision_note=?"
                      " WHERE job_id=? AND status='pending' AND requested_at=?",
                      (status, u["id"], db.now(), (note or "")[:1000], job["id"], cur["requested_at"])).rowcount
    if n != 1:
        raise ApprovalError(409, "someone else decided this request at the same time: reload the page")
    auth.audit(u, f"package_{status}", job["id"], {"note": note, "requested_by": cur["requested_by"]})
    return get(job["id"])


def revoke(u: dict, job: dict, note: str = "") -> dict:
    cur = get(job["id"])
    if cur["status"] != "approved":
        raise ApprovalError(409, "only an approved package can be revoked")
    if not (note or "").strip():
        raise ApprovalError(400, "a revocation needs a reason")
    with db.conn() as c:          # atomic: only if still approved
        n = c.execute("UPDATE package_approvals SET status='revoked', decided_by=?, decided_at=?, decision_note=?"
                      " WHERE job_id=? AND status='approved'", (u["id"], db.now(), note[:1000], job["id"])).rowcount
    if n != 1:
        raise ApprovalError(409, "the approval changed at the same time (already revoked?): reload the page")
    auth.audit(u, "package_revoked", job["id"], {"note": note})
    return get(job["id"])


def check_download(job_id: str):
    a = get(job_id)
    if a["status"] != "approved":
        msg = {"not_requested": "the compiled package and model need a manager's approval: request it on "
                                "the Compiled packages page",
               "pending": "the download request is waiting for a manager's approval",
               "rejected": f"the download was rejected: {a.get('decision_note') or 'no reason given'}",
               "revoked": f"the approval was revoked: {a.get('decision_note') or 'no reason given'}"}[a["status"]]
        raise ApprovalError(403, msg)


def count_download(job_id: str):
    with db.conn() as c:
        c.execute("UPDATE package_approvals SET downloads = downloads + 1, last_download=? WHERE job_id=?",
                  (db.now(), job_id))


def _summary(job_dir: Path, result: dict) -> dict:
    fj = job_dir / "forecaster.json"
    if fj.exists():                                  # an exported on-device forecaster (C runtime, any MCU)
        m = json.loads(fj.read_text())
        pz = job_dir / "package.zip"
        return {"target": "any MCU (C)", "plan": m.get("family"), "size": "forecaster",
                "ram": m.get("ram_bytes_per_series"), "flash": None, "latency_ms": None, "accuracy": None,
                "metric": None, "sai": None, "signed_key": None, "deployable": bool(m.get("deployable", True)),
                "package_bytes": pz.stat().st_size if pz.exists() else None, "kind": "forecaster"}
    if result.get("kind") == "multimodel":
        pz = job_dir / "package.zip"
        return {"target": result.get("target"), "plan": f"{len(result.get('models') or [])} models, one shared workspace",
                "size": "multi-model", "ram": result.get("device_ram"), "flash": result.get("flash"),
                "latency_ms": None, "accuracy": None, "metric": None, "sai": (result.get("sai") or {}).get("version"),
                "signed_key": (result.get("signature") or {}).get("key_id"), "deployable": False,
                "package_bytes": pz.stat().st_size if pz.exists() else None, "kind": "multimodel"}
    sel = result.get("selected") or {}
    sig = result.get("signature") or {}
    pz = job_dir / "package.zip"
    return {"target": sel.get("target"), "plan": sel.get("schedule"), "size": sel.get("size"), "ram": sel.get("ram"),
            "flash": sel.get("flash"), "latency_ms": (sel.get("latency") or {}).get("ms"),
            "accuracy": (result.get("exact") or {}).get("value"), "metric": (result.get("exact") or {}).get("headline"),
            "sai": (result.get("provenance") or {}).get("sai_version") or (result.get("sai") or {}).get("sai"),
            "signed_key": sig.get("key_id"), "deployable": result.get("deployable", True),
            "package_bytes": pz.stat().st_size if pz.exists() else None}


PACKAGES_MAX = 100              # packages per /api/packages page
SCAN_MAX = 20000                # candidate projects examined per request at most (bounded work per page)
_APPROVAL = ("org_id", "status", "requested_by", "requested_at", "request_note", "decided_by", "decided_at",
             "decision_note", "downloads", "last_download")


def packages(org_id: str | None, status: str | None = None, limit: int = PACKAGES_MAX) -> list[dict]:
    """Every compiled package (succeeded project) visible to the caller, with its approval state (first page)."""
    return packages_page(org_id, status, limit)["packages"]


def _cursor(v: str | None) -> tuple:
    """next_cursor -> (updated, job id, packages still to skip); None -> (None, None, 0)."""
    if not v:
        return None, None, 0
    parts = str(v).split(":")
    try:
        if len(parts) != 3 or not parts[1]:
            raise ValueError
        return float(parts[0]), parts[1], max(0, int(parts[2]))
    except ValueError:
        raise ApprovalError(400, "cursor: pass back the next_cursor of the previous page") from None


def packages_page(org_id: str | None, status: str | None = None, limit: int = PACKAGES_MAX,
                  offset: int = 0, cursor: str | None = None) -> dict:
    """One page of compiled packages, newest build first:
    {packages, next_offset, next_cursor (both None: no more), partial, counts}.

    Only projects with a package.zip on disk are packages: the scan reads candidate ids only (one query), at most
    SCAN_MAX per request, then the details (params, result, approval, names) of the page's rows in one query.
    `offset` skips that many packages (after `cursor` when given). `next_cursor` always resumes exactly after this
    page, also when the scan bound ended it early (`partial`); `next_offset` is set only for offset paging that
    was not cut short (an offset would rescan the same rows). `counts`: approval status -> {packages, downloads}
    over the whole scope, not only this page."""
    limit = max(1, min(int(limit), PACKAGES_MAX))
    c_upd, c_id, skip = _cursor(cursor)
    skip += max(0, int(offset))
    where, args = ["j.kind IN ('train', 'multimodel', 'automl')", "j.status='succeeded'"], []
    if org_id:
        where.append("j.org_id=?"); args.append(org_id)
    if status:
        where.append("COALESCE(a.status, 'not_requested')=?"); args.append(status)
    if c_id is not None:
        where.append("(j.updated<? OR (j.updated=? AND j.id<?))"); args += [c_upd, c_upd, c_id]
    if not status:                          # the approval join only serves the status filter
        q = "SELECT j.id, j.updated FROM jobs j WHERE "
    else:
        q = "SELECT j.id, j.updated FROM jobs j LEFT JOIN package_approvals a ON a.job_id = j.id WHERE "
    page, seen, scanned, pos = [], 0, 0, (c_upd, c_id)
    jobs_dir = os.path.join(str(config.DATA_DIR), "jobs")         # os.path, not pathlib: ~10x cheaper per row
    with db.conn() as c:
        # one query, read lazily (rows are built as they are iterated): it stops at the end of the page
        for jid, updated in c.execute(q + " AND ".join(where) + " ORDER BY j.updated DESC, j.id DESC LIMIT ?",
                                      (*args, SCAN_MAX)):
            scanned += 1
            if os.path.isfile(os.path.join(jobs_dir, jid, "package.zip")):
                if seen >= skip:
                    page.append((updated, jid))
                seen += 1
                if len(page) > limit:
                    break
            pos = (updated, jid)
        partial = len(page) <= limit and scanned >= SCAN_MAX
        more = len(page) > limit
        page = page[:limit]
        if more:
            nxt = (*page[-1], 0)
        elif partial:
            nxt = (*pos, max(0, skip - seen))
        else:
            nxt = None
        ids = [jid for _, jid in page]
        details = {}
        if ids:
            q = ("SELECT j.id, j.org_id, j.params, j.result, j.updated, o.name AS org_name, "
                 + ", ".join(f"a.{k} AS a_{k}" for k in _APPROVAL)
                 + ", ru.name AS requested_by_name, ru.email AS requested_by_email, du.name AS decided_by_name,"
                 " du.email AS decided_by_email FROM jobs j LEFT JOIN orgs o ON o.id = j.org_id"
                 " LEFT JOIN package_approvals a ON a.job_id = j.id LEFT JOIN users ru ON ru.id = a.requested_by"
                 " LEFT JOIN users du ON du.id = a.decided_by WHERE j.id IN (" + ",".join("?" * len(ids)) + ")")
            details = {r["id"]: dict(r) for r in c.execute(q, ids)}
        cq = "SELECT status, COUNT(*), COALESCE(SUM(downloads), 0) FROM package_approvals" + \
            (" WHERE org_id=?" if org_id else "") + " GROUP BY status"
        counts = {r[0]: {"packages": r[1], "downloads": int(r[2] or 0)}
                  for r in c.execute(cq, (org_id,) if org_id else ())}
    out = []
    for jid in ids:
        r = details.get(jid)
        if not r:                                   # deleted between the two queries
            continue
        params, result = json.loads(r["params"] or "{}"), json.loads(r["result"] or "{}")
        if r["a_status"]:
            appr = {"job_id": jid, **{k: r["a_" + k] for k in _APPROVAL},
                    **{k: r[k] for k in ("requested_by_name", "requested_by_email", "decided_by_name",
                                         "decided_by_email")}}
        else:
            appr = {"job_id": jid, "status": "not_requested", "downloads": 0}
        out.append({"job_id": jid, "org_id": r["org_id"], "org_name": r["org_name"],
                    "project": params.get("name"), "template_id": params.get("template_id"),
                    "built": r["updated"], **_summary(config.DATA_DIR / "jobs" / jid, result), "approval": appr})
    return {"packages": out, "next_offset": skip + len(ids) if more and not cursor else None,
            "next_cursor": f"{nxt[0]!r}:{nxt[1]}:{nxt[2]}" if nxt else None, "partial": partial and nxt is not None,
            "counts": counts}
