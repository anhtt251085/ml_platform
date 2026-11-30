# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: compiled packages & approvals."""

from __future__ import annotations

from fastapi import Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from .. import approvals, auth, commercial, config
from ..web import _approval_call, _job, app
from .automl import DOWNLOADS, _file

# ---- compiled packages & approvals ---------------------------------------------------------------------------------
class NoteIn(BaseModel):
    note: str = ""




@app.get("/api/packages")
def packages_list(status: str | None = None, u: dict = Depends(auth.current)):
    if status and status not in approvals.STATUSES:
        raise HTTPException(400, f"status must be one of {approvals.STATUSES}")
    return {"packages": approvals.packages(auth.scope(u), status), "can_approve": auth.has(u, "approve")}


@app.get("/api/packages/{jid}")
def package_get(jid: str, u: dict = Depends(auth.current)):
    j = _job(jid, u)
    hist = [a for a in auth.audit_log(None if auth.has(u, "platform_admin") else u["org_id"], limit=1000)
            if a["target"] == jid and (a["action"].startswith("package_") or a["action"] == "download")]
    return {**approvals.get(jid), "available": j["kind"] in ("train", "multimodel") and j["status"] == "succeeded"
            and (config.DATA_DIR / "jobs" / jid / "package.zip").exists(), "history": hist,
            "can_approve": auth.has(u, "approve")}


@app.post("/api/packages/{jid}/request")
def package_request(jid: str, body: NoteIn, u: dict = Depends(auth.current)):
    return _approval_call(approvals.request, u, _job(jid, u), body.note)


@app.post("/api/packages/{jid}/approve")
def package_approve(jid: str, body: NoteIn, u: dict = Depends(auth.require("approve"))):
    return _approval_call(approvals.decide, u, _job(jid, u), True, body.note)


@app.post("/api/packages/{jid}/reject")
def package_reject(jid: str, body: NoteIn, u: dict = Depends(auth.require("approve"))):
    return _approval_call(approvals.decide, u, _job(jid, u), False, body.note)


@app.post("/api/packages/{jid}/revoke")
def package_revoke(jid: str, body: NoteIn, u: dict = Depends(auth.require("approve"))):
    return _approval_call(approvals.revoke, u, _job(jid, u), body.note)


@app.get("/api/jobs/{jid}/download/{name}")
def job_download(jid: str, name: str, u: dict = Depends(auth.current)):
    _job(jid, u)
    p = _file(jid, name)
    if name in ("package.zip", "model.onnx"):
        commercial.check_package_download(u)
    if name in approvals.GATED:                     # package, model and report leave only with a manager's approval
        try:
            approvals.check_download(jid)
        except approvals.ApprovalError as e:
            raise HTTPException(e.status, str(e)) from None
        approvals.count_download(jid)
    auth.audit(u, "download", jid, {"file": name})
    auth.meter(u["org_id"], "download", 1, f"{jid}/{name}")
    return FileResponse(p, media_type=DOWNLOADS[name], filename=f"{jid}_{name}")
