# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: liveness, readiness, Prometheus metrics and the platform admins' health summary
(docs/OBSERVABILITY.md). /api/health (version, schema, mode) stays as it was for existing probes."""

from __future__ import annotations

from fastapi import Depends, Header, HTTPException, Response
from fastapi.responses import JSONResponse

from .. import auth, config, db, jobqueue, observability
from ..web import app


@app.get("/healthz")
def healthz():
    """Liveness: the process answers HTTP. No database access (a database outage must not restart every API)."""
    return {"ok": True}


@app.get("/readyz")
def readyz():
    """Readiness: 200 when the database answers, migrations are at head, the data directory is writable and the
    object store (when configured) answers; 503 with the failing checks otherwise."""
    r = observability.readiness()
    return JSONResponse(r, status_code=200 if r["ready"] else 503)


@app.get("/metrics", include_in_schema=False)
def metrics(authorization: str | None = Header(None)):
    """Prometheus exposition. Off (404) unless SAI_PLATFORM_METRICS_TOKEN is set; then `Authorization: Bearer`."""
    ok = observability.authorized(authorization)
    if ok is None:
        raise HTTPException(404, "Not Found")
    if not ok:
        raise HTTPException(401, "metrics token required", headers={"WWW-Authenticate": "Bearer"})
    if observability._prom is None:
        raise HTTPException(503, "prometheus_client is not installed")
    body, ctype = observability.render()
    return Response(body, media_type=ctype)


@app.get("/api/admin/health")
def admin_health(u: dict = Depends(auth.require("platform_admin"))):
    """A compact health summary for the admin page: readiness, queue and workers, board farm, this process."""
    st = observability.cluster_state()
    return {"readiness": observability.readiness(), "cluster": st, "workers": jobqueue.worker_rows(),
            "process": {"http": observability.http_summary(), "db_pool": db.pool_stats(),
                        "db_backend": "postgresql" if db.postgres() else "sqlite"},
            "metrics_enabled": bool(config.METRICS_TOKEN), "log_format": config.LOG_FORMAT}
