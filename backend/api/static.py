# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: frontend."""

from __future__ import annotations

import uuid
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from ..web import FRONT, app

# ---- frontend ----------------------------------------------------------------------------------------------------
@app.exception_handler(Exception)
async def _unhandled(request, exc):
    """Log the details server-side; the client gets an id to quote, not a stack trace or file paths."""
    import logging
    eid = request.scope.get("sai.request_id") or uuid.uuid4().hex[:8]     # the request id: one reference everywhere
    logging.getLogger("sai-platform").exception("unhandled error %s on %s %s", eid, request.method, request.url.path,
                                                extra={"request_id": eid})
    return JSONResponse({"detail": f"internal error (reference {eid})"}, status_code=500,
                        headers={"X-Request-ID": eid})


# security headers, CSP, the cross-site check and body limits: backend/httpsec.py (installed by backend/app.py)
app.mount("/", StaticFiles(directory=FRONT, html=True), name="frontend")
