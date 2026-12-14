# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform HTTP API and static frontend.

    uvicorn backend.app:app --port 8000

Every /api route except /api/health, /api/auth/login and the lab-agent routes needs a session (cookie or bearer).
Customer data (datasets, projects, jobs, board runs) is scoped to the caller's organisation."""

from __future__ import annotations

from .web import *  # noqa: F401,F403 - the app, startup and shared helpers
from .web import app  # noqa: F401

# the API domains, in the order their routes are registered (the original section order)
from .api.accounts import *  # noqa: E402,F401,F403
from .api.admin import *  # noqa: E402,F401,F403
from .api.system import *  # noqa: E402,F401,F403
from .api.pool import *  # noqa: E402,F401,F403
from .api.datasets import *  # noqa: E402,F401,F403
from .api.physics_aug import *  # noqa: E402,F401,F403
from .api.recordings_api import *  # noqa: E402,F401,F403
from .api.connectors_api import *  # noqa: E402,F401,F403
from .api.vpc_api import *  # noqa: E402,F401,F403
from .api.projects import *  # noqa: E402,F401,F403
from .api.jobs import *  # noqa: E402,F401,F403
from .api.automl import *  # noqa: E402,F401,F403
from .api.editor import *  # noqa: E402,F401,F403
from .api.multimodel_api import *  # noqa: E402,F401,F403
from .api.archlib_api import *  # noqa: E402,F401,F403
from .api.packages import *  # noqa: E402,F401,F403
from .api.security import *  # noqa: E402,F401,F403
from .api.enterprise import *  # noqa: E402,F401,F403
from .api.studio import *  # noqa: E402,F401,F403
from .api.farm import *  # noqa: E402,F401,F403
from .api.billing_api import *  # noqa: E402,F401,F403
from .api.health import *  # noqa: E402,F401,F403
from .api.onboarding import *  # noqa: E402,F401,F403
from .api.static import *  # noqa: E402,F401,F403

from . import httpsec as _httpsec  # noqa: E402
_httpsec.install(app)                # security headers + CSP, cross-site check, body limits (inside observability)
from . import observability as _observability  # noqa: E402
_observability.install(app)          # request ids, request metrics, access log (outermost of the app's middleware)


# ---- load and scale (round 22, docs/OPERATIONS.md "Scale and load testing") -------------------------------------
from . import config as _config  # noqa: E402


def _tcp_nodelay():
    """TCP_NODELAY on every accepted connection. asyncio sets it only when the listening socket says IPPROTO_TCP;
    `uvicorn --workers N` (and other process managers that pass the socket in) create it with protocol 0, so Nagle
    stayed on and every response on a kept-alive connection (headers, then body) waited ~40 ms for the client's
    delayed ACK: measured +40 ms on every request after the first per connection."""
    import asyncio.base_events as _be
    import socket as _socket
    if getattr(_be._set_nodelay, "_sai", False):
        return

    def _set_nodelay(sock):
        try:
            if sock.family in (_socket.AF_INET, _socket.AF_INET6) and sock.type == _socket.SOCK_STREAM:
                sock.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1)
        except OSError:                        # not a TCP socket after all: leave it as asyncio would
            pass
    _set_nodelay._sai = True
    _be._set_nodelay = _set_nodelay


def _native(o, depth: int = 0) -> bool:
    """True when `o` is plain JSON data (dict with str keys, list, tuple, str, int, float, bool, None) all the way
    down: FastAPI's jsonable_encoder would return an equal copy of it."""
    t = type(o)
    if t is str or t is int or t is float or t is bool or o is None:
        return True
    if depth > 64:
        return False
    if t is dict:
        for k, v in o.items():
            if type(k) is not str or not _native(v, depth + 1):
                return False
        return True
    if t is list or t is tuple:
        for v in o:
            if not _native(v, depth + 1):
                return False
        return True
    return False


def _fast_responses():
    """Route results without a response_model went through jsonable_encoder, which walks every value with a long
    isinstance chain and copies it - on the event loop. For list pages that was 60-70 % of a request's CPU (10-15 ms
    for 50 jobs or 100 datasets) and it stalled every other request of the process meanwhile. Plain JSON data now
    skips it (same JSON out); anything else (models, dates, numpy values, enums...) still takes the encoder."""
    from fastapi import routing as _routing
    orig = _routing.serialize_response
    if getattr(orig, "_sai", False):
        return

    async def serialize_response(*, field=None, response_content=None, **kw):
        if field is None and _native(response_content):
            return response_content
        return await orig(field=field, response_content=response_content, **kw)
    serialize_response._sai = True
    _routing.serialize_response = serialize_response


_tcp_nodelay()
_fast_responses()


@app.on_event("startup")
def _scale_startup():
    """Threads for synchronous routes per API process (SAI_PLATFORM_API_THREADS; anyio's default is 40)."""
    try:
        import anyio.to_thread
        anyio.to_thread.current_default_thread_limiter().total_tokens = _config.API_THREADS
    except Exception:                          # noqa: BLE001 - keep the default
        pass
