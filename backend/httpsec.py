# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""HTTP hardening middleware (docs/THREAT_MODEL.md): security headers and the Content-Security-Policy, the
cross-site request check for cookie-authenticated requests, and request-body size limits. Pure ASGI, installed by
backend/app.py inside the observability middleware (so rejected requests are still logged and counted).

Security headers (every response)
  Content-Security-Policy  scripts and style sheets from the platform only (the SPA has no inline script, no inline
                           event handler and no <style> element; frontend/app.js builds markup with style=""
                           attributes, hence style-src-attr 'unsafe-inline' and nothing else inline); no plugins,
                           no framing (frame-ancestors 'none'), no <base>, forms post to the platform only.
  X-Frame-Options DENY, X-Content-Type-Options nosniff, Referrer-Policy no-referrer, Permissions-Policy (no camera,
  microphone, location, payment, USB, serial ...), Cross-Origin-Opener-Policy same-origin,
  Cross-Origin-Resource-Policy same-origin, Cache-Control no-store on /api and /scim answers that set none, and
  Strict-Transport-Security (config.HSTS) on HTTPS.
Cross-site requests (CSRF)
  The session cookie is SameSite=Lax, which already keeps it off cross-site POSTs. In addition, a state-changing
  request (not GET / HEAD / OPTIONS) without an Authorization header - i.e. one a browser could have sent with the
  cookie - is refused (403) when the browser says it is cross-origin: Sec-Fetch-Site cross-site / same-site, or an
  Origin that is not the platform's own (the Host it was called on, SAI_PLATFORM_PUBLIC_URL, or X-Forwarded-Host from
  a trusted proxy). Requests carrying neither header (non-browser clients) pass. The SAML ACS is exempt: the IdP
  posts it cross-site by design (it is bound to the browser by the RelayState cookie and a signed assertion).
Body size
  Content-Length over the limit is refused before anything is read (413); a chunked body is counted while it is read
  and stops at the limit. Multipart uploads and VPC-worker file uploads: config.MAX_UPLOAD_BYTES (+1 MB of form
  overhead); everything else (JSON, forms, capture pushes): config.MAX_BODY_BYTES (32 MB).
"""

from __future__ import annotations

import contextvars
import json
import re
from urllib.parse import urlsplit

from fastapi import HTTPException

from . import config

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; "
       "img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; frame-src 'none'; "
       "worker-src 'none'; manifest-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
# FastAPI's Swagger UI / ReDoc pages (only with SAI_PLATFORM_API_DOCS=1) load their script from a CDN, inline
DOCS_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; style-src 'self' "
            "'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; img-src 'self' data: "
            "https://fastapi.tiangolo.com https://cdn.redoc.ly; font-src 'self' https://fonts.gstatic.com; "
            "worker-src blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
PERMISSIONS = ("accelerometer=(), camera=(), geolocation=(), gyroscope=(), magnetometer=(), microphone=(), "
               "payment=(), usb=(), serial=(), hid=()")
SAFE = (b"GET", b"HEAD", b"OPTIONS")
CSRF_EXEMPT = re.compile(r"^/api/auth/saml/[^/]+/acs$")
UPLOAD_PATHS = re.compile(r"^/api/vpc/tasks/[^/]+/file$")
# headers a route or dependency adds to the current response (machine-token expiry, backend/auth.py), whatever response
# the route returns (a dict, a 204 Response, a file): set per request by the middleware below
_EXTRA: contextvars.ContextVar[dict | None] = contextvars.ContextVar("sai_response_headers", default=None)


def add_response_headers(headers: dict[str, str]):
    box = _EXTRA.get()
    if box is not None:
        box.update(headers)


def _headers(scope) -> dict[str, str]:
    """Request headers, lower-case names (a repeated header: the last one)."""
    return {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}


def _https(scope) -> bool:
    return scope.get("scheme") == "https" or config.PUBLIC_URL.startswith("https://")


def security_headers(scope) -> list[tuple[bytes, bytes]]:
    path = scope.get("path", "")
    docs = config.API_DOCS and path in ("/docs", "/redoc", "/docs/oauth2-redirect")
    out = [("Content-Security-Policy", DOCS_CSP if docs else CSP), ("X-Frame-Options", "DENY"),
           ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
           ("Permissions-Policy", PERMISSIONS), ("Cross-Origin-Opener-Policy", "same-origin"),
           ("Cross-Origin-Resource-Policy", "same-origin")]
    if config.HSTS and config.HSTS.lower() not in ("0", "off", "false", "no") and _https(scope):
        out.append(("Strict-Transport-Security", config.HSTS))
    if path.startswith(("/api/", "/scim/")):
        out.append(("Cache-Control", "no-store"))
    return [(k.lower().encode(), v.encode()) for k, v in out]


def _own_origins(scope, h: dict[str, str]) -> set[str]:
    """host[:port] values that name this platform."""
    own = {h.get("host", "")}
    if config.PUBLIC_URL:
        own.add(urlsplit(config.PUBLIC_URL).netloc)
    if h.get("x-forwarded-host"):
        from . import ipallow
        client = scope.get("client")
        peer = ipallow.parse_ip(client[0] if client else None)
        if peer is not None and ipallow._in(peer, ipallow._nets(config.TRUSTED_PROXIES or "")):
            own.add(h["x-forwarded-host"].split(",")[0].strip())
    return {o.lower() for o in own if o}


def cross_site(scope) -> str | None:
    """Why this request must be refused as a cross-site state change, or None."""
    if scope.get("method", "GET").encode() in SAFE or CSRF_EXEMPT.match(scope.get("path", "")):
        return None
    h = _headers(scope)
    if h.get("authorization"):
        return None                         # a browser never adds it on its own: not a forged request
    site = h.get("sec-fetch-site", "").lower()
    if site in ("cross-site", "same-site"):
        return f"cross-site request refused (Sec-Fetch-Site: {site})"
    origin = h.get("origin")
    if origin is not None:
        if origin == "null":
            return "cross-site request refused (opaque Origin)"
        o = urlsplit(origin)
        if o.netloc.lower() not in _own_origins(scope, h):
            return "cross-site request refused (Origin is not this platform)"
    return None


def body_limit(scope) -> int:
    h = _headers(scope)
    if h.get("content-type", "").lower().startswith("multipart/form-data") or UPLOAD_PATHS.match(scope.get("path", "")):
        return config.MAX_UPLOAD_BYTES + (1 << 20)
    return config.MAX_BODY_BYTES


class Middleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        extra = security_headers(scope)
        added: dict[str, str] = {}

        async def send_h(message):
            if message["type"] == "http.response.start":
                have = {k.lower() for k, _ in message.get("headers") or []}
                more = [(k.lower().encode(), v.encode("latin-1", "replace")) for k, v in added.items()]
                message = {**message, "headers": list(message.get("headers") or [])
                           + [(k, v) for k, v in extra + more if k not in have]}
            await send(message)

        why = cross_site(scope)
        if why:
            return await _reply(send_h, 403, why)
        limit = body_limit(scope)
        try:
            declared = int(_headers(scope).get("content-length") or 0)
        except ValueError:
            declared = 0
        if declared > limit:
            return await _reply(send_h, 413, f"request body too large (at most {limit} bytes here)")
        seen = 0

        async def receive_limited():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise HTTPException(413, f"request body too large (at most {limit} bytes here)")
            return message

        ctx = _EXTRA.set(added)
        try:
            await self.app(scope, receive_limited, send_h)
        finally:
            _EXTRA.reset(ctx)


async def _reply(send, status: int, detail: str):
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


def install(app):
    app.add_middleware(Middleware)
