# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Per-organisation IP allowlist for the web UI and API tokens (docs/ENTERPRISE.md).

An organisation admin lists the networks (IPv4 / IPv6 addresses or CIDRs) its members may use. With a list set, every
request of a member - browser session or `sai_pat_` API token - and every sign-in (password, OIDC, SAML) must come
from one of them; an empty list switches the check off. SCIM provisioning (backend/scim.py) is not subject to it:
the identity provider calls from its own addresses with an organisation SCIM token.

Client address
  The TCP peer, unless the peer is a trusted proxy (SAI_PLATFORM_TRUSTED_PROXIES: comma-separated addresses /
  CIDRs). Then X-Forwarded-For is read right to left, skipping trusted proxies; the first address that is not one is
  the client (a client cannot forge its way in by sending its own X-Forwarded-For: the entries it adds sit to the left
  of what the trusted proxy appends). An address that cannot be parsed is unknown and fails every non-empty list.
No silent lock-out
  Saving a list that does not contain the saving admin's own current address is refused (409) unless the request
  confirms it (`confirm_lockout`).
Break-glass
  SAI_PLATFORM_IP_ALLOWLIST_BYPASS=1 on the server lets platform admins (admins of the SAI organisation) through
  every list; each bypassed request is audited (`ip_allowlist_bypassed`, at most once a minute per admin). Platform
  admins can also clear any organisation's list (PUT /api/org/ip-allowlist?org_id=...).
"""

from __future__ import annotations

import functools
import ipaddress
import json
import threading
import time

from . import config, db

MAX_ENTRIES = 200
Net = ipaddress.IPv4Network | ipaddress.IPv6Network
Addr = ipaddress.IPv4Address | ipaddress.IPv6Address


class LockoutError(ValueError):
    """The list would exclude the admin who saves it."""


def parse_ip(s: str | None) -> Addr | None:
    """An address as proxies write it: bare, `a.b.c.d:port`, `[v6]:port` or `[v6]`; IPv4-mapped IPv6 as IPv4."""
    s = (s or "").strip().strip('"')
    if not s:
        return None
    cand = [s]
    if s.startswith("[") and "]" in s:
        cand.append(s[1:s.index("]")])
    elif s.count(":") == 1:
        cand.append(s.split(":")[0])
    for x in cand:
        try:
            ip = ipaddress.ip_address(x.split("%")[0])
        except ValueError:
            continue
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            return ip.ipv4_mapped
        return ip
    return None


@functools.lru_cache(maxsize=256)
def _nets(spec: str) -> tuple[Net, ...]:
    out = []
    for item in json.loads(spec) if spec.startswith("[") else spec.split(","):
        item = str(item).strip()
        if item:
            try:
                out.append(ipaddress.ip_network(item, strict=False))
            except ValueError:
                pass                       # a bad trusted-proxy entry is ignored, never widens anything
    return tuple(out)


def _in(ip: Addr | None, nets: tuple[Net, ...]) -> bool:
    return ip is not None and any(ip.version == n.version and ip in n for n in nets)


def client_ip(request) -> Addr | None:
    """The address the request came from (see the module docstring for X-Forwarded-For)."""
    peer = parse_ip(request.client.host if request.client else None)
    trusted = _nets(config.TRUSTED_PROXIES or "")
    if not trusted or not _in(peer, trusted):
        return peer
    hops = [h for v in request.headers.getlist("x-forwarded-for") for h in v.split(",") if h.strip()]
    if not hops:
        return peer
    ip = peer
    for h in reversed(hops):
        ip = parse_ip(h)
        if ip is None:
            return None                    # garbage in the chain: unknown, not guessed
        if not _in(ip, trusted):
            return ip
    return ip                              # every hop is a trusted proxy: the leftmost


def client_str(request) -> str | None:
    ip = client_ip(request)
    return str(ip) if ip is not None else (request.client.host if request.client else None)


def clean(items) -> list[str]:
    """The list as stored: normalised networks (host bits dropped), duplicates removed, order kept."""
    if isinstance(items, str):
        items = [x for line in items.splitlines() for x in line.split(",")]
    if not isinstance(items, list):
        raise ValueError("the allowlist is a list of IP addresses or CIDR networks")
    out: list[str] = []
    for it in items:
        s = str(it).split("#")[0].strip()
        if not s:
            continue
        try:
            n = ipaddress.ip_network(s, strict=False)
        except ValueError:
            raise ValueError(f"not an IP address or CIDR network: {s[:60]}") from None
        if isinstance(n, ipaddress.IPv6Network) and n.network_address.ipv4_mapped:
            n = ipaddress.ip_network(f"{n.network_address.ipv4_mapped}/{max(0, n.prefixlen - 96)}", strict=False)
        if str(n) not in out:
            out.append(str(n))
    if len(out) > MAX_ENTRIES:
        raise ValueError(f"at most {MAX_ENTRIES} entries")
    return out


def get(org_id: str | None) -> list[str]:
    if not org_id:
        return []
    with db.conn() as c:
        r = c.execute("SELECT ip_allowlist FROM org_security WHERE org_id=?", (org_id,)).fetchone()
    return db.uj(r[0], []) if r and r[0] else []


def allows(entries: list[str] | str | None, ip: Addr | None) -> bool:
    """True when the list is empty or contains `ip`."""
    if not entries:
        return True
    spec = entries if isinstance(entries, str) else json.dumps(entries)
    return _in(ip, _nets(spec))


def set_list(org_id: str, by: dict, items, admin_ip: Addr | None, confirm: bool = False) -> list[str]:
    """Save the organisation's list. Refused (LockoutError) when it excludes the saving admin's own address - for
    their own organisation - unless `confirm`."""
    entries = clean(items)
    if entries and by.get("org_id") == org_id and not allows(entries, admin_ip) and not confirm:
        raise LockoutError(f"this list does not include your current address ({admin_ip or 'unknown'}): saving it "
                           "would sign you out of the organisation. Add your address, or confirm to save anyway")
    with db.conn() as c:
        c.execute("INSERT INTO org_security (org_id, require_2fa, sso_required, ip_allowlist, updated, updated_by)"
                  " VALUES (?,0,0,?,?,?) ON CONFLICT(org_id) DO UPDATE SET ip_allowlist=excluded.ip_allowlist,"
                  " updated=excluded.updated, updated_by=excluded.updated_by",
                  (org_id, db.j(entries) if entries else None, db.now(), by.get("id")))
    return entries


_bypass_seen: dict[str, float] = {}
_bypass_lock = threading.Lock()


def check(u: dict, entries, ip: Addr | None) -> None:
    """Raise PermissionError when the user's organisation list excludes `ip` (platform admins pass while the
    break-glass switch is on; audited)."""
    if allows(entries, ip):
        return
    from . import auth
    if config.IP_ALLOWLIST_BYPASS and auth.has(u, "platform_admin"):
        now = time.time()
        with _bypass_lock:
            due = now - _bypass_seen.get(u["id"], 0) > 60
            if due:
                _bypass_seen[u["id"]] = now
        if due:
            auth.audit(u, "ip_allowlist_bypassed", u["id"], {"ip": str(ip) if ip else None})
        return
    raise PermissionError(f"your organisation does not allow access from this network ({ip or 'unknown address'})")
