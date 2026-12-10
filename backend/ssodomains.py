# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Proof of ownership of single sign-on email domains (round 20, docs/ENTERPRISE.md "Verified domains").

An email domain routes sign-in to an organisation's identity provider (sign-in page discovery), lets the IdP create
new accounts just in time, and lets the organisation require single sign-on. Before round 20 the first organisation
to enable a domain owned it. Now a domain must be proven:

  claim    every domain of an OIDC / SAML configuration (or one added on its own) gets a row (org, domain) with a
           random token. Several organisations may claim the same domain; claims alone grant nothing.
  publish  the organisation's DNS admin publishes   _sai-verify.<domain>  TXT  "sai-domain-verification=<token>"
  verify   an organisation admin clicks Verify: the platform looks the record up (backend/dnstxt.py) and marks the
           domain verified for that organisation. One organisation per verified domain (a unique index); a domain
           verified by another organisation answers 409 - SAI support moves it.
  manual   platform admins can mark a domain verified for an organisation (an out-of-band check; audit logged as
           sso_domain_verified with method "manual"), and move a verified domain to another organisation.

Only a usable domain routes discovery (`sso.for_email`), provisions new users just in time (`sso.provision`) and
allows turning on "require single sign-on" (`auth.set_policy`). Members already linked to the organisation's IdP, or
existing users of the organisation matched by email, still sign in. A domain is usable by an organisation when it is
verified for it, or - while no other organisation has verified it - when it is
  legacy   configured and enabled before round 20 (rows created once at the first start-up after the upgrade), until
           its deadline: SAI_PLATFORM_SSO_LEGACY_DOMAIN_DAYS (default 30) after that start-up, or
  allowed  SAI_PLATFORM_SSO_UNVERIFIED_DOMAINS=allow: unverified domains work as before round 20 (a single-customer
           install, where the one organisation owns every domain), with the old first-enabled-wins exclusivity.
"""

from __future__ import annotations

import secrets

from . import config, db, dnstxt

RECORD = "_sai-verify"
VALUE_PREFIX = "sai-domain-verification="
BACKFILL_KEY = "sso_domains_backfill_r20"


class DomainError(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def record_name(domain: str) -> str:
    return f"{RECORD}.{domain}"


def allow_unverified() -> bool:
    return config.SSO_UNVERIFIED_DOMAINS in ("allow", "1", "true", "yes", "on")


def _clean(domain: str) -> str:
    from . import sso
    try:
        d = sso._clean_domains([domain])
    except sso.SSOError as e:
        raise DomainError(str(e)) from None
    if len(d) != 1:
        raise DomainError("give one email domain (e.g. example.com)")
    return d[0]


def _rows(where: str, args: tuple) -> list[dict]:
    with db.conn() as c:
        return [db.row(r) for r in c.execute("SELECT * FROM sso_domains WHERE " + where, args)]


def get(org_id: str, domain: str) -> dict | None:
    r = _rows("org_id=? AND domain=?", (org_id, domain))
    return r[0] if r else None


def verified_owner(domain: str) -> str | None:
    r = _rows("domain=? AND status='verified'", (domain,))
    return r[0]["org_id"] if r else None


def _usable_row(r: dict | None, owner: str | None, org_id: str) -> bool:
    if owner is not None:
        return owner == org_id
    if allow_unverified():
        return True
    return bool(r and r["status"] == "legacy" and (r["legacy_until"] or 0) > db.now())


def usable(org_id: str, domain: str) -> bool:
    """May this organisation's single sign-on use this domain for discovery, just-in-time accounts and enforcement?"""
    return _usable_row(get(org_id, domain), verified_owner(domain), org_id)


def usable_map(domain: str) -> dict[str, bool]:
    """org_id -> usable, for every organisation with a row for the domain (discovery: one query)."""
    rows = _rows("domain=?", (domain,))
    owner = next((r["org_id"] for r in rows if r["status"] == "verified"), None)
    return {r["org_id"]: _usable_row(r, owner, r["org_id"]) for r in rows}


def configured_domains(org_id: str) -> list[str]:
    """The domains of the organisation's enabled OIDC and SAML configurations."""
    with db.conn() as c:
        r = db.row(c.execute("SELECT sso_enabled, sso_config, saml_enabled, saml_config FROM org_security"
                             " WHERE org_id=?", (org_id,)).fetchone()) or {}
    out = set()
    for en, col in (("sso_enabled", "sso_config"), ("saml_enabled", "saml_config")):
        if r.get(en):
            out.update((db.uj(r.get(col), {}) or {}).get("domains", []))
    return sorted(out)


def usable_domains(org_id: str) -> list[str]:
    return [d for d in configured_domains(org_id) if usable(org_id, d)]


def ensure(org_id: str, domains: list[str], by: str | None = None):
    """A claim (pending row with its own token) for each domain the organisation does not have a row for yet."""
    now = db.now()
    with db.conn() as c:
        for d in domains:
            if not c.execute("SELECT 1 FROM sso_domains WHERE org_id=? AND domain=?", (org_id, d)).fetchone():
                c.execute("INSERT INTO sso_domains (org_id, domain, token, status, created, created_by)"
                          " VALUES (?,?,?,?,?,?) ON CONFLICT (org_id, domain) DO NOTHING",
                          (org_id, d, secrets.token_urlsafe(24), "pending", now, by))


def claim(org_id: str, domain: str, by: str) -> dict:
    d = _clean(domain)
    ensure(org_id, [d], by)
    return public(get(org_id, d))


def public(r: dict, owner: str | None = None) -> dict:
    """A row as the organisation's admins see it: the record to publish and whether the domain works."""
    owner = verified_owner(r["domain"]) if owner is None else owner
    now = db.now()
    return {"domain": r["domain"], "status": r["status"], "record_name": record_name(r["domain"]),
            "record_type": "TXT", "record_value": VALUE_PREFIX + r["token"], "verified": r["verified"],
            "method": r["method"], "legacy_until": r["legacy_until"] if r["status"] == "legacy" else None,
            "legacy_expired": r["status"] == "legacy" and (r["legacy_until"] or 0) <= now,
            "usable": _usable_row(r, owner if owner else None, r["org_id"]),
            "verified_by_another_org": bool(owner and owner != r["org_id"]), "checked": r["checked"],
            "last_error": r["last_error"]}


def list_for(org_id: str) -> list[dict]:
    """Every claim of the organisation (the configured domains get one when missing)."""
    ensure(org_id, configured_domains(org_id))
    return [public(r) for r in _rows("org_id=? ORDER BY domain", (org_id,))]


def verify(org_id: str, domain: str, by: str) -> dict:
    """Look up the TXT record and mark the domain verified for this organisation when it holds the token."""
    d = _clean(domain)
    ensure(org_id, [d], by)
    r = get(org_id, d)
    if r["status"] == "verified":
        return public(r)
    owner = verified_owner(d)
    if owner and owner != org_id:
        raise DomainError(f"{d} is verified by another organisation; ask SAI support to move it", 409)
    want = VALUE_PREFIX + r["token"]
    now = db.now()
    try:
        found = dnstxt.resolver().txt(record_name(d))
    except dnstxt.DNSError as e:
        _checked(org_id, d, now, f"DNS lookup failed: {e}"[:300])
        raise DomainError(f"the DNS lookup of {record_name(d)} failed ({e}); try again later", 502) from None
    if want not in [x.strip() for x in found]:
        why = (f"no TXT record at {record_name(d)}" if not found else
               f"{len(found)} TXT record(s) at {record_name(d)}, none is {want}")
        _checked(org_id, d, now, why)
        raise DomainError(f"not verified: {why} (DNS changes can take a while to appear)", 400)
    _set_verified(org_id, d, by, "dns", now)
    return public(get(org_id, d))


def _checked(org_id: str, d: str, now: float, err: str | None):
    with db.conn() as c:
        c.execute("UPDATE sso_domains SET checked=?, last_error=? WHERE org_id=? AND domain=?", (now, err, org_id, d))


def _set_verified(org_id: str, d: str, by: str, method: str, now: float):
    try:
        with db.conn() as c:
            c.execute("UPDATE sso_domains SET status='verified', verified=?, verified_by=?, method=?, checked=?,"
                      " last_error=NULL, legacy_until=NULL WHERE org_id=? AND domain=?",
                      (now, by, method, now, org_id, d))
    except db.IntegrityError:                    # another organisation verified it a moment earlier
        raise DomainError(f"{d} is verified by another organisation; ask SAI support to move it", 409) from None


def mark_verified(org_id: str, domain: str, by: str, move: bool = False) -> dict:
    """Platform admins: mark a domain verified for an organisation after an out-of-band check. `move`: take it from
    the organisation that has it verified now (that one's claim goes back to pending). Returns the new row and the
    organisation it was moved from."""
    d = _clean(domain)
    owner = verified_owner(d)
    if owner == org_id:
        return {**public(get(org_id, d)), "moved_from": None}
    if owner and not move:
        raise DomainError(f"{d} is verified by another organisation ({owner}); move it explicitly", 409)
    ensure(org_id, [d], by)
    now = db.now()
    if owner:
        with db.conn() as c:
            c.execute("UPDATE sso_domains SET status='pending', verified=NULL, verified_by=NULL, method=NULL"
                      " WHERE org_id=? AND domain=?", (owner, d))
    _set_verified(org_id, d, by, "manual", now)
    return {**public(get(org_id, d)), "moved_from": owner}


def backfill_legacy() -> int:
    """First start-up after the upgrade (once): the domains of SSO configurations enabled at that moment keep working
    as `legacy` until SAI_PLATFORM_SSO_LEGACY_DOMAIN_DAYS from now. Later configurations start pending."""
    if db.get_setting(BACKFILL_KEY):
        return 0
    now = db.now()
    until = now + config.SSO_LEGACY_DOMAIN_DAYS * 86400
    n = 0
    with db.conn() as c:
        orgs = [r[0] for r in c.execute("SELECT org_id FROM org_security WHERE sso_enabled=1 OR saml_enabled=1")]
    for org_id in orgs:
        for d in configured_domains(org_id):
            with db.conn() as c:
                if c.execute("SELECT 1 FROM sso_domains WHERE org_id=? AND domain=?", (org_id, d)).fetchone():
                    continue
                c.execute("INSERT INTO sso_domains (org_id, domain, token, status, created, created_by, legacy_until)"
                          " VALUES (?,?,?,?,?,?,?)", (org_id, d, secrets.token_urlsafe(24), "legacy", now,
                                                      "migration", until))
                n += 1
    db.set_setting(BACKFILL_KEY, {"at": now, "domains": n, "legacy_until": until})
    return n
