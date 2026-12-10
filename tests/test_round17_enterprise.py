# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 17 - enterprise access: OIDC single sign-on (against a mock IdP served through a monkeypatched HTTPS fetch;
no real network), TOTP two-factor sign-in with recovery codes, scoped personal API tokens, audit-log export."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import tempfile
import time
import uuid
from urllib.parse import parse_qs, unquote, urlsplit

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import jwt  # noqa: E402
import pytest  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec, rsa  # noqa: E402

from backend import apitokens, auth, connectors, db, mfa, sso  # noqa: E402

db.init()


@pytest.fixture(autouse=True)
def _unverified_sso_domains(monkeypatch):
    """These single sign-on tests use made-up email domains that no DNS can prove: they run with unverified domains
    allowed (the pre-round-20 behaviour, SAI_PLATFORM_SSO_UNVERIFIED_DOMAINS=allow). Domain proof itself:
    tests/test_round20_security.py."""
    from backend import config as _config
    monkeypatch.setattr(_config, "SSO_UNVERIFIED_DOMAINS", "allow")


def _client():
    from fastapi.testclient import TestClient

    from backend.app import app
    return TestClient(app)


def _login(c, email, pw):
    r = c.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return r.json()


def _h(c, email, pw):
    return {"Authorization": f"Bearer {_login(c, email, pw)['token']}"}


def _admin(c):
    return _h(c, os.environ["SAI_PLATFORM_ADMIN_EMAIL"], os.environ["SAI_PLATFORM_ADMIN_PASSWORD"])


def _org(c, ah, roles=("admin", "engineer")):
    """A customer organisation with one password user per role: (org, {role: (email, headers)})."""
    tag = uuid.uuid4().hex[:6]
    org = c.post("/api/admin/orgs", headers=ah, json={"name": f"Ent {tag}", "tier": "professional"}).json()
    out = {}
    for role in roles:
        email = f"{role}-{tag}@pw-{tag}.test"
        r = c.post("/api/admin/users", headers=ah, json={"email": email, "name": role, "role": role,
                                                         "password": "password-123", "org_id": org["id"]})
        assert r.status_code == 200, r.text
        out[role] = (email, _h(c, email, "password-123"))
    return org, out


# ---- a mock OpenID Connect provider -------------------------------------------------------------------------------
class MockIdP:
    def __init__(self, alg="RS256"):
        self.issuer = f"https://idp-{uuid.uuid4().hex[:8]}.example.com"
        self.alg = alg
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048) if alg == "RS256" \
            else ec.generate_private_key(ec.SECP256R1())
        self.kid = "k1"
        self.client_id, self.client_secret = "sai-platform", "s3cret-" + uuid.uuid4().hex[:6]
        self.codes: dict[str, dict] = {}
        self.claims: dict = {}            # overrides for the next ID token (None deletes a claim)
        self.sign_with = None             # another private key: a bad signature
        self.header: dict = {}
        self.calls: list[tuple[str, str]] = []
        self.auth_methods = ["client_secret_basic"]

    def jwk(self):
        algo = jwt.algorithms.RSAAlgorithm if self.alg == "RS256" else jwt.algorithms.ECAlgorithm
        k = json.loads(algo.to_jwk(self.key.public_key()))
        return {**k, "kid": self.kid, "use": "sig", "alg": self.alg}

    def authorize(self, url: str, email: str, sub: str | None = None) -> tuple[str, str]:
        """What the IdP does after the user signs in: a code bound to the request. Returns (code, state)."""
        q = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        assert url.startswith(self.issuer + "/authorize?")
        assert q["response_type"] == "code" and q["client_id"] == self.client_id and "openid" in q["scope"]
        assert q["code_challenge_method"] == "S256" and len(q["code_challenge"]) >= 43
        code = uuid.uuid4().hex
        self.codes[code] = {**q, "email": email, "sub": sub or "sub-" + email}
        return code, q["state"]

    def id_token(self, req: dict) -> str:
        now = int(time.time())
        claims = {"iss": self.issuer, "aud": self.client_id, "sub": req["sub"], "email": req["email"],
                  "email_verified": True, "name": "SSO " + req["email"].split("@")[0], "iat": now, "exp": now + 300,
                  "nonce": req["nonce"]}
        for k, v in self.claims.items():
            if v is None:
                claims.pop(k, None)
            else:
                claims[k] = v
        return jwt.encode(claims, self.sign_with or self.key, algorithm=self.header.get("alg", self.alg),
                          headers={"kid": self.kid, **self.header})

    def https(self, method, url, headers=None, body=None, limit=None, dest=None):
        self.calls.append((method, url))
        assert url.startswith("https://")
        if method == "GET" and url == self.issuer + "/.well-known/openid-configuration":
            return 200, {}, json.dumps({
                "issuer": self.issuer, "authorization_endpoint": self.issuer + "/authorize",
                "token_endpoint": self.issuer + "/token", "jwks_uri": self.issuer + "/jwks",
                "id_token_signing_alg_values_supported": [self.alg],
                "token_endpoint_auth_methods_supported": self.auth_methods}).encode()
        if method == "GET" and url == self.issuer + "/jwks":
            return 200, {}, json.dumps({"keys": [self.jwk()]}).encode()
        if method == "POST" and url == self.issuer + "/token":
            form = {k: v[0] for k, v in parse_qs(body.decode()).items()}
            if "client_secret_basic" in self.auth_methods:
                cid, _, sec = base64.b64decode(headers["Authorization"].split()[1]).decode().partition(":")
            else:
                cid, sec = form["client_id"], form["client_secret"]
            if (cid, unquote(sec)) != (self.client_id, self.client_secret):
                return 401, {}, b'{"error": "invalid_client"}'
            req = self.codes.pop(form.get("code"), None)
            if not req or form["redirect_uri"] != req["redirect_uri"]:
                return 400, {}, b'{"error": "invalid_grant"}'
            chal = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).decode().rstrip("=")
            if chal != req["code_challenge"]:
                return 400, {}, b'{"error": "invalid_grant", "error_description": "PKCE"}'
            return 200, {}, json.dumps({"access_token": "at", "token_type": "Bearer",
                                        "id_token": self.id_token(req)}).encode()
        return 404, {}, b"{}"


@pytest.fixture
def idp(monkeypatch):
    i = MockIdP()
    monkeypatch.setattr(connectors, "https", i.https)
    sso.clear_cache()
    return i


def _configure(c, h, idp, domains, **extra):
    r = c.put("/api/org/sso", headers=h, json={"issuer": idp.issuer, "client_id": idp.client_id,
                                               "client_secret": idp.client_secret, "domains": domains,
                                               "default_role": "researcher", **extra})
    assert r.status_code == 200, r.text
    return r.json()


def _sso_login(c, org_id, idp, email, sub=None):
    """The browser round trip; returns the callback response (302)."""
    r = c.get(f"/api/auth/sso/{org_id}/start", params={"next": "/#/projects"}, follow_redirects=False)
    assert r.status_code == 302, r.text
    code, state = idp.authorize(r.headers["location"], email, sub)
    return c.get("/api/auth/sso/callback", params={"code": code, "state": state}, follow_redirects=False)


def _sso_error(r) -> str:
    assert r.status_code == 302
    loc = r.headers["location"]
    assert "sso_error=" in loc, loc
    return unquote(loc.split("sso_error=")[1].split("#")[0])


# ---- OIDC ---------------------------------------------------------------------------------------------------------
def test_oidc_end_to_end_jit_provisioning(idp):
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        h = us["admin"][1]
        dom = f"corp-{uuid.uuid4().hex[:6]}.example"
        cfg = _configure(c, h, idp, [dom, "OTHER.example"])
        assert cfg["client_secret_set"] and "client_secret" not in cfg and cfg["domains"] == sorted([dom, "other.example"])
        # the secret is encrypted at rest
        with db.conn() as cc:
            blob = cc.execute("SELECT sso_secret FROM org_security WHERE org_id=?", (org["id"],)).fetchone()[0]
        assert idp.client_secret not in blob
        sec = c.get("/api/org/security", headers=h).json()
        assert sec["redirect_uri"].endswith("/api/auth/sso/callback") and sec["sso"]["enabled"]
        assert c.post("/api/org/sso/test", headers=h).json()["signing_keys"] == 1
        assert c.get("/api/auth/sso/discover", params={"email": f"x@{dom}"}).json()["start"] == \
            f"/api/auth/sso/{org['id']}/start"
        assert c.get("/api/auth/sso/discover", params={"email": "x@nowhere.example"}).json() == {"sso": False}

    with _client() as c:          # a fresh browser
        email = f"new.person@{dom}"
        r = _sso_login(c, org["id"], idp, email)
        assert r.status_code == 302 and r.headers["location"] == "/#/projects", r.headers.get("location")
        me = c.get("/api/me").json()       # the session cookie
        assert me["email"] == email and me["org_id"] == org["id"] and me["role"] == "researcher"
        # a JIT user has no password
        assert c.post("/api/auth/login", json={"email": email, "password": auth.NO_PASSWORD}).status_code == 401
        # second sign-in: the same user (linked by iss/sub), no duplicate
        uid = me["id"]
    with _client() as c:
        assert _sso_login(c, org["id"], idp, email).headers["location"] == "/#/projects"
        assert c.get("/api/me").json()["id"] == uid
    assert sum(1 for u in auth.users(org["id"]) if u["email"] == email) == 1
    # discovery and JWKS were fetched once (cached), the token endpoint twice
    assert idp.calls.count(("GET", idp.issuer + "/.well-known/openid-configuration")) == 1
    assert idp.calls.count(("GET", idp.issuer + "/jwks")) == 1
    assert idp.calls.count(("POST", idp.issuer + "/token")) == 2
    log = [a["action"] for a in auth.audit_log(org["id"], 100)]
    assert "user_provisioned_sso" in log and "sso_configured" in log


def test_oidc_es256_and_client_secret_post(monkeypatch):
    i = MockIdP("ES256")
    i.auth_methods = ["client_secret_post"]
    monkeypatch.setattr(connectors, "https", i.https)
    with _client() as c:
        org, us = _org(c, _admin(c))
        dom = f"es-{uuid.uuid4().hex[:6]}.example"
        _configure(c, us["admin"][1], i, [dom])
    with _client() as c:
        assert _sso_login(c, org["id"], i, f"a@{dom}").headers["location"] == "/#/projects"
        assert c.get("/api/me").json()["email"] == f"a@{dom}"


@pytest.mark.parametrize("case", ["bad_signature", "wrong_aud", "wrong_nonce", "expired", "wrong_iss", "hs256",
                                  "unknown_kid", "unverified_email"])
def test_oidc_rejects_bad_id_tokens(idp, case):
    with _client() as c:
        org, us = _org(c, _admin(c))
        dom = f"bad-{uuid.uuid4().hex[:6]}.example"
        _configure(c, us["admin"][1], idp, [dom])
    if case == "bad_signature":
        idp.sign_with = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    elif case == "wrong_aud":
        idp.claims = {"aud": "someone-else"}
    elif case == "wrong_nonce":
        idp.claims = {"nonce": "replayed-nonce"}
    elif case == "expired":
        idp.claims = {"exp": int(time.time()) - 3600, "iat": int(time.time()) - 7200}
    elif case == "wrong_iss":
        idp.claims = {"iss": "https://evil.example.com"}
    elif case == "hs256":
        idp.sign_with, idp.header = idp.client_secret.ljust(32, "x"), {"alg": "HS256"}
    elif case == "unknown_kid":
        idp.header = {"kid": "rotated-away"}
    elif case == "unverified_email":
        idp.claims = {"email_verified": False}
    with _client() as c:
        msg = _sso_error(_sso_login(c, org["id"], idp, f"user@{dom}"))
        assert c.get("/api/me").status_code == 401, msg
    expect = {"bad_signature": "signature", "wrong_aud": "aud", "wrong_nonce": "nonce", "expired": "expired",
              "wrong_iss": "iss", "hs256": "HS256", "unknown_kid": "key", "unverified_email": "not verified"}[case]
    assert expect in msg, msg
    assert not [u for u in auth.users(org["id"]) if u["email"] == f"user@{dom}"]     # nobody provisioned


def test_oidc_state_cookie_pkce_and_single_use(idp):
    with _client() as c:
        org, us = _org(c, _admin(c))
        dom = f"st-{uuid.uuid4().hex[:6]}.example"
        _configure(c, us["admin"][1], idp, [dom])
        r = c.get(f"/api/auth/sso/{org['id']}/start", follow_redirects=False)
        code, state = idp.authorize(r.headers["location"], f"a@{dom}")
    with _client() as other:      # the callback in a browser that did not start the sign-in (login CSRF)
        assert "not started in this browser" in _sso_error(
            other.get("/api/auth/sso/callback", params={"code": code, "state": state}, follow_redirects=False))
    with _client() as c:
        r = c.get(f"/api/auth/sso/{org['id']}/start", follow_redirects=False)
        code, state = idp.authorize(r.headers["location"], f"a@{dom}")
        ok = c.get("/api/auth/sso/callback", params={"code": code, "state": state}, follow_redirects=False)
        assert ok.headers["location"] == "/"
        c.cookies.set("sai_sso_state", state, path="/api/auth/sso")
        again = c.get("/api/auth/sso/callback", params={"code": code, "state": state}, follow_redirects=False)
        assert "already used" in _sso_error(again)
        # an IdP error is shown, not a crash
        assert "access_denied" in _sso_error(c.get("/api/auth/sso/callback", params={"error": "access_denied"},
                                                   follow_redirects=False))
    # unknown / unconfigured organisation
    with _client() as c:
        assert c.get("/api/auth/sso/org_nope/start", follow_redirects=False).status_code == 404


def test_oidc_domain_restriction_and_org_isolation(idp):
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        other_org, other = _org(c, ah, roles=("engineer",))
        dom = f"dom-{uuid.uuid4().hex[:6]}.example"
        _configure(c, us["admin"][1], idp, [dom])
    with _client() as c:
        assert "not an allowed email domain" in _sso_error(_sso_login(c, org["id"], idp, "eve@gmail.com"))
    # an email of another organisation's user (the IdP of org A cannot sign in a user of org B)
    victim = other["engineer"][0]
    victim_dom = victim.rpartition("@")[2]
    with _client() as c:
        h = us["admin"][1]
        r = c.put("/api/org/sso", headers=h, json={"issuer": idp.issuer, "client_id": idp.client_id,
                                                   "domains": [dom, victim_dom], "default_role": "engineer"})
        assert r.status_code == 200, r.text
        assert "another organisation" in _sso_error(_sso_login(c, org["id"], idp, victim))
        assert c.get("/api/me").status_code == 401
    # an existing password user of the organisation is matched by email (not duplicated)
    member = us["engineer"][0]
    with _client() as c:
        h = us["admin"][1]
        c.put("/api/org/sso", headers=h, json={"issuer": idp.issuer, "client_id": idp.client_id,
                                               "domains": [dom, member.rpartition("@")[2]], "default_role": "engineer"})
        assert _sso_login(c, org["id"], idp, member).headers["location"] == "/#/projects"
        assert c.get("/api/me").json()["email"] == member and c.get("/api/me").json()["role"] == "engineer"


def test_sso_config_validation_and_secret_binding(idp):
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        h, eh = us["admin"][1], us["engineer"][1]
        base = {"issuer": idp.issuer, "client_id": "x", "client_secret": "s", "domains": ["ok.example"]}
        assert c.put("/api/org/sso", headers=eh, json=base).status_code == 403          # not an admin
        for bad in ({"issuer": "http://idp.example.com"}, {"domains": []}, {"domains": ["not a domain"]},
                    {"default_role": "admin"}, {"client_id": ""}):
            assert c.put("/api/org/sso", headers=h, json={**base, **bad}).status_code == 400, bad
        assert c.put("/api/org/sso", headers=h, json=base).status_code == 200
        # a new issuer needs the secret again
        r = c.put("/api/org/sso", headers=h, json={**base, "issuer": "https://other-idp.example.com",
                                                   "client_secret": ""})
        assert r.status_code == 400 and "secret again" in r.text
        # platform admin manages another organisation's SSO; an org admin cannot
        assert c.get("/api/org/security", headers=ah, params={"org_id": org["id"]}).json()["sso"]["client_id"] == "x"
        o2, us2 = _org(c, ah, roles=("admin",))
        assert c.get("/api/org/security", headers=us2["admin"][1], params={"org_id": org["id"]}).status_code == 404


def test_sso_required_blocks_password_login(idp):
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah, roles=("admin", "engineer"))
        h = us["admin"][1]
        dom = f"req-{uuid.uuid4().hex[:6]}.example"
        # cannot require SSO before it is set up
        assert c.put("/api/org/security", headers=h, json={"sso_required": True}).status_code == 400
        _configure(c, h, idp, [dom])
        assert c.put("/api/org/security", headers=h, json={"sso_required": True}).json()["sso_required"]
        for email, _ in us.values():          # members (the org admin too) cannot use their password any more
            r = c.post("/api/auth/login", json={"email": email, "password": "password-123"})
            assert r.status_code == 401 and "single sign-on" in r.json()["detail"]
        assert _sso_login(c, org["id"], idp, f"m@{dom}").headers["location"] == "/#/projects"
        # turning SSO off lifts the requirement
        c2 = c.put("/api/org/sso", headers=ah, params={"org_id": org["id"]},
                   json={"issuer": idp.issuer, "client_id": idp.client_id, "domains": [dom], "enabled": False})
        assert c2.status_code == 200 and not c2.json()["sso_required"]
        assert c.post("/api/auth/login", json={"email": us["engineer"][0], "password": "password-123"}).status_code == 200


def test_sso_required_excepts_platform_admins(idp):
    with _client() as c:
        ah = _admin(c)
        try:
            _configure(c, ah, idp, [f"plat-{uuid.uuid4().hex[:6]}.example"])
            assert c.put("/api/org/security", headers=ah, json={"sso_required": True}).status_code == 200
            _admin(c)                           # the break-glass path still works
            staff = f"staff-{uuid.uuid4().hex[:6]}@test.local"
            c.post("/api/admin/users", headers=ah, json={"email": staff, "name": "Staff", "role": "engineer",
                                                         "password": "password-123"})
            assert c.post("/api/auth/login", json={"email": staff, "password": "password-123"}).status_code == 401
        finally:
            auth.set_policy(auth.PLATFORM_ORG, "test", sso_required=False)
            with db.conn() as cc:
                cc.execute("DELETE FROM org_security WHERE org_id=?", (auth.PLATFORM_ORG,))


# ---- TOTP ---------------------------------------------------------------------------------------------------------
def test_totp_rfc6238_vectors():
    secret = base64.b32encode(b"12345678901234567890").decode()
    for t, code in ((59, "287082"), (1111111109, "081804"), (1234567890, "005924"), (2000000000, "279037")):
        assert mfa.totp(secret, t) == code
    uri = mfa.otpauth_uri("JBSWY3DPEHPK3PXP", "a@b.c")
    assert uri.startswith("otpauth://totp/SAI%20Platform:a@b.c?secret=JBSWY3DPEHPK3PXP") and "issuer=SAI" in uri


def _enrol(c, h):
    r = c.post("/api/me/2fa/enrol", headers=h)
    assert r.status_code == 200, r.text
    secret = r.json()["secret"]
    assert r.json()["otpauth_uri"].startswith("otpauth://totp/")
    assert c.post("/api/me/2fa/confirm", headers=h, json={"code": "000000" if mfa.totp(secret) != "000000"
                                                          else "111111"}).status_code == 400
    r = c.post("/api/me/2fa/confirm", headers=h, json={"code": mfa.totp(secret)})
    assert r.status_code == 200, r.text
    return secret, r.json()["recovery_codes"]


def test_totp_enrol_login_replay_and_recovery_codes():
    with _client() as c:
        org, us = _org(c, _admin(c), roles=("engineer",))
        email, h = us["engineer"]
        secret, codes = _enrol(c, h)
        assert len(codes) == 10 and len(set(codes)) == 10
        with db.conn() as cc:      # recovery codes hashed, TOTP secret encrypted
            stored = [r[0] for r in cc.execute("SELECT code_hash FROM mfa_recovery WHERE user_id IN "
                                               "(SELECT id FROM users WHERE email=?)", (email,))]
            enc = cc.execute("SELECT secret FROM user_mfa WHERE user_id IN (SELECT id FROM users WHERE email=?)",
                             (email,)).fetchone()[0]
        assert codes[0] not in stored and len(stored) == 10 and secret not in enc
        assert c.get("/api/me/security", headers=h).json()["mfa"]["enabled"]

        r = _login(c, email, "password-123")
        assert r["mfa_required"] and "token" not in r and "user" not in r
        # the code used for enrolment is spent (same step): a replay is refused
        bad = c.post("/api/auth/2fa", json={"mfa_token": r["mfa_token"], "code": mfa.totp(secret)})
        assert bad.status_code == 400 and "already used" in bad.json()["detail"]
        nxt = mfa.totp(secret, time.time() + mfa.PERIOD)          # the next step (clock drift window)
        ok = c.post("/api/auth/2fa", json={"mfa_token": r["mfa_token"], "code": nxt})
        assert ok.status_code == 200, ok.text
        assert c.get("/api/me", headers={"Authorization": f"Bearer {ok.json()['token']}"}).json()["email"] == email
        # the ticket is single use; the same code again is a replay
        assert c.post("/api/auth/2fa", json={"mfa_token": r["mfa_token"], "code": nxt}).status_code == 401
        r2 = _login(c, email, "password-123")
        assert c.post("/api/auth/2fa", json={"mfa_token": r2["mfa_token"], "code": nxt}).status_code == 400
        # a recovery code works once
        ok = c.post("/api/auth/2fa", json={"mfa_token": r2["mfa_token"], "code": codes[0]})
        assert ok.status_code == 200 and ok.json()["recovery_codes_left"] == 9
        r3 = _login(c, email, "password-123")
        assert c.post("/api/auth/2fa", json={"mfa_token": r3["mfa_token"], "code": codes[0]}).status_code == 400
        # a garbage ticket
        assert c.post("/api/auth/2fa", json={"mfa_token": "mfa_nope", "code": "123456"}).status_code == 401
        # disabling needs a valid code
        assert c.post("/api/me/2fa/disable", headers=h, json={"code": "nonsense"}).status_code == 400
        assert c.post("/api/me/2fa/disable", headers=h, json={"code": codes[1]}).status_code == 200
        assert "token" in _login(c, email, "password-123")


def test_totp_rate_limited_and_ticket_tries():
    with _client() as c:
        org, us = _org(c, _admin(c), roles=("engineer",))
        email, h = us["engineer"]
        secret, _ = _enrol(c, h)
        r = _login(c, email, "password-123")
        wrong = "000000" if mfa.totp(secret) != "000000" else "111111"
        for _ in range(mfa.CHALLENGE_TRIES):
            assert c.post("/api/auth/2fa", json={"mfa_token": r["mfa_token"], "code": wrong}).status_code == 400
        assert c.post("/api/auth/2fa", json={"mfa_token": r["mfa_token"], "code": wrong}).status_code == 401
        # the per-user throttle (DB-backed, 10 failures / 15 min) stops even a right code
        n = mfa.CHALLENGE_TRIES
        while n < auth.FAIL_MAX:
            r = _login(c, email, "password-123")
            assert c.post("/api/auth/2fa", json={"mfa_token": r["mfa_token"], "code": wrong}).status_code == 400
            n += 1
        r = _login(c, email, "password-123")
        right = mfa.totp(secret, time.time() + mfa.PERIOD)
        res = c.post("/api/auth/2fa", json={"mfa_token": r["mfa_token"], "code": right})
        assert res.status_code == 429 and "too many" in res.json()["detail"]


def test_org_requires_2fa_enrolment_at_sign_in():
    with _client() as c:
        org, us = _org(c, _admin(c), roles=("admin", "engineer"))
        h = us["admin"][1]
        assert c.put("/api/org/security", headers=h, json={"require_2fa": True}).json()["require_2fa"]
        email = us["engineer"][0]
        r = _login(c, email, "password-123")
        assert r.get("mfa_enrol_required") and "token" not in r
        e = c.post("/api/auth/2fa/enrol", json={"mfa_token": r["mfa_token"]}).json()
        done = c.post("/api/auth/2fa/enrol/confirm", json={"mfa_token": r["mfa_token"], "code": mfa.totp(e["secret"])})
        assert done.status_code == 200, done.text
        assert len(done.json()["recovery_codes"]) == 10
        eh = {"Authorization": f"Bearer {done.json()['token']}"}
        # required: cannot be switched off by the member
        assert c.post("/api/me/2fa/disable", headers=eh, json={"code": done.json()["recovery_codes"][0]}).status_code == 409
        assert _login(c, email, "password-123")["mfa_required"]
        c.put("/api/org/security", headers=h, json={"require_2fa": False})


# ---- API tokens ---------------------------------------------------------------------------------------------------
def test_api_token_scopes_role_and_revocation():
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah, roles=("admin", "engineer"))
        email, eh = us["engineer"]
        # creation rules
        assert c.post("/api/me/tokens", headers=eh, json={"name": "ci", "scopes": ["root"]}).status_code == 400
        assert c.post("/api/me/tokens", headers=eh, json={"name": "ci", "scopes": []}).status_code == 400
        assert c.post("/api/me/tokens", headers=eh, json={"name": "ci", "scopes": ["read"], "days": 999}).status_code == 400
        assert c.post("/api/me/tokens", headers=eh, json={"name": "ci", "scopes": ["audit:read"]}).status_code == 400
        r = c.post("/api/me/tokens", headers=eh, json={"name": "nightly CI", "scopes": ["read"], "days": 30})
        assert r.status_code == 200, r.text
        tok, tid = r.json()["token"], r.json()["id"]
        assert tok.startswith("sai_pat_") and 29 * 86400 < r.json()["expires"] - time.time() <= 30 * 86400
        with db.conn() as cc:
            assert cc.execute("SELECT COUNT(*) FROM api_tokens WHERE token_hash=?", (auth._th(tok),)).fetchone()[0] == 1
            assert cc.execute("SELECT COUNT(*) FROM api_tokens WHERE token_hash=?", (tok,)).fetchone()[0] == 0
        th = {"Authorization": f"Bearer {tok}"}
        assert c.get("/api/me", headers=th).json()["email"] == email
        assert c.get("/api/projects", headers=th).status_code == 200
        r = c.post("/api/projects", headers=th, json={})
        assert r.status_code == 403 and "jobs:write" in r.json()["detail"]
        # never credentials, security settings or the admin console
        for m, p in (("GET", "/api/me/tokens"), ("POST", "/api/me/tokens"), ("POST", "/api/me/2fa/enrol"),
                     ("POST", "/api/me/password"), ("POST", "/api/auth/logout"), ("GET", "/api/org/security"),
                     ("GET", "/api/admin/users")):
            assert c.request(m, p, headers=th, json={}).status_code == 403, p
        listed = c.get("/api/me/tokens", headers=eh).json()
        assert listed[0]["id"] == tid and listed[0]["last_used"] and "token_hash" not in listed[0]

        # a write token: scope passes, the role still applies, every mutating use is audited
        w = c.post("/api/me/tokens", headers=eh, json={"name": "deploy", "scopes": ["jobs:write", "read"]}).json()
        wh = {"Authorization": f"Bearer {w['token']}"}
        assert c.post("/api/jobs/job_nope/cancel", headers=wh).status_code == 404       # passed auth, unknown job
        assert c.post("/api/automl/studies", headers=wh, json={}).status_code == 403    # engineer: no research
        assert c.post("/api/datasets/demo", headers=wh, json={}).status_code == 403     # no datasets:write
        used = [a for a in auth.audit_log(org["id"], 50) if a["action"] == "api_token_used"]
        assert {a["detail"]["path"] for a in used} >= {"/api/jobs/job_nope/cancel", "/api/automl/studies"}
        assert all(a["target"] == w["id"] for a in used if a["detail"]["token"] == "deploy")
        assert not [a for a in used if a["detail"]["path"] == "/api/projects" and a["detail"]["method"] == "GET"]

        # downloads need packages:download
        assert c.get("/api/jobs/job_nope/download/package.zip", headers=th).status_code == 403
        p = c.post("/api/me/tokens", headers=eh, json={"name": "fetch", "scopes": ["packages:download"]}).json()
        assert c.get("/api/jobs/job_nope/download/package.zip",
                     headers={"Authorization": f"Bearer {p['token']}"}).status_code == 404

        # another user cannot revoke it; the owner and an org admin can
        assert c.post(f"/api/me/tokens/{tid}/revoke", headers=us["admin"][1]).status_code == 404
        assert c.post(f"/api/me/tokens/{tid}/revoke", headers=eh).json()["active"] is False
        assert c.get("/api/me", headers=th).status_code == 401
        assert any(t["id"] == w["id"] for t in c.get("/api/admin/tokens", headers=us["admin"][1]).json())
        assert c.post(f"/api/admin/tokens/{w['id']}/revoke", headers=us["admin"][1]).status_code == 200
        assert c.get("/api/me", headers=wh).status_code == 401
        # expired
        with db.conn() as cc:
            cc.execute("UPDATE api_tokens SET expires=? WHERE id=?", (time.time() - 1, p["id"]))
        assert c.get("/api/me", headers={"Authorization": f"Bearer {p['token']}"}).status_code == 401
        # a disabled user's tokens stop working
        r = c.post("/api/me/tokens", headers=eh, json={"name": "x", "scopes": ["read"]}).json()
        uid = c.get("/api/me", headers=eh).json()["id"]
        c.post(f"/api/admin/users/{uid}/disable", headers=us["admin"][1])
        assert c.get("/api/me", headers={"Authorization": f"Bearer {r['token']}"}).status_code == 401


def test_scope_rules_table():
    rs = apitokens.required_scope
    assert rs("GET", "/api/jobs") == "read"
    assert rs("GET", "/api/jobs/j/download/package.zip") == "packages:download"
    assert rs("GET", "/api/jobs/j/download/report.json") == "read"
    assert rs("GET", "/api/automl/studies/j/c-package.zip") == "packages:download"
    assert rs("POST", "/api/packages/j/request") == "packages:download"
    assert rs("POST", "/api/packages/j/approve") is None
    assert rs("POST", "/api/projects") == "jobs:write" and rs("POST", "/api/jobs/j/cancel") == "jobs:write"
    assert rs("POST", "/api/datasets/upload") == "datasets:write"
    assert rs("GET", "/api/admin/audit/export") == "audit:read" and rs("GET", "/api/admin/users") is None
    assert rs("POST", "/api/me/tokens") is None and rs("GET", "/api/me/tokens") is None
    assert rs("POST", "/api/catalog") is None        # nothing else writes with a token


# ---- audit export -------------------------------------------------------------------------------------------------
def _put_audit(org_id, ts, action, target="", detail=None, uid=None):
    with db.conn() as cc:
        cc.execute("INSERT INTO audit VALUES (?,?,?,?,?,?)", (ts, org_id, uid, action, target, db.j(detail)))


def test_audit_export_csv_jsonl_range_and_isolation():
    with _client() as c:
        ah = _admin(c)
        a, ua = _org(c, ah, roles=("admin", "engineer"))
        b, ub = _org(c, ah, roles=("admin",))
        d = lambda s: __import__("datetime").datetime.fromisoformat(s + "+00:00").timestamp()   # noqa: E731
        _put_audit(a["id"], d("2026-03-01T10:00:00"), "march_event", "t1", {"k": 1})
        _put_audit(a["id"], d("2026-03-31T23:59:59"), "march_end", "=HYPERLINK(\"x\")")
        _put_audit(a["id"], d("2026-04-01T00:00:00"), "april_event")
        _put_audit(b["id"], d("2026-03-15T12:00:00"), "other_org_event")
        h = ua["admin"][1]
        r = c.get("/api/admin/audit/export", headers=h, params={"format": "csv", "from": "2026-03-01", "to": "2026-03-31"})
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
        assert "attachment" in r.headers["content-disposition"] and "20260301-20260331" in r.headers["content-disposition"]
        rows = list(csv.DictReader(io.StringIO(r.text)))
        assert [x["action"] for x in rows] == ["march_event", "march_end"]
        assert rows[0]["time"] == "2026-03-01T10:00:00.000Z" and json.loads(rows[0]["detail"]) == {"k": 1}
        assert rows[1]["target"].startswith("'=")                         # no spreadsheet formula injection
        r = c.get("/api/admin/audit/export", headers=h, params={"format": "jsonl", "start": "2026-03-01",
                                                                 "end": "2026-04-01"})
        lines = [json.loads(x) for x in r.text.splitlines()]
        assert r.headers["content-type"].startswith("application/x-ndjson")
        assert [x["action"] for x in lines] == ["march_event", "march_end", "april_event"]
        assert all(x["org_id"] == a["id"] for x in lines)
        # org isolation: another organisation's admin, a non-admin, a foreign org_id
        assert c.get("/api/admin/audit/export", headers=ua["engineer"][1]).status_code == 403
        assert c.get("/api/admin/audit/export", headers=h, params={"org_id": b["id"]}).status_code == 404
        assert c.get("/api/admin/audit/export", headers=h, params={"org_id": "*"}).status_code == 404
        rb = c.get("/api/admin/audit/export", headers=ub["admin"][1],
                   params={"format": "jsonl", "from": "2026-03-01", "to": "2026-04-30"})
        assert [json.loads(x)["action"] for x in rb.text.splitlines()] == ["other_org_event"]
        # platform admin: any organisation, or all
        rp = c.get("/api/admin/audit/export", headers=ah, params={"org_id": b["id"], "format": "jsonl",
                                                                  "from": "2026-03-01", "to": "2026-03-31"})
        assert [json.loads(x)["action"] for x in rp.text.splitlines()] == ["other_org_event"]
        ra = c.get("/api/admin/audit/export", headers=ah, params={"org_id": "*", "format": "jsonl",
                                                                  "from": "2026-03-01", "to": "2026-03-31"})
        assert {"other_org_event", "march_event"} <= {json.loads(x)["action"] for x in ra.text.splitlines()}
        # bad input
        assert c.get("/api/admin/audit/export", headers=h, params={"format": "xml"}).status_code == 400
        assert c.get("/api/admin/audit/export", headers=h, params={"from": "yesterday"}).status_code == 400
        assert c.get("/api/admin/audit/export", headers=h, params={"from": "2026-05-01", "to": "2026-04-01"}).status_code == 400
        # the export itself is audited; an audit:read token can export (and nothing else of the admin console)
        assert any(x["action"] == "audit_exported" for x in auth.audit_log(a["id"], 20))
        t = c.post("/api/me/tokens", headers=h, json={"name": "siem", "scopes": ["audit:read"]}).json()
        th = {"Authorization": f"Bearer {t['token']}"}
        rt = c.get("/api/admin/audit/export", headers=th, params={"format": "jsonl", "from": "2026-03-01",
                                                                  "to": "2026-03-31"})
        assert rt.status_code == 200 and len(rt.text.splitlines()) == 2
        assert c.get("/api/admin/users", headers=th).status_code == 403


def test_audit_rows_batches_never_split_ties():
    oid = "org_batch_" + uuid.uuid4().hex[:6]
    base = 1_700_000_000.0
    stamps = [base, base + 1, base + 1, base + 1, base + 1, base + 2, base + 3, base + 3, base + 4]
    for i, ts in enumerate(stamps):
        _put_audit(oid, ts, f"e{i}")
    for batch in (1, 2, 3, 4, 100):
        got = [r["action"] for r in auth.audit_rows(oid, base, base + 10, batch=batch)]
        assert sorted(got) == sorted(f"e{i}" for i in range(len(stamps))), batch
        assert len(got) == len(stamps)
    assert [r["action"] for r in auth.audit_rows(oid, base + 2, base + 3)] == ["e5"]
