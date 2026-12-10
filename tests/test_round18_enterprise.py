# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 18 - enterprise v2: SAML 2.0 single sign-on (against a test IdP in this file that signs assertions with a
generated key and certificate; no network), SCIM 2.0 provisioning, and the organisation IP allowlist."""

from __future__ import annotations

import base64
import copy
import datetime as dt
import os
import tempfile
import time
import uuid
import zlib
from urllib.parse import parse_qs, unquote, urlsplit

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import pytest  # noqa: E402
from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: E402
from cryptography.x509.oid import NameOID  # noqa: E402
from lxml import etree  # noqa: E402

from backend import apitokens, auth, config, connectors, db, ipallow, saml, scim  # noqa: E402

db.init()

PROTO, ASSERT, DSIG = saml.PROTO, saml.ASSERT, saml.DSIG
OFFICE, HOME, OTHER = "198.51.100.7", "203.0.113.9", "192.0.2.44"


@pytest.fixture(autouse=True)
def _unverified_sso_domains(monkeypatch):
    """These single sign-on tests use made-up email domains that no DNS can prove: they run with unverified domains
    allowed (the pre-round-20 behaviour, SAI_PLATFORM_SSO_UNVERIFIED_DOMAINS=allow). Domain proof itself:
    tests/test_round20_security.py."""
    from backend import config as _config
    monkeypatch.setattr(_config, "SSO_UNVERIFIED_DOMAINS", "allow")


def _client(ip: str = OFFICE, https: bool = False):
    from fastapi.testclient import TestClient

    from backend.app import app
    return TestClient(app, client=(ip, 50000), base_url="https://testserver" if https else "http://testserver")


def _login(c, email, pw):
    r = c.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return r.json()


def _h(c, email, pw):
    return {"Authorization": f"Bearer {_login(c, email, pw)['token']}"}


def _admin(c):
    return _h(c, os.environ["SAI_PLATFORM_ADMIN_EMAIL"], os.environ["SAI_PLATFORM_ADMIN_PASSWORD"])


def _org(c, ah, roles=("admin", "engineer")):
    tag = uuid.uuid4().hex[:6]
    org = c.post("/api/admin/orgs", headers=ah, json={"name": f"Ent2 {tag}", "tier": "professional"}).json()
    out = {}
    for role in roles:
        email = f"{role}-{tag}@pw-{tag}.test"
        r = c.post("/api/admin/users", headers=ah, json={"email": email, "name": role, "role": role,
                                                         "password": "password-123", "org_id": org["id"]})
        assert r.status_code == 200, r.text
        out[role] = (email, _h(c, email, "password-123"))
    return org, out


def _actions(org_id, n=300):
    return [a["action"] for a in auth.audit_log(org_id, n)]


# ---- a test SAML identity provider -------------------------------------------------------------------------------
def _key_cert(days=365):
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    n = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-idp")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(n).issuer_name(n).public_key(k.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=2))
            .not_valid_after(now + dt.timedelta(days=days)).sign(k, hashes.SHA256()))
    return k, cert


def _iso(ts):
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _q(ns, t):
    return f"{{{ns}}}{t}"


class SamlIdP:
    def __init__(self):
        self.entity_id = f"https://idp-{uuid.uuid4().hex[:8]}.example.com/saml"
        self.sso_url = self.entity_id + "/sso"
        self.key, self.cert = _key_cert()

    def pem(self, cert=None):
        return (cert or self.cert).public_bytes(serialization.Encoding.PEM).decode()

    def metadata(self) -> str:
        b64 = base64.b64encode(self.cert.public_bytes(serialization.Encoding.DER)).decode()
        return f"""<?xml version="1.0"?>
<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" xmlns:ds="{DSIG}" entityID="{self.entity_id}">
  <md:IDPSSODescriptor protocolSupportEnumeration="urn:oasis:names:tc:SAML:2.0:protocol">
    <md:KeyDescriptor use="signing"><ds:KeyInfo><ds:X509Data><ds:X509Certificate>
{b64}
    </ds:X509Certificate></ds:X509Data></ds:KeyInfo></md:KeyDescriptor>
    <md:SingleSignOnService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST" Location="{self.sso_url}/post"/>
    <md:SingleSignOnService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect" Location="{self.sso_url}"/>
  </md:IDPSSODescriptor>
</md:EntityDescriptor>"""

    def read_request(self, url: str) -> dict:
        """What the IdP sees: the AuthnRequest (inflated) and the RelayState."""
        assert url.startswith(self.sso_url + "?")
        q = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        req = etree.fromstring(zlib.decompress(base64.b64decode(q["SAMLRequest"]), -15))
        assert req.tag == _q(PROTO, "AuthnRequest") and req.get("Destination") == self.sso_url
        return {"id": req.get("ID"), "acs": req.get("AssertionConsumerServiceURL"),
                "sp": req.find(_q(ASSERT, "Issuer")).text, "relay": q["RelayState"]}

    def assertion(self, req, email, *, nameid=None, aid=None, audience=None, recipient=None, issuer=None,
                  nb=None, noa=None, sc_noa=None, irt="same", attrs=None, method=saml.BEARER):
        now = time.time()
        a = etree.Element(_q(ASSERT, "Assertion"), nsmap={"saml": ASSERT}, ID=aid or "_a" + uuid.uuid4().hex,
                          Version="2.0", IssueInstant=_iso(now))
        etree.SubElement(a, _q(ASSERT, "Issuer")).text = issuer or self.entity_id
        s = etree.SubElement(a, _q(ASSERT, "Subject"))
        etree.SubElement(s, _q(ASSERT, "NameID"), Format=saml.NAMEID_EMAIL).text = nameid or email
        sc = etree.SubElement(s, _q(ASSERT, "SubjectConfirmation"), Method=method)
        scd = {"NotOnOrAfter": _iso(sc_noa if sc_noa is not None else now + 300),
               "Recipient": recipient or req["acs"]}
        if irt:
            scd["InResponseTo"] = req["id"] if irt == "same" else irt
        etree.SubElement(sc, _q(ASSERT, "SubjectConfirmationData"), **scd)
        cond = etree.SubElement(a, _q(ASSERT, "Conditions"), NotBefore=_iso(nb if nb is not None else now - 30),
                                NotOnOrAfter=_iso(noa if noa is not None else now + 300))
        ar = etree.SubElement(cond, _q(ASSERT, "AudienceRestriction"))
        etree.SubElement(ar, _q(ASSERT, "Audience")).text = audience or req["sp"]
        st = etree.SubElement(a, _q(ASSERT, "AuthnStatement"), AuthnInstant=_iso(now))
        ac = etree.SubElement(st, _q(ASSERT, "AuthnContext"))
        etree.SubElement(ac, _q(ASSERT, "AuthnContextClassRef")).text = \
            "urn:oasis:names:tc:SAML:2.0:ac:classes:PasswordProtectedTransport"
        ats = etree.SubElement(a, _q(ASSERT, "AttributeStatement"))
        for k, v in (attrs if attrs is not None else {"email": email, "displayName": "Saml " + email.split("@")[0]}).items():
            at = etree.SubElement(ats, _q(ASSERT, "Attribute"), Name=k)
            etree.SubElement(at, _q(ASSERT, "AttributeValue")).text = v
        return a

    def sign(self, el, key=None, cert=None, alg="rsa-sha256", digest="sha256"):
        from signxml import XMLSigner
        from signxml.algorithms import CanonicalizationMethod
        class Signer(XMLSigner):
            def check_deprecated_methods(self):          # a test IdP may sign with SHA-1 (an old ADFS)
                pass

        signed = Signer(signature_algorithm=alg, digest_algorithm=digest,
                           c14n_algorithm=CanonicalizationMethod.EXCLUSIVE_XML_CANONICALIZATION_1_0).sign(
            el, key=key or self.key, cert=[self.pem(cert)], reference_uri=el.get("ID"))
        sig = signed.find(_q(DSIG, "Signature"))
        signed.remove(sig)
        signed.insert(1, sig)                  # schema order: right after Issuer
        return signed

    def response(self, req, assertion=None, *, irt="same", destination="same", issuer=None, status=saml.SUCCESS,
                 sign_assertion=True, sign_response=False):
        r = etree.Element(_q(PROTO, "Response"), nsmap={"samlp": PROTO, "saml": ASSERT},
                          ID="_r" + uuid.uuid4().hex, Version="2.0", IssueInstant=_iso(time.time()))
        if destination:
            r.set("Destination", req["acs"] if destination == "same" else destination)
        if irt:
            r.set("InResponseTo", req["id"] if irt == "same" else irt)
        etree.SubElement(r, _q(ASSERT, "Issuer")).text = issuer or self.entity_id
        s = etree.SubElement(r, _q(PROTO, "Status"))
        etree.SubElement(s, _q(PROTO, "StatusCode"), Value=status)
        if assertion is not None:
            r.append(self.sign(assertion) if sign_assertion else assertion)
        if sign_response:
            r = self.sign(r)
        return r

    @staticmethod
    def b64(el) -> str:
        return base64.b64encode(etree.tostring(el) if not isinstance(el, bytes) else el).decode()


def _saml_setup(c, h, idp, domains, **extra):
    r = c.put("/api/org/saml", headers=h, json={"metadata_xml": idp.metadata(), "domains": domains,
                                                "default_role": "researcher", **extra})
    assert r.status_code == 200, r.text
    return r.json()


def _start(c, org_id, idp, nxt="/#/projects"):
    r = c.get(f"/api/auth/saml/{org_id}/start", params={"next": nxt}, follow_redirects=False)
    assert r.status_code == 302, r.text
    return idp.read_request(r.headers["location"])


def _post(c, org_id, resp, relay, headers=None):
    data = {"SAMLResponse": resp if isinstance(resp, str) else SamlIdP.b64(resp), "RelayState": relay}
    return c.post(f"/api/auth/saml/{org_id}/acs", data=data, headers=headers, follow_redirects=False)


def _saml_login(c, org_id, idp, email, **kw):
    req = _start(c, org_id, idp)
    return _post(c, org_id, idp.response(req, idp.assertion(req, email, **kw)), req["relay"])


def _err(r) -> str:
    assert r.status_code == 302, (r.status_code, r.text)
    loc = r.headers["location"]
    assert "sso_error=" in loc, loc
    return unquote(loc.split("sso_error=")[1].split("#")[0])


@pytest.fixture
def saml_org():
    """(org, users, idp, domain) with SAML configured from the IdP's metadata."""
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        idp = SamlIdP()
        dom = f"saml-{uuid.uuid4().hex[:6]}.example"
        _saml_setup(c, us["admin"][1], idp, [dom])
    return org, us, idp, dom


# ---- SAML: set-up -------------------------------------------------------------------------------------------------
def test_saml_config_from_metadata_and_sp_metadata(monkeypatch):
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        h = us["admin"][1]
        idp = SamlIdP()
        dom = f"md-{uuid.uuid4().hex[:6]}.example"
        out = _saml_setup(c, h, idp, [dom])
        cfg, sp = out["saml"], out["sp"]
        assert cfg["enabled"] and cfg["idp_entity_id"] == idp.entity_id and cfg["idp_sso_url"] == idp.sso_url
        fp = idp.cert.fingerprint(hashes.SHA256()).hex(":").upper()
        assert [x["sha256"] for x in cfg["certs"]] == [fp] and not cfg["certs"][0]["expired"]
        assert sp["acs_url"] == f"http://testserver/api/auth/saml/{org['id']}/acs"
        sec = c.get("/api/org/security", headers=h).json()
        assert sec["policy"]["sso_enabled"] and sec["policy"]["saml_enabled"] and not sec["policy"]["oidc_enabled"]
        assert sec["saml_sp"]["entity_id"] == sp["entity_id"]
        # the SP metadata the IdP admin imports
        r = c.get(f"/api/auth/saml/{org['id']}/metadata")
        assert r.status_code == 200 and "samlmetadata+xml" in r.headers["content-type"]
        md = etree.fromstring(r.content)
        assert md.get("entityID") == sp["entity_id"]
        spd = md.find(_q(saml.MD, "SPSSODescriptor"))
        assert spd.get("WantAssertionsSigned") == "true"
        acs = spd.find(_q(saml.MD, "AssertionConsumerService"))
        assert acs.get("Location") == sp["acs_url"] and acs.get("Binding") == saml.BIND_POST
        assert c.get("/api/auth/saml/org_nope/metadata").status_code == 404
        # discovery picks SAML for the domain
        d = c.get("/api/auth/sso/discover", params={"email": f"a@{dom}"}).json()
        assert d["kind"] == "saml" and d["start"] == f"/api/auth/saml/{org['id']}/start"
        # metadata from an https URL (fetched with the SSRF-safe client)
        calls = []

        def fake(method, url, headers=None, body=None, limit=None, dest=None):
            calls.append(url)
            return 200, {}, idp.metadata().encode()
        monkeypatch.setattr(connectors, "https", fake)
        r = c.put("/api/org/saml", headers=h, json={"metadata_url": "https://idp.example.com/md", "domains": [dom]})
        assert r.status_code == 200 and calls == ["https://idp.example.com/md"]
        assert r.json()["saml"]["metadata_url"] == "https://idp.example.com/md"
        assert c.put("/api/org/saml", headers=h, json={"metadata_url": "http://idp.example.com/md",
                                                       "domains": [dom]}).status_code == 400
        # validation
        bad = {"idp_entity_id": idp.entity_id, "idp_sso_url": idp.sso_url, "domains": [dom]}
        assert c.put("/api/org/saml", headers=h, json={**bad, "idp_sso_url": "http://idp/sso"}).status_code == 400
        assert c.put("/api/org/saml", headers=h, json={**bad, "idp_cert": "garbage"}).status_code == 400
        assert c.put("/api/org/saml", headers=h, json={**bad, "default_role": "admin"}).status_code == 400
        assert c.put("/api/org/saml", headers=h, json={**bad, "domains": []}).status_code == 400
        xxe = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]><x>&e;</x>'
        r = c.put("/api/org/saml", headers=h, json={"metadata_xml": xxe, "domains": [dom]})
        assert r.status_code == 400 and "DTD" in r.json()["detail"]
        # a new IdP entity ID needs its certificate again; the same one keeps the stored certificate
        assert c.put("/api/org/saml", headers=h, json=bad).status_code == 200
        r = c.put("/api/org/saml", headers=h, json={**bad, "idp_entity_id": "https://evil.example.com"})
        assert r.status_code == 400 and "certificate again" in r.json()["detail"]
        other = SamlIdP()
        r = c.put("/api/org/saml", headers=h, json={**bad, "idp_entity_id": other.entity_id, "idp_cert": other.pem()})
        assert r.status_code == 200 and r.json()["saml"]["certs"][0]["sha256"] != fp
        # engineers and API tokens cannot touch it
        assert c.get("/api/org/saml", headers=us["engineer"][1]).status_code == 403
        tok = c.post("/api/me/tokens", headers=h, json={"name": "x", "scopes": ["read"]}).json()["token"]
        assert c.get("/api/org/saml", headers={"Authorization": f"Bearer {tok}"}).status_code == 403
        assert "saml_configured" in _actions(org["id"])


# ---- SAML: sign-in ------------------------------------------------------------------------------------------------
def test_saml_login_jit_provisioning_and_linking(saml_org):
    org, us, idp, dom = saml_org
    email = f"new.person@{dom}"
    with _client(https=True) as c:
        r = _saml_login(c, org["id"], idp, email)
        assert r.status_code == 303 and r.headers["location"] == "/#/projects", (r.status_code, r.headers)
        me = c.get("/api/me").json()
        assert me["email"] == email and me["org_id"] == org["id"] and me["role"] == "researcher"
        assert me["name"] == "Saml new.person"
        uid = me["id"]
    with _client(https=True) as c:           # again: the same user (linked by IdP + NameID)
        assert _saml_login(c, org["id"], idp, email).status_code == 303
        assert c.get("/api/me").json()["id"] == uid
    with db.conn() as cc:
        link = cc.execute("SELECT issuer, subject FROM sso_identities WHERE user_id=?", (uid,)).fetchone()
    assert link[0] == "saml:" + idp.entity_id and link[1] == email
    # email from an attribute when the NameID is opaque (Entra ID's persistent IDs)
    with _client(https=True) as c:
        e2 = f"second@{dom}"
        r = _saml_login(c, org["id"], idp, e2, nameid="00u1abcd", attrs={
            "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress": e2,
            "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/givenname": "Ada",
            "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/surname": "Lovelace"})
        assert r.status_code == 303, _err(r)
        me = c.get("/api/me").json()
        assert me["email"] == e2 and me["name"] == "Ada Lovelace"
    acts = _actions(org["id"])
    assert "user_provisioned_sso" in acts and acts.count("login") >= 3
    assert sum(1 for u in auth.users(org["id"]) if u["email"] == email) == 1


def test_saml_provisioning_rules_match_oidc(saml_org):
    org, us, idp, dom = saml_org
    with _client() as c:
        ah = _admin(c)
        other, ous = _org(c, ah)
    with _client(https=True) as c:          # a domain the organisation does not allow
        assert "not an allowed email domain" in _err(_saml_login(c, org["id"], idp, "x@elsewhere.example"))
    # an account of another organisation (its email in an allowed domain) is refused
    stranger = f"taken-{uuid.uuid4().hex[:4]}@{dom}"
    auth.create_user(other["id"], stranger, "s", "engineer", "password-123")
    with _client(https=True) as c:
        assert "another organisation" in _err(_saml_login(c, org["id"], idp, stranger))
    # an existing member with that email is linked, keeps their role; a disabled one stays out
    mem = auth.create_user(org["id"], f"member-{uuid.uuid4().hex[:4]}@{dom}", "m", "manager", "password-123")
    with _client(https=True) as c:
        assert _saml_login(c, org["id"], idp, mem["email"]).status_code == 303
        assert c.get("/api/me").json()["role"] == "manager"
    with db.conn() as cc:
        cc.execute("UPDATE users SET disabled=1 WHERE id=?", (mem["id"],))
    with _client(https=True) as c:
        assert "disabled" in _err(_saml_login(c, org["id"], idp, mem["email"]))
    assert "login_saml_failed" in _actions(org["id"])


def _tamper_nameid(el, new):
    el.find(f".//{_q(ASSERT, 'NameID')}").text = new
    return el


BAD = {
    "bad_signature": (lambda i, q, e: i.response(q, i.sign(i.assertion(q, e), key=_key_cert()[0], cert=_key_cert()[1]),
                                                 sign_assertion=False), "not signed by the configured"),
    "other_key_claims_same_cert": (lambda i, q, e: i.response(q, i.sign(i.assertion(q, e), key=_key_cert()[0]),
                                                              sign_assertion=False), "not signed by the configured"),
    "tampered_after_signing": (lambda i, q, e: _tamper_nameid(i.response(q, i.assertion(q, e)), "admin@" + e.split("@")[1]),
                               "not signed by the configured"),
    "unsigned": (lambda i, q, e: i.response(q, i.assertion(q, e), sign_assertion=False), "not signed"),
    "only_response_signed": (lambda i, q, e: i.response(q, i.assertion(q, e), sign_assertion=False,
                                                        sign_response=True), "not signed"),
    "sha1": (lambda i, q, e: i.response(q, i.sign(i.assertion(q, e), alg="rsa-sha1", digest="sha1"),
                                        sign_assertion=False), "not signed"),
    "wrong_audience": (lambda i, q, e: i.response(q, i.assertion(q, e, audience="https://other-sp.example.com")),
                       "Audience"),
    "expired": (lambda i, q, e: i.response(q, i.assertion(q, e, nb=time.time() - 900, noa=time.time() - 300)),
                "expired"),
    "expired_within_skew_ok": None,
    "not_yet_valid": (lambda i, q, e: i.response(q, i.assertion(q, e, nb=time.time() + 600)), "not valid yet"),
    "confirmation_expired": (lambda i, q, e: i.response(q, i.assertion(q, e, sc_noa=time.time() - 300)),
                             "bearer confirmation"),
    "wrong_recipient": (lambda i, q, e: i.response(q, i.assertion(q, e, recipient="https://evil.example.com/acs")),
                        "bearer confirmation"),
    "confirmation_other_request": (lambda i, q, e: i.response(q, i.assertion(q, e, irt="_other")),
                                   "bearer confirmation"),
    "no_bearer": (lambda i, q, e: i.response(q, i.assertion(q, e, method="urn:oasis:names:tc:SAML:2.0:cm:holder-of-key")),
                  "bearer confirmation"),
    "wrong_issuer": (lambda i, q, e: i.response(q, i.assertion(q, e, issuer="https://evil.example.com"), issuer=None),
                     "another identity provider"),
    "wrong_destination": (lambda i, q, e: i.response(q, i.assertion(q, e), destination="https://evil.example.com/acs"),
                          "Destination"),
    "status_failed": (lambda i, q, e: i.response(q, None, status="urn:oasis:names:tc:SAML:2.0:status:Requester"),
                      "refused the sign-in"),
    "doctype": (lambda i, q, e: b'<!DOCTYPE r [<!ENTITY x "y">]>' + etree.tostring(i.response(q, i.assertion(q, e))),
                "DTD"),
    "not_base64": (lambda i, q, e: "!!!not-base64!!!", "base64"),
}


@pytest.mark.parametrize("case", [k for k, v in BAD.items() if v])
def test_saml_rejects_bad_responses(saml_org, case):
    org, us, idp, dom = saml_org
    email = f"victim-{case}@{dom}"
    make, msg = BAD[case]
    with _client(https=True) as c:
        req = _start(c, org["id"], idp)
        resp = make(idp, req, email)
        r = _post(c, org["id"], resp if isinstance(resp, str) else SamlIdP.b64(resp), req["relay"])
        assert msg in _err(r)
        assert "sai_session" not in r.cookies and c.get("/api/me").status_code == 401
    assert not [u for u in auth.users(org["id"]) if u["email"] == email]


def test_saml_clock_skew_tolerated(saml_org):
    org, us, idp, dom = saml_org
    with _client(https=True) as c:          # expired 30 s ago / valid in 30 s: inside the 90 s skew
        r = _saml_login(c, org["id"], idp, f"skew@{dom}", noa=time.time() - 30, nb=time.time() + 30)
        assert r.status_code == 303, _err(r)


def test_saml_replay_and_single_use(saml_org):
    org, us, idp, dom = saml_org
    email = f"replay@{dom}"
    with _client(https=True) as c:
        req = _start(c, org["id"], idp)
        resp = SamlIdP.b64(idp.response(req, idp.assertion(req, email)))
        assert _post(c, org["id"], resp, req["relay"]).status_code == 303
    with _client(https=True) as c:          # the captured response again (cookie forged to match): request consumed
        r = _post(c, org["id"], resp, req["relay"], headers={"Cookie": f"{saml.COOKIE}={req['relay']}"})
        assert "does not answer a sign-in started here" in _err(r)
    # the same signed assertion wrapped in a response to a new request: refused (bound to its request, and the
    # assertion ID is remembered until it expires)
    with _client(https=True) as c:
        req2 = _start(c, org["id"], idp)
        a = etree.fromstring(base64.b64decode(resp)).find(_q(ASSERT, "Assertion"))
        r2 = idp.response(req2, None)
        r2.append(copy.deepcopy(a))
        assert "bearer confirmation" in _err(_post(c, org["id"], r2, req2["relay"]))
    aid = "_unit" + uuid.uuid4().hex
    saml._remember_assertion(org["id"], aid, time.time() + 60)
    with pytest.raises(saml.SSOError, match="replay"):
        saml._remember_assertion(org["id"], aid, time.time() + 60)
    saml._remember_assertion(org["id"] + "x", aid, time.time() + 60)        # per organisation


def test_saml_unsolicited_and_browser_binding(saml_org):
    org, us, idp, dom = saml_org
    email = f"unsol@{dom}"
    with _client(https=True) as c:          # IdP-initiated: no InResponseTo
        req = _start(c, org["id"], idp)
        a = idp.assertion(req, email, irt=None)
        assert "unsolicited" in _err(_post(c, org["id"], idp.response(req, a, irt=None), req["relay"]))
    with _client(https=True) as c:          # an InResponseTo the platform never issued
        req = _start(c, org["id"], idp)
        fake = {**req, "id": "_never-issued"}
        r = _post(c, org["id"], idp.response(fake, idp.assertion(fake, email)), req["relay"])
        assert "does not answer a sign-in started here" in _err(r)
    with _client(https=True) as c:          # login CSRF: a response for someone else's browser
        req = _start(c, org["id"], idp)
        resp = idp.response(req, idp.assertion(req, email))
    with _client(https=True) as victim:
        assert "not started in this browser" in _err(_post(victim, org["id"], resp, req["relay"]))
    with _client(https=True) as c:          # a request of another organisation's flow
        req = _start(c, org["id"], idp)
        r = _post(c, "org_sai", idp.response(req, idp.assertion(req, email)), req["relay"])
        assert _err(r)
    # an expired request
    with _client(https=True) as c:
        req = _start(c, org["id"], idp)
        with db.conn() as cc:
            cc.execute("UPDATE saml_requests SET expires=? WHERE request_id=?", (time.time() - 1, req["id"]))
        assert "expired" in _err(_post(c, org["id"], idp.response(req, idp.assertion(req, email)), req["relay"]))
    assert not [u for u in auth.users(org["id"]) if u["email"] == email]


def _xsw(kind, idp, req, good_email, evil_email):
    """Signature-wrapping variants: the genuine signed assertion (for good_email) is kept somewhere in the document,
    an attacker's assertion (for evil_email) is placed where a naive SP would read it."""
    signed = idp.sign(idp.assertion(req, good_email))
    evil = idp.assertion(req, evil_email, aid="_evil" + uuid.uuid4().hex)
    r = idp.response(req, None)
    if kind == "evil_first_signed_second":                 # XSW: two assertions, the unsigned one first
        r.append(evil)
        r.append(signed)
    elif kind == "signed_inside_evil":                     # the genuine assertion hidden inside the attacker's
        evil.append(signed)
        r.append(evil)
    elif kind == "signed_in_extensions":                   # the genuine assertion moved into samlp:Extensions
        ext = etree.Element(_q(PROTO, "Extensions"))
        ext.append(signed)
        r.insert(1, ext)
        r.append(evil)
    elif kind == "evil_with_copied_signature":             # the attacker's assertion carries the genuine signature
        sig = copy.deepcopy(signed.find(_q(DSIG, "Signature")))
        evil.insert(1, sig)
        ext = etree.Element(_q(PROTO, "Extensions"))
        ext.append(signed)
        r.insert(1, ext)
        r.append(evil)
    elif kind == "same_id":                                # the attacker's assertion reuses the signed ID
        evil.set("ID", signed.get("ID"))
        r.append(signed)
        ext = etree.Element(_q(PROTO, "Extensions"))
        ext.append(evil)
        r.insert(1, ext)
    elif kind == "signature_on_response_wrapper":          # a signed response whose assertion is swapped afterwards
        r.append(idp.assertion(req, good_email))
        r = idp.sign(r)
        r.remove(r.find(_q(ASSERT, "Assertion")))
        r.append(evil)
    return r


@pytest.mark.parametrize("kind", ["evil_first_signed_second", "signed_inside_evil", "signed_in_extensions",
                                  "evil_with_copied_signature", "same_id", "signature_on_response_wrapper"])
def test_saml_signature_wrapping_attacks(saml_org, kind):
    org, us, idp, dom = saml_org
    good, evil = f"good-{kind}@{dom}", f"evil-{kind}@{dom}"
    with _client(https=True) as c:
        req = _start(c, org["id"], idp)
        doc = _xsw(kind, idp, req, good, evil)
        r = _post(c, org["id"], doc, req["relay"])
        assert ("not signed by the configured" if kind == "signature_on_response_wrapper"
                else "exactly one assertion") in _err(r)
    # second layer ("see what is signed"): whatever the verifier accepts is the genuine assertion, never the evil one
    raw = etree.tostring(doc)
    try:
        signed = saml._verify_signature(raw, [idp.pem()])
    except saml.SSOError:
        signed = None
    if signed is not None:
        assert signed.find(f".//{_q(ASSERT, 'NameID')}").text == good
        assert evil.encode() not in etree.tostring(signed)
        assert c.get("/api/me").status_code == 401
    assert not [u for u in auth.users(org["id"]) if u["email"] in (good, evil)]


def test_saml_sso_required_and_disable(saml_org):
    org, us, idp, dom = saml_org
    email, eh = us["engineer"]
    with _client() as c:
        h = us["admin"][1]
        assert c.put("/api/org/security", headers=h, json={"sso_required": True}).json()["sso_required"]
        r = c.post("/api/auth/login", json={"email": email, "password": "password-123"})
        assert r.status_code == 401 and "single sign-on" in r.json()["detail"]
        # SAML off: password sign-in works again
        r = c.put("/api/org/saml", headers=h, json={"idp_entity_id": idp.entity_id, "idp_sso_url": idp.sso_url,
                                                    "domains": [dom], "enabled": False})
        assert r.status_code == 200 and not r.json()["saml"]["enabled"]
        assert not c.get("/api/org/security", headers=h).json()["policy"]["sso_required"]
        assert c.post("/api/auth/login", json={"email": email, "password": "password-123"}).status_code == 200
        assert c.get(f"/api/auth/saml/{org['id']}/start", follow_redirects=False).status_code == 404


# ---- SCIM -------------------------------------------------------------------------------------------------------
SJ = {"Content-Type": "application/scim+json"}


def _scim_token(c, h, name="Okta"):
    r = c.post("/api/org/scim/tokens", headers=h, json={"name": name})
    assert r.status_code == 200, r.text
    return r.json()


def _sh(tok):
    return {"Authorization": f"Bearer {tok}", **SJ}


@pytest.fixture
def scim_org():
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah, roles=("admin", "engineer"))
        t = _scim_token(c, us["admin"][1])
    return org, us, t


def test_scim_token_management():
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        h = us["admin"][1]
        t = _scim_token(c, h)
        assert t["token"].startswith("sai_scim_") and t["active"]
        with db.conn() as cc:
            assert cc.execute("SELECT COUNT(*) FROM scim_tokens WHERE token_hash=?", (t["token"],)).fetchone()[0] == 0
            assert cc.execute("SELECT COUNT(*) FROM scim_tokens WHERE token_hash=?",
                              (auth._th(t["token"]),)).fetchone()[0] == 1
        view = c.get("/api/org/scim", headers=h).json()
        assert view["base_url"] == "http://testserver/scim/v2" and "token" not in view["tokens"][0]
        assert "token_hash" not in view["tokens"][0]
        # session-only, admins only
        pat = c.post("/api/me/tokens", headers=h, json={"name": "x", "scopes": ["read"]}).json()["token"]
        assert c.post("/api/org/scim/tokens", headers={"Authorization": f"Bearer {pat}"}, json={}).status_code == 403
        assert c.post("/api/org/scim/tokens", headers=us["engineer"][1], json={}).status_code == 403
        assert apitokens.required_scope("GET", "/api/org/scim") is None
        assert c.get("/scim/v2/Users", headers=_sh(t["token"])).status_code == 200
        # the platform's own tokens are not SCIM tokens
        r = c.get("/scim/v2/Users", headers=_sh(pat))
        assert r.status_code == 401 and r.json()["schemas"] == [scim.SCHEMA_ERROR] and r.json()["status"] == "401"
        assert c.get("/scim/v2/Users").status_code == 401
        # rotate: the old token stops at once
        n = c.post(f"/api/org/scim/tokens/{t['id']}/rotate", headers=h).json()
        assert n["name"] == "Okta" and n["token"] != t["token"]
        assert c.get("/scim/v2/Users", headers=_sh(t["token"])).status_code == 401
        assert c.get("/scim/v2/Users", headers=_sh(n["token"])).status_code == 200
        assert c.post(f"/api/org/scim/tokens/{t['id']}/rotate", headers=h).status_code == 409
        # another organisation's admin cannot see or revoke it
        org2, us2 = _org(c, ah, roles=("admin",))
        assert c.post(f"/api/org/scim/tokens/{n['id']}/revoke", headers=us2["admin"][1]).status_code == 404
        assert c.post(f"/api/org/scim/tokens/{n['id']}/revoke", headers=h).json()["active"] is False
        assert c.get("/scim/v2/Users", headers=_sh(n["token"])).status_code == 401
        acts = _actions(org["id"])
        assert {"scim_token_created", "scim_token_rotated", "scim_token_revoked"} <= set(acts)


def test_scim_user_lifecycle_and_rfc7644_shapes(scim_org):
    org, us, t = scim_org
    sh = _sh(t["token"])
    dom = f"scim-{uuid.uuid4().hex[:6]}.example"
    with _client() as c:
        sp = c.get("/scim/v2/ServiceProviderConfig", headers=sh).json()
        assert sp["patch"]["supported"] and sp["filter"]["supported"] and not sp["bulk"]["supported"]
        assert {r["id"] for r in c.get("/scim/v2/ResourceTypes", headers=sh).json()["Resources"]} == {"User", "Group"}
        body = {"schemas": [scim.SCHEMA_USER], "userName": f"Jane.Doe@{dom}", "externalId": "okta-1",
                "name": {"givenName": "Jane", "familyName": "Doe"}, "emails": [{"value": f"jane.doe@{dom}",
                                                                                "primary": True}], "active": True}
        r = c.post("/scim/v2/Users", headers=sh, json=body)
        assert r.status_code == 201, r.text
        assert r.headers["content-type"].startswith("application/scim+json")
        u = r.json()
        assert u["schemas"] == [scim.SCHEMA_USER] and u["userName"] == f"Jane.Doe@{dom}" and u["active"] is True
        assert u["externalId"] == "okta-1" and u["name"]["givenName"] == "Jane" and u["displayName"] == "Jane Doe"
        assert u["meta"]["resourceType"] == "User" and r.headers["location"] == u["meta"]["location"]
        assert u["meta"]["location"].endswith(f"/scim/v2/Users/{u['id']}")
        uid = u["id"]
        pu = auth.user(uid)
        assert pu["email"] == f"jane.doe@{dom}" and pu["role"] == "engineer" and pu["org_id"] == org["id"]
        # duplicates: RFC 7644 error shape, scimType uniqueness
        r = c.post("/scim/v2/Users", headers=sh, json=body)
        assert r.status_code == 409 and r.json() == {"schemas": [scim.SCHEMA_ERROR], "status": "409",
                                                     "scimType": "uniqueness", "detail": r.json()["detail"]}
        # list + filter (case-insensitive userName), paging
        lst = c.get("/scim/v2/Users", headers=sh, params={"filter": f'userName eq "jane.doe@{dom.upper()}"'}).json()
        assert lst["schemas"] == [scim.SCHEMA_LIST] and lst["totalResults"] == 1 and lst["Resources"][0]["id"] == uid
        assert lst["startIndex"] == 1 and lst["itemsPerPage"] == 1
        assert c.get("/scim/v2/Users", headers=sh, params={"filter": 'userName eq "nobody@x.example"'}).json()[
            "totalResults"] == 0
        assert c.get("/scim/v2/Users", headers=sh, params={"filter": 'externalId eq "okta-1"'}).json()[
            "totalResults"] == 1
        allu = c.get("/scim/v2/Users", headers=sh).json()
        assert allu["totalResults"] == 3            # the two password users are listed too (the IdP can link them)
        page = c.get("/scim/v2/Users", headers=sh, params={"startIndex": 2, "count": 1}).json()
        assert page["startIndex"] == 2 and page["itemsPerPage"] == 1 and page["totalResults"] == 3
        r = c.get("/scim/v2/Users", headers=sh, params={"filter": 'userName co "jane"'})
        assert r.status_code == 400 and r.json()["scimType"] == "invalidFilter"
        r = c.get("/scim/v2/Users/usr_nope", headers=sh)
        assert r.status_code == 404 and r.json()["schemas"] == [scim.SCHEMA_ERROR]
        r = c.post("/scim/v2/Users", headers=sh, content=b"{not json")
        assert r.status_code == 400 and r.json()["scimType"] == "invalidSyntax"
        assert c.post("/scim/v2/Users", headers=sh, json={"userName": "not-an-email"}).status_code == 400
        # PATCH (Okta style): name
        r = c.patch(f"/scim/v2/Users/{uid}", headers=sh, json={"schemas": [scim.SCHEMA_PATCH], "Operations": [
            {"op": "replace", "value": {"name": {"givenName": "Janet", "familyName": "Doe"}}}]})
        assert r.status_code == 200 and r.json()["name"]["givenName"] == "Janet"
        # PUT replace
        r = c.put(f"/scim/v2/Users/{uid}", headers=sh, json={**body, "displayName": "J. Doe", "userName":
                                                             f"jane.doe@{dom}"})
        assert r.status_code == 200 and r.json()["displayName"] == "J. Doe"
        assert auth.user(uid)["name"] == "J. Doe"
    acts = _actions(org["id"])
    assert {"scim_user_created", "scim_user_updated"} <= set(acts)
    created = [a for a in auth.audit_log(org["id"], 100) if a["action"] == "scim_user_created"][0]
    assert created["detail"]["scim_token"] == t["id"] and created["target"] == uid


def test_scim_deprovisioning_cuts_access_immediately(scim_org):
    org, us, t = scim_org
    sh = _sh(t["token"])
    email, eh = us["engineer"]
    with _client() as c:
        # the IdP finds the existing (password) member and links it
        hit = c.get("/scim/v2/Users", headers=sh, params={"filter": f'userName eq "{email}"'}).json()["Resources"]
        uid = hit[0]["id"]
        pat = c.post("/api/me/tokens", headers=eh, json={"name": "ci", "scopes": ["read"]}).json()["token"]
        ph = {"Authorization": f"Bearer {pat}"}
        assert c.get("/api/me", headers=eh).status_code == 200 and c.get("/api/me", headers=ph).status_code == 200
        # Entra ID style: op "Replace", path active, value "False" (a string)
        r = c.patch(f"/scim/v2/Users/{uid}", headers=sh, json={"schemas": [scim.SCHEMA_PATCH], "Operations": [
            {"op": "Replace", "path": "active", "value": "False"}]})
        assert r.status_code == 200 and r.json()["active"] is False
        assert c.get("/api/me", headers=eh).status_code == 401          # the session is gone
        assert c.get("/api/me", headers=ph).status_code == 401          # the API token is revoked
        with db.conn() as cc:
            assert cc.execute("SELECT COUNT(*) FROM sessions WHERE user_id=?", (uid,)).fetchone()[0] == 0
            assert cc.execute("SELECT COUNT(*) FROM api_tokens WHERE user_id=? AND revoked IS NULL",
                              (uid,)).fetchone()[0] == 0
        r = c.post("/api/auth/login", json={"email": email, "password": "password-123"})
        assert r.status_code == 401
        # re-activation (Okta style), then the revoked API token stays revoked
        r = c.patch(f"/scim/v2/Users/{uid}", headers=sh, json={"schemas": [scim.SCHEMA_PATCH], "Operations": [
            {"op": "replace", "value": {"active": True}}]})
        assert r.json()["active"] is True
        eh2 = _h(c, email, "password-123")
        assert c.get("/api/me", headers=ph).status_code == 401
        # DELETE: de-provisioned and gone from SCIM; a new POST re-provisions the same account
        assert c.delete(f"/scim/v2/Users/{uid}", headers=sh).status_code == 204
        assert c.get("/api/me", headers=eh2).status_code == 401
        assert c.get(f"/scim/v2/Users/{uid}", headers=sh).status_code == 404
        assert c.get("/scim/v2/Users", headers=sh, params={"filter": f'userName eq "{email}"'}).json()[
            "totalResults"] == 0
        assert auth.user(uid)["disabled"]
        r = c.post("/scim/v2/Users", headers=sh, json={"userName": email, "active": True})
        assert r.status_code == 201 and r.json()["id"] == uid and r.json()["active"] is True
    acts = _actions(org["id"])
    assert {"scim_user_deprovisioned", "scim_user_reactivated", "scim_user_deleted", "scim_user_reprovisioned"} <= \
        set(acts)


def test_scim_org_isolation(scim_org):
    org, us, t = scim_org
    with _client() as c:
        ah = _admin(c)
        org2, us2 = _org(c, ah, roles=("admin", "engineer"))
        t2 = _scim_token(c, us2["admin"][1])
        email1 = us["engineer"][0]
        uid1 = c.get("/scim/v2/Users", headers=_sh(t["token"]),
                     params={"filter": f'userName eq "{email1}"'}).json()["Resources"][0]["id"]
        h2 = _sh(t2["token"])
        assert c.get(f"/scim/v2/Users/{uid1}", headers=h2).status_code == 404
        assert c.patch(f"/scim/v2/Users/{uid1}", headers=h2, json={"Operations": [
            {"op": "replace", "path": "active", "value": False}]}).status_code == 404
        assert c.delete(f"/scim/v2/Users/{uid1}", headers=h2).status_code == 404
        assert not auth.user(uid1)["disabled"]
        # an email that belongs to another organisation cannot be created here
        r = c.post("/scim/v2/Users", headers=h2, json={"userName": email1})
        assert r.status_code == 409
        # groups cannot take members from another organisation
        r = c.post("/scim/v2/Groups", headers=h2, json={"displayName": "X", "members": [{"value": uid1}]})
        assert r.status_code == 400 and r.json()["scimType"] == "invalidValue"


def test_scim_groups_and_role_mapping(scim_org):
    org, us, t = scim_org
    sh = _sh(t["token"])
    h = us["admin"][1]
    dom = f"grp-{uuid.uuid4().hex[:6]}.example"
    with _client() as c:
        r = c.put("/api/org/scim/mapping", headers=h, json={"mapping": {"SAI Managers": "manager",
                                                                        "SAI Researchers": "researcher",
                                                                        "SAI Admins": "admin"},
                                                            "default_role": "engineer"})
        assert r.status_code == 200 and r.json()["mapping"]["SAI Admins"] == "admin"
        assert c.put("/api/org/scim/mapping", headers=h, json={"mapping": {"x": "root"}}).status_code == 400
        assert c.put("/api/org/scim/mapping", headers=h, json={"mapping": {}, "default_role": "admin"}).status_code == 400
        a = c.post("/scim/v2/Users", headers=sh, json={"userName": f"a@{dom}"}).json()["id"]
        b = c.post("/scim/v2/Users", headers=sh, json={"userName": f"b@{dom}"}).json()["id"]
        assert auth.user(a)["role"] == "engineer"
        r = c.post("/scim/v2/Groups", headers=sh, json={"schemas": [scim.SCHEMA_GROUP], "displayName": "sai managers",
                                                         "externalId": "g-1", "members": [{"value": a}]})
        assert r.status_code == 201, r.text
        g = r.json()
        assert g["schemas"] == [scim.SCHEMA_GROUP] and g["members"][0]["value"] == a and g["meta"]["resourceType"] == "Group"
        assert auth.user(a)["role"] == "manager"            # mapping is case-insensitive
        assert c.post("/scim/v2/Groups", headers=sh, json={"displayName": "SAI MANAGERS"}).status_code == 409
        assert c.get(f"/scim/v2/Users/{a}", headers=sh).json()["groups"] == [{"value": g["id"],
                                                                              "display": "sai managers"}]
        # Okta: add a member; Entra: remove with a value list; the filter form remove
        r = c.patch(f"/scim/v2/Groups/{g['id']}", headers=sh, json={"schemas": [scim.SCHEMA_PATCH], "Operations": [
            {"op": "add", "path": "members", "value": [{"value": b}]}]})
        assert {m["value"] for m in r.json()["members"]} == {a, b} and auth.user(b)["role"] == "manager"
        adm = c.post("/scim/v2/Groups", headers=sh, json={"displayName": "SAI Admins", "members": [{"value": b}]}).json()
        assert auth.user(b)["role"] == "admin"               # the most privileged mapped role wins
        c.patch(f"/scim/v2/Groups/{g['id']}", headers=sh, json={"Operations": [
            {"op": "Remove", "path": "members", "value": [{"value": a}]}]})
        assert auth.user(a)["role"] == "engineer"            # in no mapped group: the default role
        c.patch(f"/scim/v2/Groups/{adm['id']}", headers=sh, json={"Operations": [
            {"op": "remove", "path": f'members[value eq "{b}"]'}]})
        assert auth.user(b)["role"] == "manager"
        # renaming a group to an unmapped name re-applies the mapping
        r = c.patch(f"/scim/v2/Groups/{g['id']}", headers=sh, json={"Operations": [
            {"op": "replace", "value": {"displayName": "Former managers"}}]})
        assert r.json()["displayName"] == "Former managers" and auth.user(b)["role"] == "engineer"
        # list / filter / excludedAttributes
        lst = c.get("/scim/v2/Groups", headers=sh, params={"filter": 'displayName eq "former managers"',
                                                           "excludedAttributes": "members"}).json()
        assert lst["totalResults"] == 1 and "members" not in lst["Resources"][0]
        # PUT replaces members; DELETE drops the group and re-applies roles
        c.put(f"/scim/v2/Groups/{adm['id']}", headers=sh, json={"displayName": "SAI Admins", "members": [{"value": a}]})
        assert auth.user(a)["role"] == "admin"
        assert c.delete(f"/scim/v2/Groups/{adm['id']}", headers=sh).status_code == 204
        assert auth.user(a)["role"] == "engineer" and c.get(f"/scim/v2/Groups/{adm['id']}", headers=sh).status_code == 404
        r = c.patch(f"/scim/v2/Groups/{g['id']}", headers=sh, json={"Operations": [{"op": "move", "path": "x"}]})
        assert r.status_code == 400 and r.json()["scimType"] == "invalidSyntax"
        # changing the mapping re-applies it to group members
        c.patch(f"/scim/v2/Groups/{g['id']}", headers=sh, json={"Operations": [
            {"op": "add", "path": "members", "value": [{"value": a}]}]})
        c.put("/api/org/scim/mapping", headers=h, json={"mapping": {"Former managers": "researcher"}})
        assert auth.user(a)["role"] == "researcher" and auth.user(b)["role"] == "researcher"
        # the organisation's last admin is never demoted by SCIM
        admin_uid = c.get("/api/me", headers=h).json()["id"]
        c.patch(f"/scim/v2/Groups/{g['id']}", headers=sh, json={"Operations": [
            {"op": "add", "path": "members", "value": [{"value": admin_uid}]}]})
        assert auth.user(admin_uid)["role"] == "admin"
    acts = _actions(org["id"])
    assert {"scim_group_created", "scim_group_updated", "scim_group_deleted", "scim_role_changed",
            "scim_mapping_changed", "scim_role_kept_last_admin"} <= set(acts)


def test_scim_deprovisioned_user_cannot_sign_in_with_saml(saml_org):
    org, us, idp, dom = saml_org
    with _client() as c:
        t = _scim_token(c, us["admin"][1])
        uid = c.post("/scim/v2/Users", headers=_sh(t["token"]), json={"userName": f"sam@{dom}"}).json()["id"]
    with _client(https=True) as c:          # SCIM-provisioned user signs in with SAML: linked, not duplicated
        assert _saml_login(c, org["id"], idp, f"sam@{dom}").status_code == 303
        assert c.get("/api/me").json()["id"] == uid
        with _client() as c2:
            c2.patch(f"/scim/v2/Users/{uid}", headers=_sh(t["token"]), json={"Operations": [
                {"op": "replace", "path": "active", "value": False}]})
        assert c.get("/api/me").status_code == 401
        assert "disabled" in _err(_saml_login(c, org["id"], idp, f"sam@{dom}"))


# ---- IP allowlist ---------------------------------------------------------------------------------------------------
class _Req:
    def __init__(self, peer, xff=None):
        self.client = type("C", (), {"host": peer})()
        self.headers = type("H", (), {"getlist": lambda s, k: [xff] if xff else []})()


def test_client_ip_and_trusted_proxies(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXIES", "")
    ip = ipallow.client_ip
    assert str(ip(_Req("203.0.113.9", "198.51.100.7"))) == "203.0.113.9"           # not trusted: XFF ignored
    monkeypatch.setattr(config, "TRUSTED_PROXIES", "10.0.0.0/8, 2001:db8:ffff::1")
    assert str(ip(_Req("10.1.2.3", "198.51.100.7"))) == "198.51.100.7"
    # the client cannot forge: what it sent sits left of what the trusted proxy appended
    assert str(ip(_Req("10.1.2.3", "198.51.100.7, 203.0.113.9"))) == "203.0.113.9"
    assert str(ip(_Req("10.1.2.3", "203.0.113.9, 10.9.9.9"))) == "203.0.113.9"      # a chain of trusted proxies
    assert str(ip(_Req("10.1.2.3", "10.2.2.2, 10.9.9.9"))) == "10.2.2.2"            # all trusted: the leftmost
    assert str(ip(_Req("10.1.2.3"))) == "10.1.2.3"
    assert ip(_Req("10.1.2.3", "198.51.100.7, garbage")) is None
    assert str(ip(_Req("2001:db8:ffff::1", "[2001:db8::5]:443"))) == "2001:db8::5"
    assert str(ip(_Req("10.1.2.3", "198.51.100.7:5555"))) == "198.51.100.7"
    assert str(ip(_Req("::ffff:198.51.100.7"))) == "198.51.100.7"
    assert ip(_Req("testclient")) is None
    assert ipallow.clean(["198.51.100.7/24", "2001:DB8::/32", " 10.0.0.1 ", "198.51.100.0/24", ""]) == \
        ["198.51.100.0/24", "2001:db8::/32", "10.0.0.1/32"]
    assert ipallow.clean("1.2.3.4\n5.6.7.0/24 # office") == ["1.2.3.4/32", "5.6.7.0/24"]
    with pytest.raises(ValueError):
        ipallow.clean(["300.1.1.1"])
    assert ipallow.allows([], None) and not ipallow.allows(["1.2.3.0/24"], None)
    assert ipallow.allows(["2001:db8::/32"], ipallow.parse_ip("2001:db8::1"))
    assert not ipallow.allows(["2001:db8::/32"], ipallow.parse_ip("198.51.100.7"))


def test_ip_allowlist_enforced_for_sessions_tokens_and_sign_in():
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        h = us["admin"][1]
        email, eh = us["engineer"]
        pat = c.post("/api/me/tokens", headers=eh, json={"name": "ci", "scopes": ["read"]}).json()["token"]
        cur = c.get("/api/org/ip-allowlist", headers=h).json()
        assert cur["entries"] == [] and cur["your_ip"] == OFFICE
        # a list without the admin's own address is refused unless confirmed
        r = c.put("/api/org/ip-allowlist", headers=h, json={"entries": ["10.0.0.0/8"]})
        assert r.status_code == 409 and OFFICE in r.json()["detail"]
        assert c.put("/api/org/ip-allowlist", headers=h, json={"entries": ["nonsense"]}).status_code == 400
        r = c.put("/api/org/ip-allowlist", headers=h, json={"entries": ["198.51.100.0/24", "2001:db8::/32"]})
        assert r.status_code == 200 and r.json()["entries"] == ["198.51.100.0/24", "2001:db8::/32"]
        assert c.get("/api/me", headers=eh).status_code == 200
    with _client(HOME) as c:                 # the same session and token from outside the list
        r = c.get("/api/me", headers=eh)
        assert r.status_code == 403 and HOME in r.json()["detail"]
        assert c.get("/api/me", headers={"Authorization": f"Bearer {pat}"}).status_code == 403
        r = c.post("/api/auth/login", json={"email": email, "password": "password-123"})
        assert r.status_code == 401 and "network" in r.json()["detail"]
        assert c.get("/api/me", headers=ah).status_code == 200          # the SAI organisation has no list
    with _client("2001:db8::5") as c:
        assert c.get("/api/me", headers=eh).status_code == 200
        assert c.post("/api/auth/login", json={"email": email, "password": "password-123"}).status_code == 200
    with _client() as c:                     # SCIM is not subject to it (the IdP calls from its own addresses)
        t = _scim_token(c, h)
    with _client(HOME) as c:
        assert c.get("/scim/v2/Users", headers=_sh(t["token"])).status_code == 200
    with _client() as c:                     # confirmed lock-out: saved, audited, the admin is out
        r = c.put("/api/org/ip-allowlist", headers=h, json={"entries": ["10.0.0.0/8"], "confirm_lockout": True})
        assert r.status_code == 200
        assert c.get("/api/me", headers=h).status_code == 403
        ev = [a for a in auth.audit_log(org["id"], 50) if a["action"] == "ip_allowlist_changed"][0]
        assert ev["detail"]["excludes_admin"] is True and ev["detail"]["admin_ip"] == OFFICE
        # a platform admin clears it (no lock-out check for another organisation)
        r = c.put(f"/api/org/ip-allowlist?org_id={org['id']}", headers=ah, json={"entries": []})
        assert r.status_code == 200 and r.json()["entries"] == []
        assert c.get("/api/me", headers=h).status_code == 200
        # API tokens cannot manage it
        assert c.get("/api/org/ip-allowlist", headers={"Authorization": f"Bearer {pat}"}).status_code == 403


def test_ip_allowlist_behind_trusted_proxy(monkeypatch):
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        c.put("/api/org/ip-allowlist", headers=us["admin"][1], json={"entries": ["198.51.100.0/24"]})
        eh = us["engineer"][1]
    monkeypatch.setattr(config, "TRUSTED_PROXIES", "10.0.0.1")
    with _client("10.0.0.1") as c:           # the load balancer
        assert c.get("/api/me", headers={**eh, "X-Forwarded-For": "198.51.100.20"}).status_code == 200
        assert c.get("/api/me", headers={**eh, "X-Forwarded-For": "198.51.100.20, 203.0.113.9"}).status_code == 403
        assert c.get("/api/me", headers=eh).status_code == 403          # the proxy itself is not in the list
    with _client(HOME) as c:                 # not a trusted proxy: its X-Forwarded-For is ignored
        assert c.get("/api/me", headers={**eh, "X-Forwarded-For": "198.51.100.20"}).status_code == 403


def test_ip_allowlist_platform_admin_break_glass(monkeypatch):
    sai_admin = auth.user([u for u in auth.users(auth.PLATFORM_ORG) if u["email"] == os.environ[
        "SAI_PLATFORM_ADMIN_EMAIL"]][0]["id"])
    with _client() as c:
        ah = _admin(c)
    ipallow.set_list(auth.PLATFORM_ORG, {"id": "test", "org_id": "x"}, ["192.0.2.0/24"], None)
    try:
        with _client(HOME) as c:
            assert c.get("/api/me", headers=ah).status_code == 403
            monkeypatch.setattr(config, "IP_ALLOWLIST_BYPASS", True)
            assert c.get("/api/me", headers=ah).status_code == 200
            assert c.get("/api/me", headers=ah).status_code == 200
            ev = [a for a in auth.audit_log(auth.PLATFORM_ORG, 50) if a["action"] == "ip_allowlist_bypassed"]
            assert ev and ev[0]["detail"]["ip"] == HOME and ev[0]["user_id"] == sai_admin["id"]
    finally:
        ipallow.set_list(auth.PLATFORM_ORG, {"id": "test", "org_id": "x"}, [], None)


def test_ip_allowlist_applies_to_saml_sign_in(saml_org):
    org, us, idp, dom = saml_org
    with _client() as c:
        c.put("/api/org/ip-allowlist", headers=us["admin"][1], json={"entries": [f"{OFFICE}/32"]})
    with _client(HOME, https=True) as c:
        assert "network" in _err(_saml_login(c, org["id"], idp, f"away@{dom}"))
    with _client(OFFICE, https=True) as c:
        assert _saml_login(c, org["id"], idp, f"away@{dom}").status_code == 303
