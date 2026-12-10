# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Single sign-on per organisation: SAML 2.0 Web Browser SSO, service-provider initiated (docs/ENTERPRISE.md).

The platform is the service provider (SP); each organisation configures its identity provider (IdP) from the IdP's
metadata (uploaded XML or an https URL) or by hand: entity ID, single sign-on URL (HTTP-Redirect binding) and the
signing certificate(s). The SP side of an organisation:
  entity ID / metadata   <public URL>/api/auth/saml/<org>/metadata
  ACS (HTTP-POST)        <public URL>/api/auth/saml/<org>/acs
(SAI_PLATFORM_PUBLIC_URL, else the URL the request came in on.)

Flow
  start  a random request ID (stored with the org, single use, 10 minutes) and a random RelayState, also set as an
         HttpOnly cookie (SameSite=None; Secure: the IdP posts back cross-site); an unsigned AuthnRequest goes to the
         IdP over HTTP-Redirect.
  acs    the posted Response is checked before anything in it is used:
         - the RelayState matches the browser's cookie (no login CSRF) and the Response's InResponseTo names a
           request this browser started for this organisation (consumed: single use; IdP-initiated / unsolicited
           responses are refused);
         - well-formed XML without DTDs (no entity expansion, no external fetches); Destination (when present) is
           this organisation's ACS URL; status Success; no EncryptedAssertion (not supported);
         - exactly one Assertion in the whole document, a direct child of the Response, signed by one of the
           configured IdP certificates (signxml: RSA / ECDSA with SHA-256 or stronger, exactly one reference, the
           signature an enveloped child of that Assertion); every value is then read only from the XML that the
           signature covers (signxml's `signed_xml`), never from the received document: signature-wrapping (XSW)
           variants have nothing to point at;
         - Issuer = the IdP entity ID; Conditions NotBefore / NotOnOrAfter (90 s clock skew) and an
           AudienceRestriction naming this SP; a bearer SubjectConfirmation whose Recipient is the ACS URL,
           NotOnOrAfter in the future and InResponseTo the consumed request ID;
         - the assertion ID is recorded until the assertion expires; a second use is refused (replay).
  provision  email from the assertion's email attribute (email, mail, the Microsoft / OID names) or an email-shaped
         NameID; the same rules as OIDC (backend/sso.py `provision`): allowed domains, link by (IdP, NameID), an
         existing member by email, else just-in-time with the default role; other organisations' accounts refused.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import re
import secrets
import zlib
from urllib.parse import urlencode, urlsplit

from . import auth, connectors, db, sso
from .sso import SSOError

PROTO = "urn:oasis:names:tc:SAML:2.0:protocol"
ASSERT = "urn:oasis:names:tc:SAML:2.0:assertion"
MD = "urn:oasis:names:tc:SAML:2.0:metadata"
DSIG = "http://www.w3.org/2000/09/xmldsig#"
NS = {"samlp": PROTO, "saml": ASSERT, "md": MD, "ds": DSIG}
BIND_REDIRECT = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect"
BIND_POST = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST"
NAMEID_EMAIL = "urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress"
BEARER = "urn:oasis:names:tc:SAML:2.0:cm:bearer"
SUCCESS = "urn:oasis:names:tc:SAML:2.0:status:Success"
REQUEST_S = 600
SKEW_S = 90
MAX_XML = 512 * 1024
MAX_CERTS = 4
EMAIL_ATTRS = ("email", "mail", "emailaddress", "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress",
               "urn:oid:0.9.2342.19200300.100.1.3", "user.email")
NAME_ATTRS = ("displayname", "name", "http://schemas.microsoft.com/identity/claims/displayname",
              "urn:oid:2.16.840.1.113730.3.1.241", "cn")
GIVEN_ATTRS = ("givenname", "firstname", "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/givenname",
               "urn:oid:2.5.4.42")
SURNAME_ATTRS = ("surname", "sn", "lastname", "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/surname",
                 "urn:oid:2.5.4.4")
COOKIE = "sai_saml_relay"


def _q(ns: str, tag: str) -> str:
    return f"{{{ns}}}{tag}"


# ---- XML ----------------------------------------------------------------------------------------------------------
def _parser():
    from lxml import etree
    return etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, dtd_validation=False,
                           huge_tree=False, remove_pis=True)


def parse_xml(raw: bytes, what: str):
    """Parse untrusted XML: size-limited, no DTD at all (no entity expansion, no external entities)."""
    from lxml import etree
    if len(raw) > MAX_XML:
        raise SSOError(f"{what}: larger than {MAX_XML // 1024} KiB")
    if re.search(rb"<!\s*(DOCTYPE|ENTITY)", raw, re.I):
        raise SSOError(f"{what}: DTDs are not accepted")
    try:
        root = etree.fromstring(raw, _parser())
    except etree.XMLSyntaxError:
        raise SSOError(f"{what}: not well-formed XML") from None
    if root is None:
        raise SSOError(f"{what}: empty")
    return root


def _text(el) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def _time(v: str | None) -> float | None:
    """xs:dateTime (SAML times are UTC) -> epoch seconds."""
    if not v:
        return None
    try:
        d = dt.datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
    except ValueError:
        raise SSOError(f"the SAML response has a malformed time: {v[:40]}", 401) from None
    return (d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)).timestamp()


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- certificates -------------------------------------------------------------------------------------------------
def load_cert(v: str):
    """A PEM certificate or the bare base64 DER of metadata's X509Certificate."""
    from cryptography import x509
    from cryptography.hazmat.primitives.asymmetric import ec, rsa
    s = str(v or "").strip()
    try:
        if "-----BEGIN CERTIFICATE-----" in s:
            cert = x509.load_pem_x509_certificate(s.encode())
        else:
            cert = x509.load_der_x509_certificate(base64.b64decode(re.sub(r"\s+", "", s), validate=True))
    except (ValueError, TypeError):
        raise SSOError("not an X.509 certificate (PEM, or base64 as in IdP metadata)") from None
    key = cert.public_key()
    if isinstance(key, rsa.RSAPublicKey):
        if key.key_size < 2048:
            raise SSOError("the IdP signing certificate has an RSA key under 2048 bits")
    elif not isinstance(key, ec.EllipticCurvePublicKey):
        raise SSOError("the IdP signing certificate must have an RSA or EC key")
    return cert


def _pem(cert) -> str:
    from cryptography.hazmat.primitives import serialization
    return cert.public_bytes(serialization.Encoding.PEM).decode()


def cert_info(pem: str) -> dict:
    from cryptography.hazmat.primitives import hashes
    c = load_cert(pem)
    return {"subject": c.subject.rfc4514_string()[:200], "not_after": c.not_valid_after_utc.timestamp(),
            "expired": c.not_valid_after_utc.timestamp() < db.now(),
            "sha256": c.fingerprint(hashes.SHA256()).hex(":").upper()}


# ---- metadata -----------------------------------------------------------------------------------------------------
def parse_metadata(raw: bytes, entity_id: str | None = None) -> dict:
    """IdP metadata -> {entity_id, sso_url, certs}. An EntitiesDescriptor needs `entity_id` when it holds several
    IdPs."""
    root = parse_xml(raw, "IdP metadata")
    if root.tag == _q(MD, "EntityDescriptor"):
        cands = [root]
    elif root.tag == _q(MD, "EntitiesDescriptor"):
        cands = root.findall(".//md:EntityDescriptor", NS)
    else:
        raise SSOError("IdP metadata: no EntityDescriptor")
    cands = [e for e in cands if e.find("md:IDPSSODescriptor", NS) is not None]
    if entity_id:
        cands = [e for e in cands if e.get("entityID") == entity_id] or cands[:0]
    if len(cands) != 1:
        raise SSOError("IdP metadata: " + ("no identity provider (IDPSSODescriptor)" if not cands else
                                           "several identity providers: give the IdP entity ID"))
    ent = cands[0]
    idp = ent.find("md:IDPSSODescriptor", NS)
    sso_url = ""
    for s in idp.findall("md:SingleSignOnService", NS):
        if s.get("Binding") == BIND_REDIRECT:
            sso_url = (s.get("Location") or "").strip()
            break
    if not sso_url:
        raise SSOError("IdP metadata: no SingleSignOnService with the HTTP-Redirect binding")
    certs = []
    for kd in idp.findall("md:KeyDescriptor", NS):
        if kd.get("use") in (None, "", "signing"):
            for x in kd.findall("ds:KeyInfo/ds:X509Data/ds:X509Certificate", NS):
                pem = _pem(load_cert(_text(x)))
                if pem not in certs:
                    certs.append(pem)
    if not certs:
        raise SSOError("IdP metadata: no signing certificate")
    return {"entity_id": ent.get("entityID") or "", "sso_url": sso_url, "certs": certs[:MAX_CERTS]}


def fetch_metadata(url: str) -> bytes:
    u = urlsplit(url)
    if u.scheme != "https" or not u.hostname:
        raise SSOError("the metadata URL must be an https:// URL")
    try:
        st, _, raw = connectors.https("GET", url, {"Accept": "application/samlmetadata+xml, application/xml"},
                                      limit=MAX_XML)
    except connectors.ConnectorError as e:
        raise SSOError(f"IdP metadata: {e}", 502) from None
    if st != 200:
        raise SSOError(f"IdP metadata: HTTP {st}", 502)
    return raw


# ---- configuration ------------------------------------------------------------------------------------------------
def _stored(org_id: str) -> tuple[bool, dict]:
    with db.conn() as c:
        r = c.execute("SELECT saml_enabled, saml_config FROM org_security WHERE org_id=?", (org_id,)).fetchone()
    return (bool(r[0]), db.uj(r[1], {}) or {}) if r else (False, {})


def config(org_id: str) -> dict:
    en, cfg = _stored(org_id)
    certs = []
    for p in cfg.get("certs", []):
        try:
            certs.append(cert_info(p))
        except SSOError:
            pass
    return {"enabled": en, "idp_entity_id": cfg.get("idp_entity_id", ""), "idp_sso_url": cfg.get("idp_sso_url", ""),
            "certs": certs, "domains": cfg.get("domains", []), "default_role": cfg.get("default_role", "engineer"),
            "metadata_url": cfg.get("metadata_url", "")}


def sp(org_id: str, base: str) -> dict:
    """This organisation's service-provider endpoints."""
    root = f"{base.rstrip('/')}/api/auth/saml/{org_id}"
    return {"entity_id": root + "/metadata", "acs_url": root + "/acs", "metadata_url": root + "/metadata",
            "start_url": root + "/start"}


def set_config(org_id: str, by: str, body: dict) -> dict:
    """Save the SAML configuration: from `metadata_xml` / `metadata_url` (IdP entity ID, SSO URL, certificates), or
    the explicit fields; `idp_cert` (one PEM, or a list) replaces the certificates. A new IdP entity ID needs its
    certificate(s) again (a stored certificate is never trusted for another IdP)."""
    _, old = _stored(org_id)
    entity = str(body.get("idp_entity_id") or "").strip()[:500]
    sso_url = str(body.get("idp_sso_url") or "").strip()[:2000]
    certs: list[str] | None = None
    murl = str(body.get("metadata_url") or "").strip()[:2000]
    mxml = body.get("metadata_xml")
    if mxml or murl:
        md = parse_metadata(str(mxml).encode() if mxml else fetch_metadata(murl), entity or None)
        entity, sso_url, certs = md["entity_id"], md["sso_url"], md["certs"]
    if body.get("idp_cert"):
        raw = body["idp_cert"] if isinstance(body["idp_cert"], list) else \
            re.findall(r"-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----", str(body["idp_cert"]), re.S) \
            or [str(body["idp_cert"])]
        certs = [_pem(load_cert(x)) for x in raw][:MAX_CERTS]
    if not entity:
        raise SSOError("the IdP entity ID is required (or upload the IdP metadata)")
    u = urlsplit(sso_url)
    if u.scheme != "https" or not u.hostname or u.fragment:
        raise SSOError("the IdP single sign-on URL must be an https:// URL")
    if certs is None:
        if old.get("idp_entity_id") and old["idp_entity_id"] != entity and old.get("certs"):
            raise SSOError("the IdP entity ID changed: give its signing certificate again (a stored certificate is "
                           "never trusted for another identity provider)")
        certs = old.get("certs", []) if old.get("idp_entity_id") == entity else []
    domains = sso._clean_domains(body.get("domains"))
    if not domains:
        raise SSOError("give at least one allowed email domain (e.g. example.com)")
    role = str(body.get("default_role") or "engineer")
    if role not in sso.JIT_ROLES:
        raise SSOError(f"the default role must be one of {', '.join(sso.JIT_ROLES)}")
    enabled = bool(body.get("enabled", True))
    if enabled and not certs:
        raise SSOError("the IdP signing certificate is required")
    if enabled:
        sso.check_domains_free(org_id, domains)
    cfg = {"idp_entity_id": entity, "idp_sso_url": sso_url, "certs": certs, "domains": domains,
           "default_role": role, "metadata_url": murl or (old.get("metadata_url", "") if not mxml else "")}
    from . import ssodomains
    ssodomains.ensure(org_id, domains, by)          # each domain gets its DNS proof token (backend/ssodomains.py)
    with db.conn() as c:
        c.execute("INSERT INTO org_security (org_id, require_2fa, sso_required, saml_enabled, saml_config, updated,"
                  " updated_by) VALUES (?,0,0,?,?,?,?) ON CONFLICT(org_id) DO UPDATE SET"
                  " saml_enabled=excluded.saml_enabled, saml_config=excluded.saml_config, updated=excluded.updated,"
                  " updated_by=excluded.updated_by", (org_id, int(enabled), db.j(cfg), db.now(), by))
        if not enabled:        # SAML off (and OIDC not on): password sign-in must work again
            c.execute("UPDATE org_security SET sso_required=0 WHERE org_id=? AND COALESCE(sso_enabled, 0)=0",
                      (org_id,))
    return config(org_id)


def sp_metadata(org_id: str, base: str) -> bytes:
    from lxml import etree
    e = sp(org_id, base)
    root = etree.Element(_q(MD, "EntityDescriptor"), nsmap={"md": MD}, entityID=e["entity_id"])
    d = etree.SubElement(root, _q(MD, "SPSSODescriptor"), AuthnRequestsSigned="false", WantAssertionsSigned="true",
                         protocolSupportEnumeration=PROTO)
    etree.SubElement(d, _q(MD, "NameIDFormat")).text = NAMEID_EMAIL
    etree.SubElement(d, _q(MD, "AssertionConsumerService"), Binding=BIND_POST, Location=e["acs_url"], index="0",
                     isDefault="true")
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8")


# ---- the flow -----------------------------------------------------------------------------------------------------
def _enabled_cfg(org_id: str) -> dict:
    en, cfg = _stored(org_id)
    if not en or not cfg.get("certs"):
        raise SSOError("SAML single sign-on is not set up for this organisation", 404)
    return cfg


def start(org_id: str, base: str, nxt: str | None = None) -> tuple[str, str]:
    """(the IdP URL carrying the AuthnRequest, RelayState). The RelayState also goes into the browser cookie."""
    from lxml import etree
    cfg = _enabled_cfg(org_id)
    e = sp(org_id, base)
    rid, relay, now = "_" + secrets.token_hex(20), secrets.token_urlsafe(32), db.now()
    with db.conn() as c:
        c.execute("DELETE FROM saml_requests WHERE expires<?", (now,))
        c.execute("INSERT INTO saml_requests (request_id, org_id, relay_hash, next, created, expires) VALUES"
                  " (?,?,?,?,?,?)", (rid, org_id, auth._th(relay), sso._safe_next(nxt), now, now + REQUEST_S))
    req = etree.Element(_q(PROTO, "AuthnRequest"), nsmap={"samlp": PROTO, "saml": ASSERT}, ID=rid, Version="2.0",
                        IssueInstant=_iso(now), Destination=cfg["idp_sso_url"], ProtocolBinding=BIND_POST,
                        AssertionConsumerServiceURL=e["acs_url"])
    etree.SubElement(req, _q(ASSERT, "Issuer")).text = e["entity_id"]
    etree.SubElement(req, _q(PROTO, "NameIDPolicy"), Format=NAMEID_EMAIL, AllowCreate="true")
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    deflated = co.compress(etree.tostring(req)) + co.flush()
    q = urlencode({"SAMLRequest": base64.b64encode(deflated).decode(), "RelayState": relay})
    url = cfg["idp_sso_url"]
    return url + ("&" if "?" in url else "?") + q, relay


def _take_request(org_id: str, rid: str, relay: str) -> dict:
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM saml_requests WHERE request_id=?", (rid,)).fetchone())
        if r:
            c.execute("DELETE FROM saml_requests WHERE request_id=?", (rid,))            # single use
    if not r or r["org_id"] != org_id or r["expires"] < db.now() \
            or not hmac.compare_digest(r["relay_hash"], auth._th(relay or "")):
        raise SSOError("this SAML response does not answer a sign-in started here (unknown, expired or already used "
                       "request); start again", 401)
    return r


def _remember_assertion(org_id: str, assertion_id: str, until: float) -> None:
    """Record an accepted assertion ID until it expires; a second use raises (replay)."""
    h = hashlib.sha256(f"{org_id}\n{assertion_id}".encode()).hexdigest()
    now = db.now()
    try:
        with db.conn() as c:
            c.execute("DELETE FROM saml_assertions WHERE expires<?", (now,))
            c.execute("INSERT INTO saml_assertions (assertion_hash, org_id, created, expires) VALUES (?,?,?,?)",
                      (h, org_id, now, until))
    except db.IntegrityError:
        raise SSOError("this SAML assertion was already used (replay)", 401) from None


def _verify_signature(raw: bytes, certs: list[str]):
    """The signed Assertion as signxml returns it (what the signature covers), or SSOError."""
    from signxml import DigestAlgorithm, SignatureConfiguration, SignatureMethod, XMLVerifier
    from signxml.exceptions import InvalidCertificate, InvalidInput, InvalidSignature
    sm = SignatureMethod
    conf = SignatureConfiguration(
        location=f"./{_q(ASSERT, 'Assertion')}/", expect_references=1,
        signature_methods=frozenset({sm.RSA_SHA256, sm.RSA_SHA384, sm.RSA_SHA512, sm.ECDSA_SHA256, sm.ECDSA_SHA384,
                                     sm.ECDSA_SHA512}),
        digest_algorithms=frozenset({DigestAlgorithm.SHA256, DigestAlgorithm.SHA384, DigestAlgorithm.SHA512}))
    expired = False
    for pem in certs:
        try:
            return XMLVerifier().verify(raw, x509_cert=pem, parser=_parser(), expect_config=conf).signed_xml
        except InvalidCertificate:
            expired = True
        except (InvalidSignature, InvalidInput, ValueError, TypeError):
            continue
        except Exception:                       # noqa: BLE001 - any other signxml / lxml failure is a refusal
            continue
    if expired:
        raise SSOError("the SAML assertion is signed with an expired or invalid IdP certificate", 401)
    raise SSOError("the SAML assertion is not signed by the configured identity provider (signature invalid, "
                   "missing or not on the assertion)", 401)


def _attrs(assertion) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for a in assertion.findall("saml:AttributeStatement/saml:Attribute", NS):
        vals = [_text(v) for v in a.findall("saml:AttributeValue", NS)]
        for k in (a.get("Name"), a.get("FriendlyName")):
            if k:
                out.setdefault(k.strip().lower(), []).extend(v for v in vals if v)
    return out


def _first(attrs: dict, names) -> str:
    for n in names:
        for v in attrs.get(n, []):
            if v:
                return v
    return ""


def validate(org_id: str, raw: bytes, base: str, relay: str, now: float | None = None) -> tuple[dict, dict]:
    """Check a posted SAML Response (see the module docstring). Returns (claims, request row)."""
    cfg = _enabled_cfg(org_id)
    e = sp(org_id, base)
    now = db.now() if now is None else now
    root = parse_xml(raw, "SAML response")
    if root.tag != _q(PROTO, "Response") or root.get("Version") != "2.0":
        raise SSOError("not a SAML 2.0 Response", 400)
    irt = root.get("InResponseTo")
    if not irt:
        raise SSOError("unsolicited SAML response: sign in from the platform (IdP-initiated sign-in is not accepted)",
                       401)
    req = _take_request(org_id, irt, relay)
    dest = root.get("Destination")
    if dest is not None and dest != e["acs_url"]:
        raise SSOError("the SAML response is addressed to another endpoint (Destination)", 401)
    iss = root.find("saml:Issuer", NS)
    if iss is not None and _text(iss) != cfg["idp_entity_id"]:
        raise SSOError("the SAML response comes from another identity provider (Issuer)", 401)
    code = root.find("samlp:Status/samlp:StatusCode", NS)
    if code is None or code.get("Value") != SUCCESS:
        sub = root.find("samlp:Status/samlp:StatusCode/samlp:StatusCode", NS)
        msg = _text(root.find("samlp:Status/samlp:StatusMessage", NS))
        raise SSOError("the identity provider refused the sign-in: " + (msg or (sub.get("Value") if sub is not None
                       else code.get("Value") if code is not None else "no status"))[:200], 401)
    if root.find(".//saml:EncryptedAssertion", NS) is not None:
        raise SSOError("encrypted assertions are not supported: turn assertion encryption off at the IdP", 400)
    every = root.findall(".//saml:Assertion", NS)
    direct = root.findall("saml:Assertion", NS)
    if len(every) != 1 or len(direct) != 1:
        raise SSOError("the SAML response must contain exactly one assertion", 401)
    a_id = direct[0].get("ID") or ""
    ids = [el.get("ID") for el in root.iter() if isinstance(el.tag, str) and el.get("ID")]
    if not a_id or len(ids) != len(set(ids)):
        raise SSOError("the SAML response has a missing or duplicate ID", 401)

    a = _verify_signature(raw, cfg["certs"])            # from here on, only what the signature covers
    if a is None or a.tag != _q(ASSERT, "Assertion") or a.get("ID") != a_id:
        raise SSOError("the signature does not cover the assertion", 401)
    if a.get("Version") != "2.0":
        raise SSOError("not a SAML 2.0 assertion", 401)
    if _text(a.find("saml:Issuer", NS)) != cfg["idp_entity_id"]:
        raise SSOError("the assertion comes from another identity provider (Issuer)", 401)
    cond = a.find("saml:Conditions", NS)
    if cond is None:
        raise SSOError("the assertion has no Conditions", 401)
    nb, noa = _time(cond.get("NotBefore")), _time(cond.get("NotOnOrAfter"))
    if nb is not None and now + SKEW_S < nb:
        raise SSOError("the assertion is not valid yet (NotBefore; check the clocks)", 401)
    if noa is None or now - SKEW_S >= noa:
        raise SSOError("the assertion has expired (NotOnOrAfter)", 401)
    restr = cond.findall("saml:AudienceRestriction", NS)
    if not restr or any(e["entity_id"] not in [_text(x) for x in r.findall("saml:Audience", NS)] for r in restr):
        raise SSOError("the assertion is for another service provider (Audience)", 401)
    subj = a.find("saml:Subject", NS)
    nameid = _text(subj.find("saml:NameID", NS)) if subj is not None else ""
    if not nameid:
        raise SSOError("the assertion has no NameID", 401)
    until = noa
    ok_conf = False
    for sc in (subj.findall("saml:SubjectConfirmation", NS) if subj is not None else []):
        d = sc.find("saml:SubjectConfirmationData", NS)
        if sc.get("Method") != BEARER or d is None:
            continue
        sc_noa, sc_nb = _time(d.get("NotOnOrAfter")), _time(d.get("NotBefore"))
        if d.get("Recipient") != e["acs_url"] or sc_noa is None or now - SKEW_S >= sc_noa \
                or (sc_nb is not None and now + SKEW_S < sc_nb) or d.get("InResponseTo") != irt:
            continue
        ok_conf, until = True, max(until, sc_noa)
        break
    if not ok_conf:
        raise SSOError("the assertion has no valid bearer confirmation for this sign-in (Recipient, NotOnOrAfter, "
                       "InResponseTo)", 401)
    _remember_assertion(org_id, a_id, until + SKEW_S)
    attrs = _attrs(a)
    email = _first(attrs, EMAIL_ATTRS) or (nameid if re.fullmatch(r"[^@\s]+@[^@\s]+", nameid) else "")
    name = _first(attrs, NAME_ATTRS) or " ".join(x for x in (_first(attrs, GIVEN_ATTRS),
                                                            _first(attrs, SURNAME_ATTRS)) if x)
    claims = {"sub": nameid, "email": email, **({"name": name} if name else {})}
    return claims, req


def finish(org_id: str, saml_response: str, relay: str, cookie_relay: str | None, base: str,
           client: str | None = None) -> tuple[str, dict, str]:
    """The IdP posted to the ACS: (session token, user, next path)."""
    if not cookie_relay or not relay or not hmac.compare_digest(cookie_relay, relay):
        raise SSOError("this sign-in was not started in this browser; start again", 400)
    try:
        raw = base64.b64decode(re.sub(r"\s+", "", saml_response or ""), validate=True)
    except ValueError:
        raise SSOError("the SAML response is not base64", 400) from None
    claims, req = validate(org_id, raw, base, relay)
    _, cfg = _stored(org_id)
    u = sso.provision(org_id, {"domains": cfg.get("domains", []), "default_role": cfg.get("default_role", "engineer")},
                      "saml:" + cfg["idp_entity_id"], claims)
    sso.check_network(u, client)
    return auth.new_session(u["id"]), u, req["next"] or "/"
