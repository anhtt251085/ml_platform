# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Two-factor sign-in: TOTP (RFC 6238: HMAC-SHA1, 6 digits, 30-second steps) with single-use recovery codes.

Flow
  enrol      begin_enrol() stores a new secret (encrypted at rest with the connector Fernet key) and returns an
             otpauth:// URI for any authenticator app (as a QR code); confirm_enrol() with a first code switches 2FA
             on and returns 10 recovery codes, shown once (only their SHA-256 is stored).
  sign in    the password step returns a short-lived challenge (`mfa_token`, 5 minutes, at most 5 tries) instead of
             a session; complete_login() with a TOTP code or a recovery code turns it into a session.
  policy     an organisation can require 2FA: a member without it gets an *enrolment* challenge at sign-in and
             receives the session once enrolment is confirmed.
Security
  * A code is accepted for its step and one step either side (clock drift); a step once used is never accepted
    again (the last accepted step is stored and advanced atomically), so an observed code cannot be replayed.
  * Failures count in the DB-backed sign-in throttle (backend/auth.py) per user: 10 per 15 minutes.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
import time
from urllib.parse import quote, urlencode

from . import auth, db

PERIOD, DIGITS, WINDOW = 30, 6, 1
CHALLENGE_S, CHALLENGE_TRIES = 300, 5
RECOVERY_CODES = 10


class MFAError(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


# ---- RFC 6238 -----------------------------------------------------------------------------------------------------
def new_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")


def _key(secret: str) -> bytes:
    s = secret.strip().replace(" ", "").upper()
    return base64.b32decode(s + "=" * (-len(s) % 8))


def hotp(secret: str, counter: int) -> str:
    mac = hmac.new(_key(secret), struct.pack(">Q", counter), hashlib.sha1).digest()
    off = mac[-1] & 0x0F
    n = (struct.unpack(">I", mac[off:off + 4])[0] & 0x7FFFFFFF) % 10 ** DIGITS
    return str(n).zfill(DIGITS)


def totp(secret: str, at: float | None = None) -> str:
    return hotp(secret, int((time.time() if at is None else at) // PERIOD))


def otpauth_uri(secret: str, account: str, issuer: str = "SAI Platform") -> str:
    label = quote(f"{issuer}:{account}", safe="@:")
    return f"otpauth://totp/{label}?" + urlencode({"secret": secret, "issuer": issuer, "algorithm": "SHA1",
                                                  "digits": DIGITS, "period": PERIOD})


def _match_step(secret: str, code: str, at: float | None = None) -> int | None:
    code = (code or "").strip().replace(" ", "")
    if not (len(code) == DIGITS and code.isdigit()):
        return None
    step = int((time.time() if at is None else at) // PERIOD)
    for s in range(step - WINDOW, step + WINDOW + 1):
        if hmac.compare_digest(hotp(secret, s), code):
            return s
    return None


# ---- storage ------------------------------------------------------------------------------------------------------
def _enc(secret: str) -> str:
    from .connectors import _fernet
    return _fernet().encrypt(secret.encode()).decode()


def _dec(blob: str) -> str:
    from .connectors import _fernet
    return _fernet().decrypt(blob.encode()).decode()


def _row(uid: str) -> dict | None:
    with db.conn() as c:
        return db.row(c.execute("SELECT * FROM user_mfa WHERE user_id=?", (uid,)).fetchone())


def enabled(uid: str) -> bool:
    r = _row(uid)
    return bool(r and r["enabled"])


def status(uid: str) -> dict:
    r = _row(uid) or {}
    with db.conn() as c:
        left = c.execute("SELECT COUNT(*) FROM mfa_recovery WHERE user_id=? AND used IS NULL", (uid,)).fetchone()[0]
    return {"enabled": bool(r.get("enabled")), "enabled_at": r.get("enabled_at"),
            "pending": bool(r) and not r.get("enabled"), "recovery_codes_left": left if r.get("enabled") else 0}


def _rkey(uid: str) -> str:
    return hashlib.sha256(f"mfa\n{uid}".encode()).hexdigest()


def _throttle(uid: str):
    if auth.throttled(_rkey(uid)):
        raise MFAError("too many wrong codes; try again in 15 minutes", 429)


def begin_enrol(uid: str, account: str, issuer: str = "SAI Platform") -> dict:
    """A new (pending) secret; replaces an unconfirmed one. Refused while 2FA is on (disable it first)."""
    if enabled(uid):
        raise MFAError("two-factor sign-in is already on; turn it off first to enrol a new authenticator", 409)
    secret = new_secret()
    with db.conn() as c:
        c.execute("DELETE FROM user_mfa WHERE user_id=?", (uid,))
        c.execute("INSERT INTO user_mfa (user_id, secret, enabled, last_step, created) VALUES (?,?,0,0,?)",
                  (uid, _enc(secret), db.now()))
    return {"secret": secret, "otpauth_uri": otpauth_uri(secret, account, issuer), "period": PERIOD,
            "digits": DIGITS}


def _new_recovery(uid: str) -> list[str]:
    codes = [f"{secrets.token_hex(4)}-{secrets.token_hex(4)}" for _ in range(RECOVERY_CODES)]
    with db.conn() as c:
        c.execute("DELETE FROM mfa_recovery WHERE user_id=?", (uid,))
        for code in codes:
            c.execute("INSERT INTO mfa_recovery (user_id, code_hash, used) VALUES (?,?,NULL)", (uid, _rh(code)))
    return codes


def _rh(code: str) -> str:
    return hashlib.sha256(code.strip().lower().replace(" ", "").encode()).hexdigest()


def _consume_step(uid: str, step: int) -> bool:
    """Advance the last accepted step; False when this step (or a later one) was already used: a replay."""
    with db.conn() as c:
        cur = c.execute("UPDATE user_mfa SET last_step=? WHERE user_id=? AND last_step<?", (step, uid, step))
        return cur.rowcount == 1


def confirm_enrol(uid: str, code: str) -> list[str]:
    """Switch 2FA on with a first code from the authenticator; returns the recovery codes (shown once)."""
    _throttle(uid)
    r = _row(uid)
    if not r or r["enabled"]:
        raise MFAError("start the enrolment first", 409)
    step = _match_step(_dec(r["secret"]), code)
    if step is None or not _consume_step(uid, step):
        auth.record_failure(_rkey(uid))
        raise MFAError("wrong code: check the time on your phone and enter the current code")
    with db.conn() as c:
        c.execute("UPDATE user_mfa SET enabled=1, enabled_at=? WHERE user_id=?", (db.now(), uid))
    auth.clear_failures(_rkey(uid))
    return _new_recovery(uid)


def verify(uid: str, code: str) -> str:
    """Check a TOTP code or a recovery code (single use). Returns "totp" or "recovery"; raises MFAError."""
    _throttle(uid)
    r = _row(uid)
    if not r or not r["enabled"]:
        raise MFAError("two-factor sign-in is not on for this account", 409)
    code = (code or "").strip()
    step = _match_step(_dec(r["secret"]), code)
    if step is not None:
        if _consume_step(uid, step):
            auth.clear_failures(_rkey(uid))
            return "totp"
        auth.record_failure(_rkey(uid))
        raise MFAError("this code was already used; wait for the next one")
    if code and not code.replace(" ", "").isdigit():
        with db.conn() as c:
            hit = c.execute("UPDATE mfa_recovery SET used=? WHERE user_id=? AND code_hash=? AND used IS NULL",
                            (db.now(), uid, _rh(code))).rowcount == 1
        if hit:
            auth.clear_failures(_rkey(uid))
            return "recovery"
    auth.record_failure(_rkey(uid))
    raise MFAError("wrong code")


def regenerate_recovery(uid: str, code: str) -> list[str]:
    verify(uid, code)
    return _new_recovery(uid)


def disable(uid: str):
    with db.conn() as c:
        c.execute("DELETE FROM user_mfa WHERE user_id=?", (uid,))
        c.execute("DELETE FROM mfa_recovery WHERE user_id=?", (uid,))


# ---- sign-in challenges -------------------------------------------------------------------------------------------
def challenge(uid: str, purpose: str) -> str:
    """The second-step ticket the password step hands out (purpose "verify" or "enrol"); only its hash is stored."""
    token = "mfa_" + secrets.token_urlsafe(32)
    now = db.now()
    with db.conn() as c:
        c.execute("DELETE FROM mfa_challenges WHERE expires<?", (now,))
        c.execute("INSERT INTO mfa_challenges (token_hash, user_id, purpose, created, expires, attempts)"
                  " VALUES (?,?,?,?,?,0)", (auth._th(token), uid, purpose, now, now + CHALLENGE_S))
    return token


def _redeem(token: str, purpose: str) -> str:
    """The user of a live challenge; every call counts as a try (at most CHALLENGE_TRIES)."""
    th = auth._th(token or "")
    with db.conn() as c:
        r = c.execute("SELECT user_id, purpose, expires, attempts FROM mfa_challenges WHERE token_hash=?",
                      (th,)).fetchone()
        if r:
            c.execute("UPDATE mfa_challenges SET attempts=attempts+1 WHERE token_hash=?", (th,))
    if not r or r["purpose"] != purpose or r["expires"] < db.now():
        raise MFAError("the sign-in step expired; sign in again", 401)
    if r["attempts"] >= CHALLENGE_TRIES:
        _drop(token)
        raise MFAError("too many tries; sign in again", 401)
    u = auth.user(r["user_id"])
    if not u or u["disabled"]:
        raise MFAError("account disabled", 401)
    return r["user_id"]


def _drop(token: str):
    with db.conn() as c:
        c.execute("DELETE FROM mfa_challenges WHERE token_hash=?", (auth._th(token or ""),))


def complete_login(token: str, code: str) -> tuple[str, dict, str]:
    """Second step of a password sign-in: (session token, user, method "totp" | "recovery")."""
    uid = _redeem(token, "verify")
    method = verify(uid, code)
    _drop(token)
    return auth.new_session(uid), auth.user(uid), method


def enrol_from_challenge(token: str) -> dict:
    """An organisation requires 2FA and this member has none: start enrolment with the sign-in ticket."""
    uid = _redeem(token, "enrol")
    u = auth.user(uid)
    return begin_enrol(uid, u["email"])


def confirm_from_challenge(token: str, code: str) -> tuple[str, dict, list[str]]:
    uid = _redeem(token, "enrol")
    codes = confirm_enrol(uid, code)
    _drop(token)
    return auth.new_session(uid), auth.user(uid), codes
