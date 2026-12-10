# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Outgoing email (round 20): the welcome email with next steps, through an outbox.

Off by default. Configuration (environment, read when used):

  SAI_PLATFORM_SMTP_HOST        SMTP server; unset or empty: email is off and nothing is queued
  SAI_PLATFORM_SMTP_PORT        default 587 (465 with SECURITY=ssl)
  SAI_PLATFORM_SMTP_SECURITY    starttls (default), ssl (implicit TLS) or none (a local relay only)
  SAI_PLATFORM_SMTP_USER        login user (optional)
  SAI_PLATFORM_SMTP_PASSWORD    login password (optional; never logged, never stored in the outbox)
  SAI_PLATFORM_SMTP_FROM        sender address, e.g. "SAI Platform <noreply@example.com>" (required when on)
  SAI_PLATFORM_SMTP_TIMEOUT     seconds per connection, default 20
  SAI_PLATFORM_MAIL_KEEP_DAYS   sent / failed / skipped outbox rows are deleted after this many days (default 30)

A request never sends mail: it inserts a row into `mail_outbox` and returns. The maintenance loop (every job worker,
about once a minute) sends what is due, with retries and backoff (1 min, 5 min, 15 min, 1 h, 3 h, 6 h, 12 h; failed
after 8 attempts). The recipient's address is read when the mail is sent; a disabled user or a user who opted out
(Security page, Email) is skipped. Mails carry no password, token or link that signs anyone in.
"""

from __future__ import annotations

import html
import logging
import os
import smtplib
import ssl
import time
import uuid
from email.message import EmailMessage
from email.utils import make_msgid, parseaddr

from . import config, db

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 8
BACKOFF = (60, 300, 900, 3600, 3 * 3600, 6 * 3600, 12 * 3600)
LEASE_S = 300                     # a row being sent is not claimed again by another worker for this long
DAY = 86400.0

# tests (and a deployment with its own mail API) may replace the transport: callable(EmailMessage, settings dict)
TRANSPORT = None


def settings() -> dict:
    env = os.environ.get
    sec = (env("SAI_PLATFORM_SMTP_SECURITY") or "starttls").strip().lower()
    if sec not in ("starttls", "ssl", "none"):
        sec = "starttls"
    try:
        port = int(env("SAI_PLATFORM_SMTP_PORT") or (465 if sec == "ssl" else 587))
    except ValueError:
        port = 587
    try:
        timeout = float(env("SAI_PLATFORM_SMTP_TIMEOUT") or 20)
    except ValueError:
        timeout = 20.0
    return {"host": (env("SAI_PLATFORM_SMTP_HOST") or "").strip(), "port": port, "security": sec,
            "user": env("SAI_PLATFORM_SMTP_USER") or "", "password": env("SAI_PLATFORM_SMTP_PASSWORD") or "",
            "from": (env("SAI_PLATFORM_SMTP_FROM") or "").strip(), "timeout": timeout}


def enabled() -> bool:
    s = settings()
    return bool(s["host"] and s["from"])


def public_settings() -> dict:
    """What the admin page may show (no user, no password)."""
    s = settings()
    return {"enabled": enabled(), "host": s["host"] or None, "port": s["port"], "security": s["security"],
            "from": s["from"] or None, "keep_days": keep_days()}


def keep_days() -> float:
    try:
        return max(1.0, float(os.environ.get("SAI_PLATFORM_MAIL_KEEP_DAYS", "30")))
    except ValueError:
        return 30.0


# ---- preferences ---------------------------------------------------------------------------------------------------
def opted_out(user_id: str) -> bool:
    with db.conn() as c:
        r = c.execute("SELECT mail_opt_out FROM user_prefs WHERE user_id=?", (user_id,)).fetchone()
    return bool(r and r[0])


def set_opt_out(user_id: str, value: bool):
    with db.conn() as c:
        c.execute("INSERT INTO user_prefs (user_id, mail_opt_out, updated) VALUES (?,?,?)"
                  " ON CONFLICT (user_id) DO UPDATE SET mail_opt_out=excluded.mail_opt_out, updated=excluded.updated",
                  (user_id, 1 if value else 0, db.now()))


# ---- the outbox ----------------------------------------------------------------------------------------------------
def enqueue(user: dict, kind: str, subject: str, text: str, body_html: str | None, dedupe: str) -> str | None:
    """Queue a mail to `user` (never sends here). None when email is off, the user opted out, or a mail with the
    same `dedupe` key was queued before."""
    if not enabled() or opted_out(user["id"]):
        return None
    mid = "mail_" + uuid.uuid4().hex[:12]
    with db.conn() as c:
        cur = c.execute("INSERT INTO mail_outbox (id, dedupe, user_id, org_id, kind, subject, body_text, body_html,"
                        " status, attempts, next_try, created) VALUES (?,?,?,?,?,?,?,?,?,0,?,?)"
                        " ON CONFLICT (dedupe) DO NOTHING",
                        (mid, dedupe, user["id"], user.get("org_id"), kind, subject, text, body_html, "queued",
                         db.now(), db.now()))
        return mid if (cur.rowcount or 0) > 0 else None


def _send(msg: EmailMessage, s: dict):
    if TRANSPORT is not None:
        TRANSPORT(msg, s)
        return
    ctx = ssl.create_default_context()
    if s["security"] == "ssl":
        smtp = smtplib.SMTP_SSL(s["host"], s["port"], timeout=s["timeout"], context=ctx)
    else:
        smtp = smtplib.SMTP(s["host"], s["port"], timeout=s["timeout"])
    with smtp:
        smtp.ehlo()
        if s["security"] == "starttls":
            smtp.starttls(context=ctx)
            smtp.ehlo()
        if s["user"]:
            smtp.login(s["user"], s["password"])
        smtp.send_message(msg)


def _message(row: dict, to_addr: str, s: dict) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = row["subject"]
    msg["From"] = s["from"]
    msg["To"] = to_addr
    msg["Message-ID"] = make_msgid(domain=(parseaddr(s["from"])[1].rpartition("@")[2] or None))
    msg["Auto-Submitted"] = "auto-generated"
    msg.set_content(row["body_text"])
    if row.get("body_html"):
        msg.add_alternative(row["body_html"], subtype="html")
    return msg


def _error_text(e: BaseException, s: dict) -> str:
    t = f"{type(e).__name__}: {e}"
    if s.get("password"):
        t = t.replace(s["password"], "***")
    return t[:300]


def flush(now: float | None = None, limit: int = 50) -> dict:
    """Send what is due. Safe to run in every worker of every machine at once: a row is claimed (status 'sending',
    leased for LEASE_S) before it is sent, so two workers never send it twice unless a send outlives its lease."""
    report = {"sent": 0, "retry": 0, "failed": 0, "skipped": 0}
    if not enabled():
        return report
    s = settings()
    now = now or time.time()
    with db.conn() as c:
        due = [r[0] for r in c.execute("SELECT id FROM mail_outbox WHERE status IN ('queued','sending') AND next_try<=?"
                                       " ORDER BY created LIMIT ?", (now, limit))]
    for mid in due:
        with db.conn() as c:
            cur = c.execute("UPDATE mail_outbox SET status='sending', attempts=attempts+1, next_try=? WHERE id=?"
                            " AND status IN ('queued','sending') AND next_try<=?", (now + LEASE_S, mid, now))
            if (cur.rowcount or 0) != 1:
                continue                                   # another worker took it
            row = db.row(c.execute("SELECT * FROM mail_outbox WHERE id=?", (mid,)).fetchone())
            u = db.row(c.execute("SELECT email, disabled FROM users WHERE id=?", (row["user_id"],)).fetchone())
        if not u or u["disabled"] or not u["email"] or opted_out(row["user_id"]):
            _finish(mid, "skipped", None, now)
            report["skipped"] += 1
            continue
        try:
            _send(_message(row, u["email"], s), s)
        except Exception as e:                             # noqa: BLE001 - any SMTP / network error: retry later
            err = _error_text(e, s)
            if row["attempts"] >= MAX_ATTEMPTS:
                _finish(mid, "failed", err, now)
                report["failed"] += 1
                log.warning("mail %s failed for good after %s attempts: %s", mid, row["attempts"], err)
            else:
                wait = BACKOFF[min(row["attempts"] - 1, len(BACKOFF) - 1)]
                with db.conn() as c:
                    c.execute("UPDATE mail_outbox SET status='queued', next_try=?, last_error=? WHERE id=?",
                              (now + wait, err, mid))
                report["retry"] += 1
                log.info("mail %s not sent (attempt %s), retry in %s s: %s", mid, row["attempts"], wait, err)
            continue
        _finish(mid, "sent", None, now)
        report["sent"] += 1
    return report


def _finish(mid: str, status: str, err: str | None, now: float):
    with db.conn() as c:
        c.execute("UPDATE mail_outbox SET status=?, last_error=?, sent=? WHERE id=?",
                  (status, err, now if status == "sent" else None, mid))


def purge(now: float | None = None) -> int:
    now = now or time.time()
    with db.conn() as c:
        cur = c.execute("DELETE FROM mail_outbox WHERE status IN ('sent','failed','skipped') AND created<?",
                        (now - keep_days() * DAY,))
        return cur.rowcount or 0


def outbox_stats(org_id: str | None = None) -> dict:
    q = "SELECT status, COUNT(*) FROM mail_outbox" + (" WHERE org_id=?" if org_id else "") + " GROUP BY status"
    with db.conn() as c:
        counts = {r[0]: int(r[1]) for r in c.execute(q, (org_id,) if org_id else ())}
    return {k: counts.get(k, 0) for k in ("queued", "sending", "sent", "failed", "skipped")}


# ---- the welcome email ---------------------------------------------------------------------------------------------
HOW = {"admin": "An administrator of {org} created an account for you.",
       "sso": "Your account at {org} was created when you first signed in with single sign-on.",
       "scim": "Your organisation ({org}) added you through its identity provider."}
SIGN_IN = {"admin": "Sign in with your email address and the initial password your administrator gives you "
                    "(it is never sent by email), then change it under Security.",
           "sso": "Sign in with single sign-on: enter your work email on the sign-in page and choose "
                  "\"Sign in with SSO\".",
           "scim": "Sign in with single sign-on: enter your work email on the sign-in page and choose "
                   "\"Sign in with SSO\"."}
NEXT_STEPS = [
    ("Follow Getting started", "four short steps: pick your board, bring data or take a sample, train a small first "
                               "model and see its accuracy, RAM, flash and latency on your board.", "/#/start"),
    ("Try a sample project", "synthetic demo data for vibration, audio, gas sensing and more, one click each.",
     "/#/projects"),
    ("Take the tours", "AutoML, Board Farm and Model Studio each have a short tour (Help, Take the tour).", None),
    ("Read the guide", "the getting-started guide explains boards, data, projects and results.",
     "/docs/getting-started"),
]


def welcome_content(user: dict, org_name: str, how: str) -> tuple[str, str, str]:
    """Subject, plain text and HTML of the welcome email. Only the user's name, the organisation's name and links to
    the platform's own pages (SAI_PLATFORM_PUBLIC_URL); no credentials."""
    brand = config.BRAND_NAME
    base = config.PUBLIC_URL
    name = (user.get("name") or "").strip() or "there"
    subject = f"Welcome to {brand}"
    text = [f"Hello {name},", "", HOW[how].format(org=org_name), "", SIGN_IN[how]
            + (f" The platform is at {base}/" if base else ""), "", "Next steps:"]
    for i, (t, d, link) in enumerate(NEXT_STEPS, 1):
        text.append(f"{i}. {t}: {d}" + (f" {base}{link}" if base and link else ""))
    text += ["", "You can turn these emails off under Security, Email, in the app.", "", f"- {brand}"]
    e = html.escape
    items = "".join(
        f"<li><b>{e(t)}</b>: {e(d)}"
        + (f' <a href="{e(base + link, quote=True)}">Open</a>' if base and link else "") + "</li>"
        for t, d, link in NEXT_STEPS)
    body = (f'<!doctype html><html><body style="font-family:system-ui,sans-serif;font-size:14px;line-height:1.5;'
            f'color:#16191f;max-width:560px">'
            f"<h1 style=\"font-size:20px\">Welcome to {e(brand)}</h1><p>Hello {e(name)},</p>"
            f"<p>{e(HOW[how].format(org=org_name))}</p><p>{e(SIGN_IN[how])}</p>"
            + (f'<p><a href="{e(base + "/", quote=True)}">Open {e(brand)}</a></p>' if base else "")
            + f"<h2 style=\"font-size:16px\">Next steps</h2><ol>{items}</ol>"
            f'<p style="color:#646b78;font-size:12px">You can turn these emails off under Security, Email, in the app.'
            f"</p></body></html>")
    return subject, "\n".join(text) + "\n", body


def welcome(user: dict, how: str) -> str | None:
    """Queue the welcome email for a new user (once per user, whoever calls it). Never raises: a mail problem must
    not fail the sign-in or the user creation that triggered it."""
    if how not in HOW:
        raise ValueError(how)
    try:
        if not enabled():
            return None
        from . import auth
        org = auth.org(user.get("org_id")) or {}
        subject, text, body = welcome_content(user, org.get("name") or config.BRAND_NAME, how)
        return enqueue(user, "welcome", subject, text, body, f"welcome:{user['id']}")
    except Exception:                                      # noqa: BLE001
        log.exception("welcome email for %s not queued", user.get("id"))
        return None
