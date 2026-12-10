# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Client side of expiring machine tokens (round 20), shared by the lab agent (agent/board_agent.py) and the VPC
worker (tools/vpc_worker.py). Standard library only: it is copied to lab PCs with the agent.

The platform answers every request of an agent / worker with X-SAI-Token-Expires (epoch seconds) and, from
SAI_PLATFORM_MACHINE_TOKEN_WARN_DAYS before the end, X-SAI-Token-Rotate: due. A client that keeps its token in a file
(--token-file, SAI_AGENT_TOKEN_FILE / SAI_VPC_TOKEN_FILE) then rotates by itself: it asks the platform for a new
token (the old one keeps working for the overlap), writes it to the file (mode 600, atomically when the directory
is writable) and uses it from the next request on. A client whose token comes from the environment or the command
line only warns (once an hour), since a new token it could not store would be lost at the next restart.
X-SAI-Token-Rotate: replaced means an admin rotated the token: the client warns until the new one is installed.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

WARN_EVERY_S = 3600
RETRY_EVERY_S = 3600


def read_token(token: str | None, token_file: str | None) -> str | None:
    """The token from its file (when given and readable), else the one given directly."""
    if token_file:
        try:
            t = Path(token_file).read_text().strip()
            if t:
                return t
        except OSError as e:
            if not token:
                raise SystemExit(f"cannot read the token file {token_file}: {e}") from None
    return token


def write_token(path: str, token: str):
    """Replace the token file's content: a new file renamed over the old one when the directory allows it (never a
    half-written token), else rewritten in place. Mode 600."""
    p = Path(path)
    try:
        fd, tmp = tempfile.mkstemp(prefix=".token-", dir=str(p.parent))
    except OSError:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(token + "\n")
        return
    try:
        with os.fdopen(fd, "w") as f:
            f.write(token + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class TokenKeeper:
    """Holds the current token; `seen(headers, rotate)` reacts to the platform's expiry headers. `rotate` is a
    function that calls the platform's rotate endpoint with the current token and returns its JSON answer."""

    def __init__(self, token: str, token_file: str | None = None, what: str = "token", log=None):
        self.token, self.file, self.what = token, token_file, what
        self.expires: float | None = None
        self._warned = 0.0
        self._tried = 0.0
        self._busy = False
        self.log = log or (lambda m: print(m, file=sys.stderr, flush=True))

    def can_store(self) -> bool:
        if not self.file:
            return False
        p = Path(self.file)
        return os.access(p, os.W_OK) or (not p.exists() and os.access(p.parent, os.W_OK))

    def _warn(self, msg: str):
        now = time.time()
        if now - self._warned >= WARN_EVERY_S:
            self._warned = now
            self.log(msg)

    def seen(self, headers, rotate) -> bool:
        """Called with each answer's headers. Returns True when the token was rotated now."""
        exp = headers.get("X-SAI-Token-Expires") if headers is not None else None
        if exp:
            try:
                self.expires = float(exp)
            except ValueError:
                pass
        state = (headers.get("X-SAI-Token-Rotate") or "") if headers is not None else ""
        when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(self.expires)) if self.expires else "soon"
        if state == "replaced":
            self._warn(f"the platform replaced this {self.what}; it stops working at {when}: install the new one "
                       f"(the token file, or the environment) and restart")
            return False
        if state != "due" or self._busy:
            return False
        if not self.can_store():
            self._warn(f"this {self.what} expires at {when}: rotate it in the admin console and install the new one, "
                       "or run with a writable token file (--token-file) to rotate automatically")
            return False
        if time.time() - self._tried < RETRY_EVERY_S:
            return False
        self._tried, self._busy = time.time(), True
        try:
            r = rotate()
            new = (r or {}).get("token")
            if not new:
                raise ValueError("no token in the answer")
            try:
                write_token(self.file, new)
            except OSError as e:          # rotated on the platform but not stored: keep it for this run, say so
                self.log(f"rotated the {self.what} but could not write {self.file} ({e}); the new token is used until "
                         "this process stops, the old one only during the overlap: rotate again in the admin console")
            self.token = new
            self.expires = r.get("expires")
            self.log(f"rotated the {self.what} (stored in {self.file}); the old one keeps working until "
                     + (time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(r["previous_token_until"]))
                        if r.get("previous_token_until") else "now"))
            return True
        except Exception as e:            # noqa: BLE001 - never stop the agent over a failed rotation
            self.log(f"could not rotate the {self.what}: {e}; trying again in an hour")
            return False
        finally:
            self._busy = False
