# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""DNS TXT lookups for the proof of an email domain (backend/ssodomains.py).

`resolver()` returns the resolver in use: dnspython's when it is installed (not a platform requirement), else a small
standard-library stub resolver that asks the recursive DNS servers of SAI_PLATFORM_DNS_SERVERS ("1.1.1.1,9.9.9.9:53")
or of /etc/resolv.conf: UDP with a random query id from a random source port (the answer must repeat the id and the
question), EDNS0 for answers up to 1232 bytes, TCP when the answer is truncated, CNAME chains followed inside the
answer. Tests replace it with `set_resolver`. Deployment: the API machines need outbound DNS (UDP and TCP port 53)
to their resolvers, or SAI_PLATFORM_DNS_SERVERS naming reachable ones.
"""

from __future__ import annotations

import ipaddress
import secrets
import socket
import struct
import time

from . import config

TXT, CNAME = 16, 5
TIMEOUT_S = 3.0


class DNSError(Exception):
    """The lookup failed (no answer, server failure): not the same as 'no such record'."""


class Resolver:
    def txt(self, name: str) -> list[str]:          # pragma: no cover - interface
        """The TXT records of `name` (each record's strings joined); [] when the name or the record does not exist."""
        raise NotImplementedError


# ---- the standard-library stub resolver -----------------------------------------------------------------------------
def _servers() -> list[tuple[str, int]]:
    out = []
    spec = config.DNS_SERVERS
    items = [x.strip() for x in spec.split(",") if x.strip()] if spec else []
    if not items:
        try:
            with open("/etc/resolv.conf") as f:
                items = [ln.split()[1] for ln in f if ln.strip().startswith("nameserver") and len(ln.split()) > 1]
        except OSError:
            items = []
    for it in items:
        host, port = it, 53
        if it.startswith("["):                       # [v6]:port
            host, _, rest = it[1:].partition("]")
            port = int(rest[1:]) if rest.startswith(":") else 53
        elif it.count(":") == 1:
            host, p = it.split(":")
            port = int(p)
        try:
            ipaddress.ip_address(host.split("%")[0])
        except ValueError:
            continue
        out.append((host, port))
    return out


def _qname(name: str) -> bytes:
    out = b""
    for label in name.rstrip(".").split("."):
        b = label.encode("idna") if label else b""
        if not 0 < len(b) < 64:
            raise DNSError(f"not a DNS name: {name}")
        out += bytes([len(b)]) + b
    return out + b"\0"


def _query(name: str, qid: int) -> bytes:
    header = struct.pack(">HHHHHH", qid, 0x0100, 1, 0, 0, 1)        # recursion desired, one question, one OPT
    opt = b"\0" + struct.pack(">HHIH", 41, 1232, 0, 0)                 # EDNS0: 1232-byte answers
    return header + _qname(name) + struct.pack(">HH", TXT, 1) + opt


def _name(msg: bytes, i: int) -> tuple[str, int]:
    labels, jumped, end, hops = [], False, i, 0
    while True:
        if i >= len(msg):
            raise DNSError("truncated name")
        n = msg[i]
        if n & 0xC0 == 0xC0:                        # compression pointer
            if i + 1 >= len(msg) or hops > 64:
                raise DNSError("bad name pointer")
            if not jumped:
                end = i + 2
            i, jumped, hops = ((n & 0x3F) << 8) | msg[i + 1], True, hops + 1
            continue
        if n == 0:
            return ".".join(labels).lower(), (end if jumped else i + 1)
        labels.append(msg[i + 1:i + 1 + n].decode("ascii", "replace"))
        i += 1 + n


def parse(msg: bytes, qid: int, name: str) -> list[str] | None:
    """TXT strings for `name` in an answer; None when the answer is truncated (ask again over TCP)."""
    if len(msg) < 12:
        raise DNSError("short answer")
    rid, flags, qd, an, _, _ = struct.unpack(">HHHHHH", msg[:12])
    if rid != qid or not flags & 0x8000:
        raise DNSError("answer does not match the query")
    if flags & 0x0200:
        return None
    rcode = flags & 0x000F
    if rcode == 3:                                   # NXDOMAIN
        return []
    if rcode:
        raise DNSError(f"DNS server error (rcode {rcode})")
    i, want = 12, name.rstrip(".").lower()
    for _ in range(qd):
        q, i = _name(msg, i)
        if q != want or msg[i:i + 4] != struct.pack(">HH", TXT, 1):
            raise DNSError("answer is for another question")
        i += 4
    names, out = {want}, []
    for _ in range(an):
        owner, i = _name(msg, i)
        if i + 10 > len(msg):
            raise DNSError("truncated record")
        rtype, _, _, rdlen = struct.unpack(">HHIH", msg[i:i + 10])
        i += 10
        rdata = msg[i:i + rdlen]
        if owner in names and rtype == CNAME:
            names.add(_name(msg, i)[0])
        elif owner in names and rtype == TXT:
            parts, j = [], 0
            while j < len(rdata):
                n = rdata[j]
                parts.append(rdata[j + 1:j + 1 + n].decode("utf-8", "replace"))
                j += 1 + n
            out.append("".join(parts))
        i += rdlen
    return out


class StdlibResolver(Resolver):
    def txt(self, name: str) -> list[str]:
        servers = _servers()
        if not servers:
            raise DNSError("no DNS server configured (SAI_PLATFORM_DNS_SERVERS or /etc/resolv.conf)")
        last: Exception | None = None
        for host, port in servers:
            for _ in range(2):
                try:
                    return self._ask(host, port, name)
                except (OSError, DNSError) as e:
                    last = e
        raise DNSError(f"no DNS answer for {name}: {last}")

    def _ask(self, host: str, port: int, name: str) -> list[str]:
        qid = secrets.randbelow(1 << 16)
        q = _query(name, qid)
        fam = socket.AF_INET6 if ":" in host else socket.AF_INET
        with socket.socket(fam, socket.SOCK_DGRAM) as s:
            s.settimeout(TIMEOUT_S)
            s.connect((host, port))                  # only answers from the server we asked are read
            s.send(q)
            deadline = time.monotonic() + TIMEOUT_S
            while True:
                if time.monotonic() > deadline:
                    raise DNSError("timed out")
                msg = s.recv(4096)
                try:
                    r = parse(msg, qid, name)
                    break
                except DNSError:
                    continue                         # a stray or forged datagram: keep waiting for ours
        if r is not None:
            return r
        with socket.create_connection((host, port), timeout=TIMEOUT_S) as t:      # truncated: TCP
            t.sendall(struct.pack(">H", len(q)) + q)
            ln = struct.unpack(">H", _recv(t, 2))[0]
            r = parse(_recv(t, ln), qid, name)
        if r is None:
            raise DNSError("truncated answer over TCP")
        return r


def _recv(s, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise DNSError("connection closed")
        buf += chunk
    return buf


class DnspythonResolver(Resolver):
    def txt(self, name: str) -> list[str]:
        import dns.exception
        import dns.resolver
        try:
            ans = dns.resolver.resolve(name, "TXT", lifetime=TIMEOUT_S * 2)
        except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer):
            return []
        except dns.exception.DNSException as e:
            raise DNSError(str(e)) from None
        return [b"".join(r.strings).decode("utf-8", "replace") for r in ans]


_override: Resolver | None = None


def set_resolver(r: Resolver | None):
    """Tests (and embedders) put their own resolver in place; None restores the default."""
    global _override
    _override = r


def resolver() -> Resolver:
    if _override is not None:
        return _override
    if config.DNS_SERVERS:                          # explicit servers: the stub resolver asks exactly those
        return StdlibResolver()
    import importlib.util
    try:
        have = importlib.util.find_spec("dns.resolver") is not None
    except (ImportError, ValueError):
        have = False
    return DnspythonResolver() if have else StdlibResolver()
