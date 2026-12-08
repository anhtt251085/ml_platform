# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Test helper: keep the in-process lab agents away from runs a test writes.

The first app startup of a test process starts an in-process lab (backend/web.py: the EmulatedAgent when QEMU and
the toolchains exist, else the SimulatedAgent). It lives for the whole process, across test modules, and claims any
'queued' run of a target it serves (cortex-m7, md6605) within a second of polling. A run a test inserts by hand has
no build, so the emulated lab fails it within milliseconds of claiming it: a test that expects its run to stay open
(or to be claimed by its own agent) races that poll unless the lab's boards are out of service meanwhile."""

from __future__ import annotations

from contextlib import contextmanager

from backend import boards, db


@contextmanager
def quiet_labs():
    """Take the in-process labs' boards out of service ('maintenance': claim() hands them nothing) for the block,
    then put them back as they were (a board left busy by a claim that was given back becomes idle)."""
    agents = (boards.SimulatedAgent.AGENT, boards.EmulatedAgent.AGENT)
    with db.conn() as c:
        before = [(r[0], r[1]) for r in c.execute("SELECT id, status FROM boards WHERE agent_id IN (?,?)", agents)]
        c.execute("UPDATE boards SET status='maintenance' WHERE agent_id IN (?,?)", agents)
    try:
        yield
    finally:
        with db.conn() as c:
            for bid, st in before:
                c.execute("UPDATE boards SET status=? WHERE id=?", (st if st != "busy" else "idle", bid))
