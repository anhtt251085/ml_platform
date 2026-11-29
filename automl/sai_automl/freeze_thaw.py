# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Freeze-thaw scheduling (roadmap X3; after Swersky et al., 2014, with a simple parametric curve model).

Deep configurations are first trained for a few epochs on fold 0 (a *probe*), their full training state saved
("frozen"). The validation-loss curve of each probe is extrapolated to the full epoch budget with a saturating
power law  loss(e) = a + b * e^(-c)  (least squares over a grid of c); the probes with the best *predicted*
final loss are resumed ("thawed") from their saved state and then evaluated on every fold. Promotion keeps
about 1/eta of the probes. Classical candidates are unaffected."""

from __future__ import annotations

import numpy as np


def extrapolate(curve: list, epochs: int) -> float | None:
    y = np.asarray([v for v in curve or [] if v is not None and np.isfinite(v)], np.float64)
    if len(y) == 0:
        return None
    if len(y) < 3:
        return float(y.min())
    e = np.arange(1, len(y) + 1, dtype=np.float64)
    best = None
    for c in np.linspace(0.1, 2.0, 20):
        A = np.stack([np.ones_like(e), e ** (-c)], 1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = float(((A @ coef - y) ** 2).sum())
        if best is None or r < best[0]:
            best = (r, coef, c)
    _, (a, b), c = best
    pred = a + b * epochs ** (-c)
    # never predict better than a plausible floor: the extrapolation cannot beat the best seen by more than 50%
    return float(max(pred, y.min() * 0.5 if y.min() > 0 else y.min() - abs(y.min()) * 0.5))


def promote(probes: list, thawed: set, eta: int, epochs: int, force_min: int = 0) -> list:
    """probes: [(trial_id, curve)]. Returns the trial ids to thaw now, best predicted first."""
    want = max(len(probes) // eta, force_min) - len(thawed)
    if want <= 0:
        return []
    scored = [(extrapolate(c, epochs), tid) for tid, c in probes if tid not in thawed]
    scored = sorted([s for s in scored if s[0] is not None])
    return [tid for _, tid in scored[:want]]
