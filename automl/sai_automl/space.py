# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Typed, conditional, versioned search spaces (spec section 7).

A space is a list of parameters: categorical, int, float (optionally log), ordinal; a parameter may apply only when
another has a given value (`when`), and a space may declare forbidden combinations. The same space is sampled
randomly or suggested by a TPE trial (Optuna's define-by-run API); impossible configurations are rejected before
any training starts."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Param:
    name: str
    kind: str                         # categorical | int | float | ordinal
    choices: list | None = None
    low: float | None = None
    high: float | None = None
    log: bool = False
    when: dict = field(default_factory=dict)    # {other_param: value or [values]}
    default: object = None

    def __post_init__(self):
        """Reject a parameter no sampler can draw from (custom models declare spaces in study configs)."""
        n = self.name
        if self.kind not in ("categorical", "ordinal", "int", "float"):
            raise ValueError(f"space parameter {n}: kind must be categorical, ordinal, int or float")
        if self.kind in ("categorical", "ordinal"):
            if not isinstance(self.choices, (list, tuple)) or not self.choices:
                raise ValueError(f"space parameter {n}: a non-empty list of choices")
            return
        for b in (self.low, self.high):
            if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b):
                raise ValueError(f"space parameter {n}: low and high must be finite numbers")
        if self.low > self.high:
            raise ValueError(f"space parameter {n}: low {self.low} > high {self.high}")
        if self.log and self.low <= 0:
            raise ValueError(f"space parameter {n}: a log scale needs low > 0")
        if not isinstance(self.when, dict):
            raise ValueError(f"space parameter {n}: when must be a mapping")


@dataclass
class Space:
    params: list[Param]
    forbidden: list[dict] = field(default_factory=list)     # each: {param: value, ...} all equal -> forbidden
    version: str = "1"

    def active(self, p: Param, cfg: dict, ctx: dict | None = None) -> bool:
        """`when` may name another parameter or a context key (`family`: classification / regression)."""
        for k, v in p.when.items():
            vals = v if isinstance(v, list) else [v]
            if {**(ctx or {}), **cfg}.get(k) not in vals:
                return False
        return True

    def valid(self, cfg: dict) -> str | None:
        for f in self.forbidden:
            if all(cfg.get(k) == v for k, v in f.items()):
                return f"forbidden combination {f}"
        return None

    def allows(self, p: Param, v) -> bool:
        if p.kind in ("categorical", "ordinal"):
            try:
                return v in p.choices
            except TypeError:
                return False
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False
        if p.kind == "int" and float(v) != int(v):
            return False
        return p.low <= v <= p.high

    def defaults(self, ctx: dict | None = None, prefer: dict | None = None) -> dict:
        """The default configuration; `prefer`: values to use instead where the space allows them (a pinned or
        absent choice keeps the default), conditional parameters resolved against them."""
        cfg = {}
        for p in self.params:
            if self.active(p, cfg, ctx):
                if prefer and p.name in prefer and self.allows(p, prefer[p.name]):
                    cfg[p.name] = prefer[p.name]
                    continue
                cfg[p.name] =p.default if p.default is not None else (
                    p.choices[0] if p.choices else (p.low if p.kind == "int" else
                                                    math.sqrt(p.low * p.high) if p.log else (p.low + p.high) / 2))
        return cfg

    def sample(self, rng: np.random.Generator, tries: int = 50, ctx: dict | None = None) -> dict:
        for _ in range(tries):
            cfg = {}
            for p in self.params:
                if not self.active(p, cfg, ctx):
                    continue
                cfg[p.name] = _draw(p, rng)
            if not self.valid(cfg):
                return cfg
        raise ValueError("could not sample a valid configuration (check forbidden combinations)")

    def mutate(self, cfg: dict, rng: np.random.Generator, ctx: dict | None = None, tries: int = 50) -> dict:
        """One mutation for regularized evolution (roadmap L1): re-draw one active parameter (a categorical /
        ordinal choice, or a step of about a quarter of the (log) range for numbers); parameters that become
        active are drawn fresh, ones that become inactive are dropped."""
        for _ in range(tries):
            act = [p for p in self.params if self.active(p, cfg, ctx)]
            if not act:
                return dict(cfg)
            p = act[int(rng.integers(len(act)))]
            new = dict(cfg)
            if p.kind in ("categorical", "ordinal"):
                others = [c for c in p.choices if c != cfg.get(p.name)] or p.choices
                if p.kind == "ordinal" and cfg.get(p.name) in p.choices:
                    i = p.choices.index(cfg[p.name])
                    others = [p.choices[j] for j in (i - 1, i + 1) if 0 <= j < len(p.choices)]
                new[p.name] = others[int(rng.integers(len(others)))]
            else:
                lo, hi = (math.log(p.low), math.log(p.high)) if p.log else (p.low, p.high)
                x = cfg.get(p.name, p.default if p.default is not None else p.low)
                x = math.log(x) if p.log else x
                x = min(hi, max(lo, x + rng.normal(0, (hi - lo) / 4)))
                x = math.exp(x) if p.log else x
                new[p.name] = int(round(x)) if p.kind == "int" else float(x)
            out = {}
            for q in self.params:                     # re-resolve conditional parameters in declaration order
                if not self.active(q, out, ctx):
                    continue
                if q.name in new:
                    out[q.name] = new[q.name]
                else:
                    out[q.name] = _draw(q, rng)               # a newly active parameter is drawn at random
            if out != cfg and not self.valid(out):
                return out
        return dict(cfg)

    def suggest(self, trial, prefix: str, ctx: dict | None = None) -> dict:
        """Optuna define-by-run suggestion; parameter names are prefixed by the candidate id (conditional
        branches per candidate)."""
        cfg = {}
        for p in self.params:
            if not self.active(p, cfg, ctx):
                continue
            n = f"{prefix}.{p.name}"
            if p.kind in ("categorical", "ordinal"):
                cfg[p.name] = trial.suggest_categorical(n, p.choices)
            elif p.kind == "int":
                cfg[p.name] = trial.suggest_int(n, int(p.low), int(p.high), log=p.log)
            else:
                cfg[p.name] = trial.suggest_float(n, p.low, p.high, log=p.log)
        return cfg

    def digest(self) -> str:
        body = json.dumps({"params": [asdict(p) for p in self.params], "forbidden": self.forbidden,
                           "version": self.version}, sort_keys=True, default=str)
        return hashlib.sha256(body.encode()).hexdigest()[:16]

    def to_json(self) -> dict:
        return {"version": self.version, "digest": self.digest(), "params": [asdict(p) for p in self.params],
                "forbidden": self.forbidden}


def _draw(p: Param, rng: np.random.Generator):
    if p.kind in ("categorical", "ordinal"):
        return p.choices[int(rng.integers(len(p.choices)))]
    if p.kind == "int":
        if p.log:
            return int(round(math.exp(rng.uniform(math.log(p.low), math.log(p.high)))))
        return int(rng.integers(int(p.low), int(p.high) + 1))
    return float(math.exp(rng.uniform(math.log(p.low), math.log(p.high))) if p.log else rng.uniform(p.low, p.high))


def C(name, choices, default=None, when=None):
    return Param(name, "categorical", list(choices), default=default, when=when or {})


def I(name, lo, hi, log=False, default=None, when=None):
    return Param(name, "int", low=lo, high=hi, log=log, default=default, when=when or {})


def F(name, lo, hi, log=False, default=None, when=None):
    return Param(name, "float", low=lo, high=hi, log=log, default=default, when=when or {})
