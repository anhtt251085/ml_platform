# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Deployment profilers (spec section 12): optional, decoupled hardware-aware evaluation.

    evaluate(candidate_id, config, input_spec, targets) -> {target: resource_report}

A resource_report holds ram_bytes / flash_bytes / latency_ms / params with an `evidence` per number
(static_estimate | compiled_artifact | board_measurement | unknown), or {"status": "unsupported", "reason"}.
The engine never assumes a number it was not given: a missing measurement is "unknown" and fails a hard
constraint. Profilers are registered by the host (the SAI Platform registers "sai"); the engine works without any."""

from __future__ import annotations

from typing import Protocol

_REGISTRY: dict = {}


class DeploymentProfiler(Protocol):
    """Required: evaluate(). Optional: supports(candidate_id, input_spec) -> bool (which candidates this deployment
    path can take, used by deployable_only) and combine(list_of_reports) -> report (resources of an ensemble)."""
    name: str

    def evaluate(self, candidate_id: str, config: dict, input_spec: dict, targets: list[str]) -> dict: ...


def register(name: str, profiler) -> None:
    _REGISTRY[name] = profiler


def get(name: str | None):
    if not name:
        return None
    if name not in _REGISTRY:
        raise KeyError(f"deployment profiler {name!r} is not registered in this process")
    return _REGISTRY[name]


def registered() -> list[str]:
    return sorted(_REGISTRY)


class ParamCountProfiler:
    """A trivial built-in profiler: parameter count only (static estimate). Useful for max_params constraints
    without any compiler."""
    name = "params"

    def evaluate(self, candidate_id, config, input_spec, targets):
        return {t: {"params": input_spec.get("params"), "evidence": {"params": "static_estimate"}} for t in targets or ["any"]}


register("params", ParamCountProfiler())


class HostProfiler:
    """Target-agnostic profiler for servers, gateways and edge CPUs: builds the candidate's network with random
    weights and reports parameters, float32 / int8 weight bytes and the measured median forward latency of one
    example on this host (evidence "host_measurement"). Deep candidates only; others report unsupported."""
    name = "host"

    def supports(self, candidate_id, input_spec):
        from . import registry
        try:
            return registry.get(candidate_id).adapter in ("deep", "anomaly_ae")
        except KeyError:
            return False

    def evaluate(self, candidate_id, config, input_spec, targets):
        import time

        import numpy as np
        if not self.supports(candidate_id, input_spec):
            return {t: {"status": "unsupported", "reason": "host profiler measures deep models"} for t in targets or ["host"]}
        import torch
        from . import registry
        c = registry.get(candidate_id)
        C, T = int(input_spec.get("channels") or 1), int(input_spec.get("window") or 1)
        if input_spec.get("height"):
            T = [int(input_spec["height"]), int(input_spec["width"])]
        if c.adapter == "anomaly_ae":
            from .adapters.anomaly import build_ae
            net = build_ae(C, T, config)
        else:
            from .adapters.deep import build_net
            net = build_net(c.family, C, T, int(input_spec.get("n_out") or 1), config, True)
        net.eval()
        x = torch.zeros(1, C, *(T if isinstance(T, list) else [T]))
        times = []
        with torch.no_grad():
            for i in range(12):
                t0 = time.perf_counter()
                net(x)
                if i >= 2:
                    times.append((time.perf_counter() - t0) * 1000)
        n = int(sum(p.numel() for p in net.parameters()))
        rep = {"params": n, "weights_float32_bytes": 4 * n, "weights_int8_bytes": n, "latency_ms": float(np.median(times)),
               "ram_bytes": None, "flash_bytes": None,
               "evidence": {"params": "static_exact", "latency_ms": "host_measurement", "ram_bytes": "unknown"}}
        return {t: dict(rep) for t in (targets or ["host"])}

    def combine(self, reports):
        out = {"params": sum(r.get("params") or 0 for r in reports),
               "latency_ms": sum(r.get("latency_ms") or 0 for r in reports), "ram_bytes": None, "flash_bytes": None,
               "evidence": {"latency_ms": "sum of members (sequential)"}}
        return out


register("host", HostProfiler())


class HTTPProfiler:
    """A profiler served elsewhere (roadmap L2: a search on the data owner's site asks the platform to profile).
    POSTs {candidate, config, input_spec, targets} as JSON with a bearer token; the answer is the report map.
    Only the architecture description travels: no data. Failures report every target as unknown."""

    def __init__(self, url: str, token: str | None = None, name: str = "remote", timeout: float = 300):
        self.url, self.token, self.name, self.timeout = url, token, name, timeout

    def evaluate(self, candidate_id, config, input_spec, targets):
        import json
        import urllib.request
        spec = dict(input_spec or {})
        if "features" in spec:                                  # no column names: anonymous placeholders
            spec["features"] = [f"f{i}" for i in range(len(spec["features"]))]
        body = json.dumps({"candidate": candidate_id, "config": config, "input_spec": spec,
                           "targets": targets}, default=str).encode()
        req = urllib.request.Request(self.url, data=body, method="POST", headers={
            "Content-Type": "application/json", **({"Authorization": f"Bearer {self.token}"} if self.token else {})})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except Exception as e:              # noqa: BLE001 - unknown never passes a hard limit
            return {t: {"status": "unknown", "reason": f"remote profiler: {type(e).__name__}: {e}"[:200]}
                    for t in (targets or ["remote"])}

    def combine(self, reports):
        out = {"evidence": {}}
        for k, f in (("ram_bytes", sum), ("flash_bytes", sum), ("latency_ms", sum), ("params", sum)):
            v = [r.get(k) for r in reports]
            out[k] = None if any(x is None for x in v) else f(v)
        out["evidence"] = {"ram_bytes": "upper bound: sum of members", "flash_bytes": "sum of members"}
        return out
