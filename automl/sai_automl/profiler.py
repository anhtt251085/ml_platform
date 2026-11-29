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
