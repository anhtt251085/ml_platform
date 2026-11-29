# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Adapter protocols (spec section 3) and shared helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np


class ModelAdapter(Protocol):
    def fit(self, train, valid, config: dict, budget: dict, callbacks) -> dict: ...

    def predict(self, X, *, output_kind: str) -> np.ndarray: ...

    def save(self, path: Path) -> dict: ...

    def load(self, path: Path) -> None: ...


class SearchBackend(Protocol):
    def ask(self, study_state) -> dict: ...

    def tell(self, trial_id, result) -> None: ...


class Executor(Protocol):
    def submit(self, trial_spec) -> dict: ...

    def cancel(self, trial_id) -> None: ...

    def recover(self, study_id) -> list: ...


class Unsupported(RuntimeError):
    """A capability the adapter does not have (rejected explicitly, never silently replaced)."""


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_meta(path: Path, meta: dict):
    (Path(path) / "adapter.json").write_text(json.dumps(meta, indent=1, default=str))


def read_meta(path: Path) -> dict:
    return json.loads((Path(path) / "adapter.json").read_text())


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
