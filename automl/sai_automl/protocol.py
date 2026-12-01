# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Split planner and leakage policy (spec section 6).

A split is planned over *units*: rows for IID tabular data, groups (machines, engines, recordings) whenever
groups exist, and always entities for sequences, so windows are cut only after the split and never straddle
partitions. The plan is a frozen test partition plus inner development folds, deterministic for a seed, with a
content hash recorded in the study.

Plans that would leak are refused (fail closed):
  * groups declared but the split ignores them;
  * a group (or a duplicated feature row) on both sides of the test boundary or of a fold;
  * time-based plans whose validation data is not strictly later than its training data (plus embargo);
  * too few units for the requested scheme.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from .data import Dataset


class SplitError(ValueError):
    pass


@dataclass
class SplitPlan:
    unit: str                                   # rows | groups | entities | windows
    test_rows: np.ndarray                       # indices of test examples (rows / windows / long-format rows)
    dev_rows: np.ndarray                        # indices of development examples
    folds: list                                 # [(train_rows, valid_rows)] inside dev_rows
    scheme: str
    test_scheme: str
    test_units: list
    time_cut: float | None = None
    embargo: float = 0.0
    notes: list | None = None

    def to_manifest(self) -> dict:
        def h(a):
            return hashlib.sha256(np.asarray(a, np.int64).tobytes()).hexdigest()[:16]
        body = {"unit": self.unit, "scheme": self.scheme, "test_scheme": self.test_scheme,
                "test_units": sorted(map(str, self.test_units))[:5000], "n_test": int(len(self.test_rows)),
                "n_dev": int(len(self.dev_rows)), "time_cut": self.time_cut, "embargo": self.embargo,
                "test_rows_hash": h(self.test_rows), "dev_rows_hash": h(self.dev_rows),
                "folds": [{"n_train": int(len(a)), "n_valid": int(len(b)), "train_hash": h(a), "valid_hash": h(b)}
                          for a, b in self.folds],
                "notes": self.notes or []}
        body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        return body


def _units(ds: Dataset) -> tuple[str, np.ndarray]:
    if ds.kind == "sequence_long":
        if ds.entity is None:
            raise SplitError("sequence data needs an entity column; windows must be built after the split")
        return "entities", ds.entity.astype(str).astype(object)
    if ds.entity is not None:
        return "groups", ds.entity.astype(str).astype(object)
    return ("windows" if ds.kind == "sequence_windows" else "rows"), np.arange(ds.n).astype(str).astype(object)


def _unit_labels(ds: Dataset, units: np.ndarray, uniq: list) -> list:
    """Majority class per unit (for stratification), or a constant for regression."""
    if not ds.labelled:
        return [0] * len(uniq)
    from collections import Counter
    idx = {u: i for i, u in enumerate(uniq)}
    per = [Counter() for _ in uniq]
    for u, y in zip(units, ds.target):
        if u in idx:
            per[idx[u]][int(y)] += 1
    return [c.most_common(1)[0][0] for c in per]


def _chunks(uniq: list, keys: list, k: int, rng: np.random.Generator) -> list:
    """Assign units round-robin within each stratum after a seeded shuffle (deterministic, stratified)."""
    out = [[] for _ in range(k)]
    by: dict = {}
    for u, key in zip(uniq, keys):
        by.setdefault(key, []).append(u)
    offset = 0
    for key in sorted(by):
        members = sorted(by[key])
        rng.shuffle(members)
        for i, u in enumerate(members):
            out[(i + offset) % k].append(u)
        offset += len(members)
    return out


def _fraction_units(uniq: list, keys: list, frac: float, rng: np.random.Generator) -> list:
    """The first `frac` of the units in a stratified order: within each stratum a seeded shuffle, each unit keyed by
    its cumulative position (i + 0.5) / n_stratum, then all units by that key. Taking the first round(frac * n) gives
    the requested fraction (0.3 -> ~30 %) with every stratum represented in proportion."""
    by: dict = {}
    for u, key in zip(uniq, keys):
        by.setdefault(key, []).append(u)
    order = []
    for si, key in enumerate(sorted(by)):
        members = sorted(by[key])
        rng.shuffle(members)
        order += [((i + 0.5) / len(members), si, u) for i, u in enumerate(members)]
    order.sort(key=lambda z: (z[0], z[1]))
    n = min(max(1, int(round(frac * len(uniq)))), len(uniq) - 2)
    return [u for _, _, u in order[:n]]


def plan(ds: Dataset, protocol: dict, manifest_rows: dict | None = None) -> SplitPlan:
    rng = np.random.default_rng(int(protocol["seeds"][0]))
    unit, units = _units(ds)
    uniq = sorted(set(units.tolist()))
    notes = []
    scheme, test_scheme = protocol["split"], protocol["test"]
    grouped = unit in ("groups", "entities")
    if grouped and scheme in ("kfold", "stratified_kfold"):
        raise SplitError(f"the data has {unit}; a {scheme} split would put one group's examples on both sides "
                         "(use group_kfold or leave_group_out)")
    if not grouped and scheme in ("group_kfold", "leave_group_out"):
        raise SplitError(f"{scheme} needs groups (data.entity)")
    if not grouped and test_scheme == "group_holdout":
        test_scheme = "holdout"
        notes.append("no groups: the test partition is a holdout of rows")
    t = ds.time
    if test_scheme == "later_interval" and t is None:
        raise SplitError("test: later_interval needs data.time")
    if scheme == "rolling_origin" and t is None:
        raise SplitError("rolling_origin needs data.time")
    emb = float(protocol.get("embargo") or 0)

    # ---- frozen test partition ----------------------------------------------------------------------------
    time_cut = None
    if test_scheme == "manifest":
        if not manifest_rows:
            raise SplitError("split manifest is empty")
        missing = [u for u in uniq if str(u) not in manifest_rows]
        if missing:
            raise SplitError(f"the split manifest does not place {len(missing)} unit(s), e.g. {missing[:3]}")
        test_units = [u for u in uniq if manifest_rows[str(u)] == "test"]
        test_mask = np.isin(units, test_units)
        dev_mask = ~test_mask
    elif test_scheme == "later_interval":
        time_cut = float(np.quantile(t, 1 - protocol["test_fraction"]))
        test_mask = t >= time_cut
        dev_mask = t < time_cut - emb
        test_units = sorted(set(units[test_mask].tolist()))
        notes.append(f"test = time >= {time_cut:g}; development = time < {time_cut - emb:g} (embargo {emb:g})")
    else:
        if len(uniq) < 3:
            raise SplitError(f"only {len(uniq)} {unit}: no meaningful test partition is possible")
        frac = float(protocol["test_fraction"])
        k_test = max(2, int(round(1 / frac)))
        if abs(1.0 / k_test - frac) < 1e-9:       # 1 / fraction is whole (0.2, 0.25, 0.5): one of k stratified chunks
            test_units = _chunks(uniq, _unit_labels(ds, units, uniq), k_test, rng)[0]
        else:                                    # e.g. 0.3 or 0.4: by cumulative unit fraction, not 1 / round(1 / f)
            test_units = _fraction_units(uniq, _unit_labels(ds, units, uniq), frac, rng)
        test_mask = np.isin(units, test_units)
        dev_mask = ~test_mask
    dev_rows, test_rows = np.flatnonzero(dev_mask), np.flatnonzero(test_mask)
    dev_units = sorted(set(units[dev_mask].tolist()))

    # ---- inner development folds ----------------------------------------------------------------------------
    k = int(protocol["inner_folds"])
    if scheme == "auto":
        if t is not None and (test_scheme == "later_interval" or (not grouped and protocol.get("causal"))):
            scheme = "rolling_origin"
        elif grouped:
            scheme = "group_kfold" if len(dev_units) >= 2 * k else "leave_group_out"
        else:
            scheme = "stratified_kfold" if ds.labelled else "kfold"
    folds = []
    if scheme == "rolling_origin":
        td = t[dev_rows]
        edges = np.quantile(td, np.linspace(0.4, 1.0, k + 1))
        for i in range(k):
            tr = dev_rows[td < edges[i] - emb]
            hi = (td < edges[i + 1]) if i < k - 1 else np.ones_like(td, bool)
            va = dev_rows[(td >= edges[i]) & hi]
            if len(tr) and len(va):
                folds.append((tr, va))
        if len(folds) < 2:
            raise SplitError("too few distinct times for rolling-origin folds")
    elif scheme in ("group_kfold", "kfold", "stratified_kfold"):
        if len(dev_units) < k:
            raise SplitError(f"{len(dev_units)} development {unit} for {k} folds")
        keys = _unit_labels(ds, units, dev_units) if scheme != "kfold" else [0] * len(dev_units)
        ch = _chunks(dev_units, keys, k, rng)
        du = units[dev_rows]
        for i in range(k):
            folds.append((dev_rows[~np.isin(du, ch[i])], dev_rows[np.isin(du, ch[i])]))
    elif scheme == "leave_group_out":
        if len(dev_units) < 2:
            raise SplitError(f"{len(dev_units)} development group(s): leave-group-out needs at least 2")
        du = units[dev_rows]
        for g in dev_units[:20]:
            folds.append((dev_rows[du != g], dev_rows[du == g]))
        if len(dev_units) > 20:
            notes.append(f"leave-group-out limited to 20 of {len(dev_units)} groups")
    sp = SplitPlan(unit, test_rows, dev_rows, folds, scheme, test_scheme, test_units, time_cut, emb, notes)
    check(ds, sp)
    return sp


def check(ds: Dataset, sp: SplitPlan):
    """Leakage checks on a plan; raises SplitError (gate A0: injected leakage must fail here)."""
    if not len(sp.test_rows):
        raise SplitError("the test partition is empty")
    if np.intersect1d(sp.test_rows, sp.dev_rows).size:
        raise SplitError("rows are both development and test")
    g = ds.entity
    if g is not None and sp.time_cut is None:
        ov = set(g[sp.test_rows].tolist()) & set(g[sp.dev_rows].tolist())
        if ov:
            raise SplitError(f"group(s) {sorted(ov)[:3]} are in both development and test data")
    if sp.time_cut is not None and ds.time[sp.dev_rows].max() >= sp.time_cut:
        raise SplitError("development data reaches into the test interval")
    for i, (a, b) in enumerate(sp.folds):
        if not len(a) or not len(b):
            raise SplitError(f"fold {i} has an empty side")
        if np.intersect1d(a, b).size:
            raise SplitError(f"fold {i}: rows on both sides")
        if not np.isin(a, sp.dev_rows).all() or not np.isin(b, sp.dev_rows).all():
            raise SplitError(f"fold {i} uses rows outside the development partition")
        if sp.scheme == "rolling_origin":
            if ds.time[b].min() <= ds.time[a].max():
                raise SplitError(f"fold {i}: validation data is not later than its training data")
        elif g is not None:
            ov = set(g[a].tolist()) & set(g[b].tolist())
            if ov:
                raise SplitError(f"fold {i}: group(s) {sorted(ov)[:3]} on both sides")
    if ds.kind == "tabular" and ds.features:
        cols = [ds.columns[f] for f in ds.features]
        dev = {tuple(c[i] for c in cols) for i in sp.dev_rows}
        shared = sum(1 for i in sp.test_rows if tuple(c[i] for c in cols) in dev)
        if shared > max(1, 0.01 * len(sp.test_rows)):
            raise SplitError(f"{shared} test rows duplicate development rows (feature-identical): deduplicate or "
                             "group them")


def load_manifest_file(path: str) -> dict:
    """CSV with columns unit,partition (partition: dev | test)."""
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"unit", "partition"} <= set(rows[0]):
        raise SplitError("split manifest: CSV with columns unit,partition")
    bad = [r for r in rows if r["partition"] not in ("dev", "test")]
    if bad:
        raise SplitError("split manifest partition must be dev or test")
    return {r["unit"]: r["partition"] for r in rows}
