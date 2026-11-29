# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Datasets (spec section 5): loading, schema, content manifest and quality checks.

Kinds
  tabular            one row per example: features (numeric / categorical), target, optional group, time, weight
  sequence_long      one row per time step: entity (machine, engine, recording), optional run, time, channel
                     columns, target per step; windows are built only after the split, inside each entity
  sequence_windows   windows already cut (e.g. a SAI Platform dataset: X [N, C, T], y, groups); a group per window
                     is required for a safe split because overlapping windows of one recording are not independent

Sources: CSV, NumPy .npz, Parquet (pyarrow), HDF5 (h5py), or an in-memory handle from the host application.
Every dataset gets a manifest: content hash, schema, row / entity counts and quality findings. A finding with
severity "error" blocks the study (fail closed); "warning" is reported."""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1


class DataError(ValueError):
    pass


@dataclass
class Dataset:
    kind: str
    task: str
    features: list[str]
    target: np.ndarray                       # per row (tabular / long) or per window
    columns: dict[str, np.ndarray] = field(default_factory=dict)
    categorical: list[str] = field(default_factory=list)
    entity: np.ndarray | None = None
    run: np.ndarray | None = None
    time: np.ndarray | None = None
    weight: np.ndarray | None = None
    windows: np.ndarray | None = None        # sequence_windows: [N, C, T] float32
    classes: list[str] = field(default_factory=list)
    manifest: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.target)

    @property
    def classification(self) -> bool:
        return self.task.endswith("classification")

    @property
    def anomaly(self) -> bool:
        return self.task == "anomaly_detection"

    @property
    def labelled(self) -> bool:
        """Integer labels (classification, or anomaly with 0 = normal, 1 = anomaly)."""
        return self.classification or self.anomaly

    def numeric_matrix(self, idx: np.ndarray | None = None) -> np.ndarray:
        cols = [c for c in self.features if c not in self.categorical]
        idx = np.arange(self.n) if idx is None else idx
        return np.stack([self.columns[c][idx].astype(np.float64) for c in cols], 1) if cols else np.zeros((len(idx), 0))


# ---- loading ---------------------------------------------------------------------------------------------------
def _read_csv(path: Path) -> dict[str, np.ndarray]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2:
        raise DataError(f"{path.name}: no data rows")
    header = [h.strip() for h in rows[0]]
    if len(set(header)) != len(header):
        raise DataError(f"{path.name}: duplicate column names")
    body = [r for r in rows[1:] if r]
    cols = {}
    for j, h in enumerate(header):
        vals = [r[j].strip() if j < len(r) else "" for r in body]
        cols[h] = _typed(vals)
    return cols


def _typed(vals: list[str]) -> np.ndarray:
    out = np.empty(len(vals), np.float64)
    for i, v in enumerate(vals):
        if v == "" or v.lower() in ("nan", "na", "null", "none"):
            out[i] = np.nan
            continue
        try:
            out[i] = float(v)
        except ValueError:
            return np.array(vals, dtype=object)
    return out


def _read_parquet(path: Path) -> dict[str, np.ndarray]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise DataError("Parquet needs pyarrow (pip install sai-automl[io])") from None
    t = pq.read_table(path)
    return {n: np.asarray(t.column(n).to_numpy(zero_copy_only=False)) for n in t.column_names}


def _read_hdf5(path: Path) -> dict[str, np.ndarray]:
    try:
        import h5py
    except ImportError:
        raise DataError("HDF5 needs h5py (pip install sai-automl[io])") from None
    out = {}
    with h5py.File(path, "r") as f:
        for k, v in f.items():
            if hasattr(v, "shape") and len(v.shape) == 1:
                a = v[()]
                out[k] = a.astype(object) if a.dtype.kind in "SO" else a
    if not out:
        raise DataError(f"{path.name}: no 1-D datasets (columns) at the file's top level")
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(cfg: dict, handle: dict | None = None) -> Dataset:
    """Build the Dataset a study config describes. `handle` (host application) is a dict with arrays:
    {"X": [N, C, T] or [N, F], "y": [N], "groups": [N] optional, "classes": [...], "feature_names": [...]}."""
    task, d = cfg["task"], cfg["data"]
    if handle is not None and "columns" in handle:          # a data frame / column dict from the Python API
        cols = {str(k): _as_column(v) for k, v in handle["columns"].items()}
        ds = _from_columns(task, cols, d)
        source = {"handle": handle.get("name", "columns"), "sha256": _hash_arrays(cols)}
        ds.manifest = manifest(ds, source)
        return ds
    if handle is not None:
        ds = _from_handle(task, handle)
        source = {"handle": handle.get("name", "in-memory"), "sha256": _hash_arrays(handle)}
    else:
        path = Path(d["path"])
        if not path.exists():
            raise DataError(f"{path} not found")
        suffix = path.suffix.lower()
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as z:
                ds = _from_handle(task, {k: z[k] for k in z.files})
        else:
            cols = {".csv": _read_csv, ".txt": _read_csv, ".parquet": _read_parquet, ".h5": _read_hdf5,
                    ".hdf5": _read_hdf5}.get(suffix)
            if not cols:
                raise DataError("supported files: .csv, .npz, .parquet, .h5 / .hdf5")
            ds = _from_columns(task, cols(path), d)
        source = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    ds.manifest = manifest(ds, source)
    return ds


def _as_column(v) -> np.ndarray:
    a = np.asarray(v)
    if a.dtype.kind in "biuf":
        return a.astype(np.float64)
    vals = [str(x) for x in a.tolist()]
    return _typed(vals)


def frame_to_columns(df) -> dict:
    """pandas DataFrame (or anything with .columns and [] access) -> {name: numpy array}."""
    if isinstance(df, dict):
        return {str(k): np.asarray(v) for k, v in df.items()}
    return {str(c): np.asarray(df[c]) for c in df.columns}


def _hash_arrays(h: dict) -> str:
    m = hashlib.sha256()
    for k in sorted(h):
        v = h[k]
        if isinstance(v, np.ndarray):
            m.update(k.encode())
            m.update(np.ascontiguousarray(v).tobytes() if v.dtype != object else "|".join(map(str, v)).encode())
    return m.hexdigest()


def _encode_target(task: str, y: np.ndarray, classes: list | None = None,
                   normal_label: str = "normal") -> tuple[np.ndarray, list[str]]:
    if task == "anomaly_detection":
        ys = np.array([str(v) for v in y], dtype=object)
        if any(v in ("", "nan") for v in ys):
            raise DataError("the target has missing values")
        normal = {str(normal_label), "0", "0.0", "ok", "healthy", "normal"}
        return np.array([0 if v in normal else 1 for v in ys], np.int64), ["normal", "anomaly"]
    if task.endswith("classification"):
        ys = np.array([str(v) for v in y], dtype=object)
        if any(v in ("", "nan") for v in ys):
            raise DataError("the target has missing values")
        cls = [str(c) for c in classes] if classes is not None and len(classes) else sorted(set(ys.tolist()))
        lut = {c: i for i, c in enumerate(cls)}
        try:
            return np.array([lut[v] for v in ys], np.int64), cls
        except KeyError as e:
            raise DataError(f"target value {e} is not one of the declared classes") from None
    yf = np.asarray(y, np.float64)
    if not np.isfinite(yf).all():
        raise DataError(f"{int((~np.isfinite(yf)).sum())} regression targets are missing or not finite")
    return yf, []


def _from_handle(task: str, h: dict) -> Dataset:
    X = np.asarray(h["X"], np.float32)
    y = h["y"]
    cls = list(h["classes"]) if "classes" in h else (list(h["labels"]) if "labels" in h else None)
    if (task.endswith("classification") or task == "anomaly_detection") and cls is not None \
            and np.asarray(y).dtype.kind in "iu":
        y = np.array([cls[int(v)] for v in y], dtype=object)
    yy, classes = _encode_target(task, np.asarray(y), cls)
    groups = np.array([str(g) for g in h["groups"]], dtype=object) if "groups" in h else None
    if X.ndim == 4 and X.shape[2] == 1:
        X = X[:, :, 0, :]
    if X.ndim == 4:                                    # frames / spectrograms [N, C, H, W]
        if task not in ("image_classification", "image_regression", "anomaly_detection"):
            raise DataError("2-D inputs [N, C, H, W] need task image_classification, image_regression or "
                            "anomaly_detection")
        names = [str(n) for n in h["feature_names"]] if "feature_names" in h else [f"ch{i}" for i in range(X.shape[1])]
        return Dataset("image", task, names, yy, windows=X, entity=groups, classes=classes)
    if X.ndim == 3:
        if not (task.startswith("sequence") or task == "anomaly_detection"):
            raise DataError("3-D windows need a sequence task")
        names = [str(n) for n in h["feature_names"]] if "feature_names" in h else [f"ch{i}" for i in range(X.shape[1])]
        return Dataset("sequence_windows", task, names, yy, windows=X, entity=groups, classes=classes)
    if X.ndim != 2:
        raise DataError("X must be [N, F] (tabular) or [N, C, T] (windows)")
    names = [str(n) for n in h["feature_names"]] if "feature_names" in h else [f"f{i}" for i in range(X.shape[1])]
    cols = {n: X[:, i].astype(np.float64) for i, n in enumerate(names)}
    return Dataset("tabular", task, names, yy, columns=cols, entity=groups, classes=classes)


def _from_columns(task: str, cols: dict[str, np.ndarray], d: dict) -> Dataset:
    tgt = d["target"]
    if tgt not in cols:
        raise DataError(f"target column {tgt!r} not found; columns: {', '.join(list(cols)[:20])}")
    reserved = {tgt} | {d.get(k) for k in ("entity", "run", "time", "weight") if d.get(k)}
    for k in reserved - {None}:
        if k not in cols:
            raise DataError(f"column {k!r} not found")
    feats = d.get("features") or [c for c in cols if c not in reserved]
    missing = [f for f in feats if f not in cols]
    if missing:
        raise DataError(f"feature columns not found: {missing}")
    cat = list(d.get("categorical") or [])
    for f in feats:
        if cols[f].dtype == object and f not in cat:
            cat.append(f)
    seq = task.startswith("sequence") or (task == "anomaly_detection" and bool(d.get("entity")) and bool(d.get("time"))
                                          and not d.get("tabular"))
    if seq and cat:
        raise DataError(f"sequence channels must be numeric; categorical columns {cat} belong in static covariates "
                        "(an ongoing feature)")
    y, classes = _encode_target(task, cols[tgt], None, d.get("normal_label", "normal"))
    if task == "forecasting":
        feats = list(d.get("past_covariates") or []) + list(d.get("future_covariates") or [])
        bad = [f for f in feats if f not in cols or cols[f].dtype == object]
        if bad:
            raise DataError(f"covariates must be numeric columns: {bad}")
        ent = cols[d["entity"]].astype(str).astype(object) if d.get("entity") else None
        tm = cols[d["time"]]
        if tm.dtype == object:
            raise DataError("the time column must be numeric (seconds, steps, epoch time)")
        return Dataset("series", task, feats, y, {f: cols[f] for f in feats}, [], ent, None, tm, None)
    ent = cols[d["entity"]].astype(str).astype(object) if d.get("entity") else None
    run = cols[d["run"]].astype(str).astype(object) if d.get("run") else None
    tm = cols[d["time"]] if d.get("time") else None
    if tm is not None and tm.dtype == object:
        raise DataError("the time column must be numeric (seconds, cycles, index)")
    w = cols[d["weight"]].astype(np.float64) if d.get("weight") else None
    return Dataset("sequence_long" if seq else "tabular", task, feats, y, {f: cols[f] for f in feats}, cat,
                   ent, run, tm, w, classes=classes)


# ---- manifest and quality --------------------------------------------------------------------------------------
def quality(ds: Dataset) -> list[dict]:
    out = []

    def add(check, severity, detail):
        out.append({"check": check, "severity": severity, "detail": detail})

    if ds.kind == "series":
        ent = ds.entity if ds.entity is not None else np.array(["s0"] * ds.n, dtype=object)
        for e in set(ent.tolist()):
            t = ds.time[ent == e]
            if len(np.unique(t)) != len(t):
                add("duplicate_timestamps", "error", f"series {e} has duplicate timestamps")
                break
            dt = np.diff(np.sort(t))
            if len(dt) and np.ptp(dt) > 1e-9 * max(1.0, float(np.abs(dt).max())):
                add("irregular_spacing", "warning", f"series {e} is not evenly spaced (models assume a fixed step)")
                break
        return out
    if ds.kind in ("sequence_windows", "image"):
        X = ds.windows
        if not np.isfinite(X).all():
            add("missing_values", "error", "windows contain NaN / inf: clean or impute before windowing")
        flat = X.reshape(len(X), -1)
        h = [hashlib.sha1(r.tobytes()).hexdigest() for r in flat]
        dup = len(h) - len(set(h))
        if dup:
            add("duplicates", "warning", f"{dup} duplicate windows")
        const = [ds.features[c] for c in range(X.shape[1]) if np.ptp(X[:, c]) == 0]
        if const:
            add("constant_channels", "warning", f"constant channels: {const}")
        if ds.entity is None:
            add("groups", "warning", "no group per window: overlapping windows of one recording may land in "
                                     "different splits; give groups for a grouped split")
    else:
        for f in ds.features:
            col = ds.columns[f]
            if col.dtype != object:
                miss = float(np.isnan(col).mean())
                if miss > 0:
                    add("missing_values", "warning" if miss < 0.5 else "error", f"{f}: {miss:.1%} missing")
                if np.nanmax(col) == np.nanmin(col) if np.isfinite(col).any() else True:
                    add("constant_features", "warning", f"{f} is constant")
            lowname = f.lower()
            nunique = len(set(col.tolist()))
            if (lowname in ("id", "index", "row", "row_id", "uuid") or lowname.endswith("_id")) and nunique > 0.9 * ds.n:
                add("identifier_feature", "error", f"{f} looks like a row identifier; drop it from the features")
            elif nunique == ds.n and ds.n > 20 and col.dtype == object:
                add("identifier_feature", "error", f"{f} is unique per row; an identifier cannot be a feature")
        if ds.kind == "tabular":
            keys = [tuple(ds.columns[f][i] for f in ds.features) for i in range(ds.n)]
            dup = ds.n - len(set(keys))
            if dup:
                add("duplicates", "warning", f"{dup} duplicate feature rows (leakage risk if split apart)")
        # a single feature that alone reproduces the target: a low-cardinality column mapping exactly onto the
        # labels, or a numeric column (almost) identical / perfectly correlated with a regression target
        for f in ds.features:
            col = ds.columns[f]
            pairs, ok = {}, True
            for a_, b_ in zip(col.tolist(), ds.target.tolist()):
                if pairs.setdefault(a_, b_) != b_:
                    ok = False
                    break
            proxy = ok and 1 < len(pairs) <= 0.5 * ds.n
            if not proxy and not ds.labelled and col.dtype != object:
                m = np.isfinite(col)
                if m.sum() > 10 and np.std(col[m]) > 0 and np.std(ds.target[m]) > 0:
                    proxy = abs(float(np.corrcoef(col[m], ds.target[m])[0, 1])) > 0.9999
            if proxy:
                add("target_proxy", "error" if ds.n >= 50 else "warning",
                    f"{f} determines the target exactly: a leaked label or proxy")
        if ds.entity is not None and ds.time is not None:
            bad = 0
            for e in set(ds.entity.tolist()):
                t = ds.time[ds.entity == e]
                if len(t) > 1 and np.any(np.diff(t) < 0):
                    bad += 1
            if bad:
                add("time_order", "warning", f"{bad} entities have rows out of time order (sorted before windowing)")
    if ds.anomaly and not (ds.target == 0).any():
        add("classes", "error", "no normal examples: an anomaly detector is fitted on normal data")
    if ds.classification:
        cnt = Counter(ds.target.tolist())
        lo, hi = min(cnt.values()), max(cnt.values())
        if len(cnt) < 2:
            add("classes", "error", "the target has a single class")
        elif hi > 10 * lo:
            add("class_imbalance", "warning", f"class imbalance {hi}:{lo}")
    if ds.entity is not None:
        ne = len(set(ds.entity.tolist()))
        if ne < 4:
            add("few_groups", "warning", f"only {ne} groups: report per-group results, not population estimates")
    return out


def manifest(ds: Dataset, source: dict) -> dict:
    q = quality(ds)
    sch = {"kind": ds.kind, "task": ds.task, "features": ds.features, "categorical": ds.categorical,
           "classes": ds.classes, "schema_version": SCHEMA_VERSION}
    if ds.windows is not None:
        sch["window_shape"] = list(ds.windows.shape[1:])
    return {"source": source, "schema": sch, "rows": ds.n,
            "entities": len(set(ds.entity.tolist())) if ds.entity is not None else None,
            "quality": q, "blocked": [x for x in q if x["severity"] == "error"]}
