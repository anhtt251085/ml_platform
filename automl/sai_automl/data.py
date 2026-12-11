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
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1


class DataError(ValueError):
    pass


# ---- resource limits (multi-tenant hosts): a dataset over a limit is rejected before it is read in full -----------
def _limit(name: str, default: int) -> int:
    try:
        v = int(float(os.environ.get(name, "")))
        return v if v > 0 else default
    except ValueError:
        return default


def limits() -> dict:
    """Upper bounds on what one study may load (override with the SAI_AUTOML_MAX_* environment variables)."""
    return {"file_bytes": _limit("SAI_AUTOML_MAX_FILE_BYTES", 2 << 30),        # any source file, uncompressed
            "csv_bytes": _limit("SAI_AUTOML_MAX_CSV_BYTES", 512 << 20),        # text is parsed in Python
            "rows": _limit("SAI_AUTOML_MAX_ROWS", 5_000_000),
            "columns": _limit("SAI_AUTOML_MAX_COLUMNS", 10_000),
            "values": _limit("SAI_AUTOML_MAX_VALUES", 500_000_000)}             # rows x columns, or N x C x T


MIN_EXAMPLES = 10            # fewer rows / windows than this cannot give a test partition and inner folds
MIN_PER_CLASS = 2            # a class seen once cannot be both learned and evaluated


def _check_size(rows: int, cols: int, what: str = "the dataset"):
    lim = limits()
    if rows > lim["rows"]:
        raise DataError(f"{what} has {rows:,} rows; the limit is {lim['rows']:,} (sample or aggregate it first)")
    if cols > lim["columns"]:
        raise DataError(f"{what} has {cols:,} columns; the limit is {lim['columns']:,}")
    if rows * max(cols, 1) > lim["values"]:
        raise DataError(f"{what} has {rows * max(cols, 1):,} values; the limit is {lim['values']:,}")


def _inside(path: Path, root: str | os.PathLike) -> bool:
    try:
        path.resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def check_path(path, root=None, what: str = "data.path") -> Path:
    """A data file path that is safe to open: a regular file, inside `root` (or $SAI_AUTOML_DATA_ROOT) when one is
    set, so a tenant's config cannot read another tenant's files or system files (../../etc/passwd, symlinks)."""
    if not isinstance(path, (str, os.PathLike)) or not str(path) or "\x00" in str(path) or len(str(path)) > 4096:
        raise DataError(f"{what}: not a valid file path")
    p = Path(path)
    root = root or os.environ.get("SAI_AUTOML_DATA_ROOT") or None
    if root is not None and not _inside(p, root):
        raise DataError(f"{what}: {p.name} is outside the data directory")
    if not p.exists():
        raise DataError(f"{p} not found")
    if not p.is_file():
        raise DataError(f"{what}: {p.name} is not a regular file")
    size = p.stat().st_size
    lim = limits()
    if size > lim["file_bytes"]:
        raise DataError(f"{p.name} is {size:,} bytes; the limit is {lim['file_bytes']:,}")
    return p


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
    lim = limits()
    if path.stat().st_size > lim["csv_bytes"]:
        raise DataError(f"{path.name} is {path.stat().st_size:,} bytes; CSV files are limited to {lim['csv_bytes']:,} "
                        "(use Parquet or .npz for larger data)")
    try:
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header or not any(h.strip() for h in header):
                raise DataError(f"{path.name}: empty file (no header row)")
            header = [h.strip() for h in header]
            if any(not h for h in header):
                raise DataError(f"{path.name}: column {header.index('') + 1} has an empty name")
            if len(set(header)) != len(header):
                dup = sorted({h for h in header if header.count(h) > 1})
                raise DataError(f"{path.name}: duplicate column names {dup[:5]}")
            _check_size(0, len(header), path.name)
            body = []
            for r in reader:
                if not r or not any(x.strip() for x in r):
                    continue                                # blank line
                if len(r) > len(header) and any(x.strip() for x in r[len(header):]):
                    raise DataError(f"{path.name}: line {reader.line_num} has {len(r)} fields but the header has "
                                    f"{len(header)} (an unquoted comma?)")
                body.append(r)
                if len(body) > lim["rows"]:
                    raise DataError(f"{path.name} has more than {lim['rows']:,} rows (the limit)")
    except csv.Error as e:
        raise DataError(f"{path.name}: not a readable CSV file ({e})") from None
    if not body:
        raise DataError(f"{path.name}: no data rows")
    _check_size(len(body), len(header), path.name)
    cols = {}
    for j, h in enumerate(header):
        vals = [r[j].strip() if j < len(r) else "" for r in body]
        cols[h] = _typed(vals)
    return cols


def _typed(vals: list[str]) -> np.ndarray:
    """Numbers when every non-missing value parses as one (+-inf become missing: no model can use them), else text."""
    out = np.empty(len(vals), np.float64)
    for i, v in enumerate(vals):
        if v == "" or v.lower() in ("nan", "na", "null", "none"):
            out[i] = np.nan
            continue
        try:
            out[i] = float(v)
        except ValueError:
            return np.array(vals, dtype=object)
    out[np.isinf(out)] = np.nan
    return out


def _read_parquet(path: Path) -> dict[str, np.ndarray]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise DataError("Parquet needs pyarrow (pip install sai-automl[io])") from None
    meta = pq.ParquetFile(path).metadata
    _check_size(int(meta.num_rows), int(meta.num_columns), path.name)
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
                _check_size(int(v.shape[0]), len(out) + 1, path.name)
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


def load(cfg: dict, handle: dict | None = None, root=None) -> Dataset:
    """Build the Dataset a study config describes. `root` (or $SAI_AUTOML_DATA_ROOT): the directory data.path must
    stay inside (set by the host, never by the config). `handle` (host application) is a dict with arrays:
    {"X": [N, C, T] or [N, F], "y": [N], "groups": [N] optional, "classes": [...], "feature_names": [...]}."""
    task, d = cfg["task"], cfg["data"]
    if handle is not None and not isinstance(handle, dict):
        raise DataError("the data handle must be a mapping of arrays")
    if handle is not None and "columns" in handle:          # a data frame / column dict from the Python API
        if not isinstance(handle["columns"], dict) or not handle["columns"]:
            raise DataError("handle columns must be a non-empty mapping {name: values}")
        cols = {str(k): _as_column(v, str(k)) for k, v in handle["columns"].items()}
        ds = _from_columns(task, cols, d)
        source = {"handle": handle.get("name", "columns"), "sha256": _hash_arrays(cols)}
        _check_loaded(ds, d)
        ds.manifest = manifest(ds, source)
        return ds
    if handle is not None:
        ds = _from_handle(task, handle)
        source = {"handle": handle.get("name", "in-memory"), "sha256": _hash_arrays(handle)}
    else:
        path = check_path(d.get("path"), root)
        suffix = path.suffix.lower()
        if suffix == ".npz":
            try:
                z = np.load(path, allow_pickle=False)
            except Exception as e:                 # noqa: BLE001 - a corrupt or non-npz file
                raise DataError(f"{path.name}: not a readable .npz file ({type(e).__name__})") from None
            with z:
                if not hasattr(z, "files"):
                    raise DataError(f"{path.name}: a .npz archive of named arrays is expected")
                # a compressed archive can expand far beyond its size on disk (zip bomb): check before reading
                raw = sum(i.file_size for i in z.zip.infolist())
                if raw > limits()["file_bytes"]:
                    raise DataError(f"{path.name} expands to {raw:,} bytes; the limit is {limits()['file_bytes']:,}")
                try:
                    arrays = {k: z[k] for k in z.files}
                except ValueError as e:            # object arrays need pickle, which is never allowed
                    raise DataError(f"{path.name}: {e}") from None
                if "X" not in arrays or "y" not in arrays:
                    raise DataError(f"{path.name}: a .npz dataset needs arrays X and y (has {sorted(arrays)[:10]})")
                ds = _from_handle(task, arrays)
        else:
            cols = {".csv": _read_csv, ".txt": _read_csv, ".parquet": _read_parquet, ".h5": _read_hdf5,
                    ".hdf5": _read_hdf5}.get(suffix)
            if not cols:
                raise DataError("supported files: .csv, .npz, .parquet, .h5 / .hdf5")
            ds = _from_columns(task, cols(path), d)
        source = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    _check_loaded(ds, d)
    ds.manifest = manifest(ds, source)
    return ds


def _check_loaded(ds: Dataset, d: dict):
    """Structural checks that make a study pointless or impossible, raised before any split or trial."""
    if ds.n == 0:
        raise DataError("the dataset has no rows")
    if ds.windows is not None:
        _check_size(ds.n, int(np.prod(ds.windows.shape[1:])), "the windows")
        if 0 in ds.windows.shape[1:]:
            raise DataError(f"windows of shape {list(ds.windows.shape[1:])} are empty")
    else:
        _check_size(ds.n, len(ds.features) + 1)
    if not ds.features and ds.kind != "series":          # a forecast needs only the series itself
        raise DataError("no feature columns (only the target and reserved columns)")
    if ds.kind == "sequence_long":
        W = int(d.get("window") or 64)
        run = ds.run if ds.run is not None else np.zeros(ds.n, dtype=object)
        longest = max(Counter(zip(ds.entity.tolist(), run.tolist())).values()) if ds.entity is not None else ds.n
        if longest < W:
            raise DataError(f"the longest entity / run has {longest} rows, shorter than the window of {W}: no "
                            "window can be built (lower data.window)")


def _as_column(v, name: str = "column") -> np.ndarray:
    try:
        a = np.asarray(v)
    except ValueError as e:
        raise DataError(f"column {name!r}: {e}") from None
    if a.ndim != 1:
        raise DataError(f"column {name!r} must be one-dimensional (got shape {list(a.shape)})")
    if a.dtype.kind in "biuf":
        out = a.astype(np.float64)
        out[np.isinf(out)] = np.nan                  # +-inf: missing (imputed), never fed to a model
        return out
    if a.dtype.kind in "c":
        raise DataError(f"column {name!r}: complex numbers are not supported")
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
        if any(v in ("", "nan", "None") for v in ys):
            raise DataError(f"the target has {sum(v in ('', 'nan', 'None') for v in ys)} missing values")
        cls = [str(c) for c in classes] if classes is not None and len(classes) else sorted(set(ys.tolist()))
        lut = {c: i for i, c in enumerate(cls)}
        try:
            return np.array([lut[v] for v in ys], np.int64), cls
        except KeyError as e:
            raise DataError(f"target value {e} is not one of the declared classes") from None
    try:
        yf = np.asarray(y, np.float64)
    except (TypeError, ValueError):
        bad = next((v for v in np.asarray(y).tolist() if not _isnum(v)), None)
        raise DataError(f"a regression target must be numeric; found {str(bad)[:40]!r} (a classification task?)") \
            from None
    if not np.isfinite(yf).all():
        raise DataError(f"{int((~np.isfinite(yf)).sum())} regression targets are missing or not finite")
    return yf, []


def _isnum(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def _from_handle(task: str, h: dict) -> Dataset:
    if "X" not in h or "y" not in h:
        raise DataError("the data handle needs X and y")
    try:
        X = np.asarray(h["X"], np.float32)
    except (TypeError, ValueError) as e:
        raise DataError(f"X must be a numeric array of equal-length windows / rows ({str(e)[:120]})") from None
    y = np.asarray(h["y"])
    if y.ndim != 1:
        raise DataError(f"y must be one-dimensional (got shape {list(y.shape)})")
    if X.ndim < 2 or len(X) != len(y):
        raise DataError(f"X has {len(X) if X.ndim else 0} examples but y has {len(y)}" if X.ndim >= 2 else
                        "X must be [N, F] (tabular), [N, C, T] (windows) or [N, C, H, W] (frames)")
    cls = list(h["classes"]) if "classes" in h else (list(h["labels"]) if "labels" in h else None)
    if (task.endswith("classification") or task == "anomaly_detection") and cls is not None \
            and y.dtype.kind in "iu":
        bad = [int(v) for v in y if not 0 <= int(v) < len(cls)]
        if bad:
            raise DataError(f"label index {bad[0]} is outside the {len(cls)} declared classes")
        y = np.array([cls[int(v)] for v in y], dtype=object)
    yy, classes = _encode_target(task, y, cls)
    groups = np.array([str(g) for g in h["groups"]], dtype=object) if "groups" in h else None
    if groups is not None and len(groups) != len(yy):
        raise DataError(f"groups has {len(groups)} entries for {len(yy)} examples")
    if "feature_names" in h and X.ndim >= 2 and len(h["feature_names"]) != X.shape[1]:
        raise DataError(f"{len(h['feature_names'])} feature names for {X.shape[1]} features / channels")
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
    for c in cols.values():
        c[np.isinf(c)] = np.nan
    return Dataset("tabular", task, names, yy, columns=cols, entity=groups, classes=classes)


def _from_columns(task: str, cols: dict[str, np.ndarray], d: dict) -> Dataset:
    tgt = d["target"]
    lens = {len(v) for v in cols.values()}
    if len(lens) > 1:
        by = {k: len(v) for k, v in cols.items()}
        raise DataError(f"columns have different lengths: {dict(list(by.items())[:8])}")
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
    if tm is not None and not np.isfinite(tm).all():
        raise DataError(f"the time column has {int((~np.isfinite(tm)).sum())} missing or non-finite values")
    w = None
    if d.get("weight"):
        if cols[d["weight"]].dtype == object:
            raise DataError("the weight column must be numeric")
        w = cols[d["weight"]].astype(np.float64)
        if not np.isfinite(w).all() or (w < 0).any() or not (w > 0).any():
            raise DataError("sample weights must be finite, non-negative and not all zero")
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
        codes = {}                                  # per feature: integer codes of its values (NaN is one value)
        for f in ds.features:
            col = ds.columns[f]
            codes[f] = _codes(col)
            if col.dtype != object:
                miss = float(np.isnan(col).mean()) if len(col) else 0.0
                if miss > 0:
                    add("missing_values", "warning" if miss < 0.5 else "error", f"{f}: {miss:.1%} missing")
                fin = col[np.isfinite(col)]
                if not len(fin) or fin.max() == fin.min():
                    add("constant_features", "warning", f"{f} is constant")
            elif len(set(col.tolist())) <= 1:
                add("constant_features", "warning", f"{f} is constant")
            lowname = f.lower()
            nunique = int(codes[f].max()) + 1 if len(col) else 0
            if (lowname in ("id", "index", "row", "row_id", "uuid") or lowname.endswith("_id")) and nunique > 0.9 * ds.n:
                add("identifier_feature", "error", f"{f} looks like a row identifier; drop it from the features")
            elif nunique == ds.n and ds.n > 20 and col.dtype == object:
                add("identifier_feature", "error", f"{f} is unique per row; an identifier cannot be a feature")
        if ds.kind == "tabular" and ds.features:
            dup = ds.n - len(np.unique(np.stack([codes[f] for f in ds.features], 1), axis=0))
            if dup:
                add("duplicates", "warning", f"{dup} duplicate feature rows (leakage risk if split apart)")
        # a single feature that alone reproduces the target: a low-cardinality column mapping exactly onto the
        # labels, or a numeric column (almost) identical / perfectly correlated with a regression target
        tcodes = _codes(ds.target)
        for f in ds.features:
            col, k = ds.columns[f], codes[f]
            nk = int(k.max()) + 1 if len(k) else 0
            proxy = False
            if 1 < nk <= 0.5 * ds.n:                # every value of the feature maps to one target value
                pairs = np.unique(np.stack([k, tcodes], 1), axis=0)
                proxy = len(pairs) == nk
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
    if ds.n < MIN_EXAMPLES:
        add("too_few_examples", "error", f"{ds.n} examples: at least {MIN_EXAMPLES} are needed for a test partition "
                                         "and inner folds")
    if not ds.labelled and ds.kind != "series" and ds.n and float(np.ptp(ds.target)) == 0.0:
        add("constant_target", "error", f"the regression target is constant ({float(ds.target[0]):g}): there is "
                                        "nothing to learn")
    if ds.anomaly and not (ds.target == 0).any():
        add("classes", "error", "no normal examples: an anomaly detector is fitted on normal data")
    if ds.classification:
        cnt = Counter(ds.target.tolist())
        lo, hi = (min(cnt.values()), max(cnt.values())) if cnt else (0, 0)
        name = (lambda c: ds.classes[c] if 0 <= c < len(ds.classes) else str(c))
        rare = sorted(name(c) for c, v in cnt.items() if v < MIN_PER_CLASS)
        if len(cnt) < 2:
            add("classes", "error", "the target has a single class")
        elif len(cnt) > 0.5 * ds.n or len(rare) > 0.5 * len(cnt):
            add("classes", "error", f"{len(cnt)} classes for {ds.n} examples, {len(rare)} of them seen once: the "
                                    "target looks like an identifier or a continuous value (a regression task?)")
        else:
            if rare:
                add("rare_classes", "warning", f"{len(rare)} class(es) with a single example ({rare[:5]}): they "
                                               "cannot be both learned and evaluated; merge them or collect more")
            if hi > 10 * lo:
                add("class_imbalance", "warning", f"class imbalance {hi}:{lo}")
    if ds.entity is not None:
        ne = len(set(ds.entity.tolist()))
        if ne < 4:
            add("few_groups", "warning", f"only {ne} groups: report per-group results, not population estimates")
    return out


def _codes(a: np.ndarray) -> np.ndarray:
    """Integer codes of the distinct values of a column (NaN is one value), vectorized for large data."""
    a = np.asarray(a)
    if a.dtype == object:
        a = a.astype(str)
    elif a.dtype.kind == "f":
        a = np.where(np.isnan(a), np.inf, a)        # all NaN share one code (a missing value), after +inf
        a = a + 0.0                                # -0.0 == 0.0
    return np.unique(a, return_inverse=True)[1].reshape(-1).astype(np.int64)


def manifest(ds: Dataset, source: dict) -> dict:
    q = quality(ds)
    sch = {"kind": ds.kind, "task": ds.task, "features": ds.features, "categorical": ds.categorical,
           "classes": ds.classes, "schema_version": SCHEMA_VERSION}
    if ds.windows is not None:
        sch["window_shape"] = list(ds.windows.shape[1:])
    return {"source": source, "schema": sch, "rows": ds.n,
            "entities": len(set(ds.entity.tolist())) if ds.entity is not None else None,
            "quality": q, "blocked": [x for x in q if x["severity"] == "error"]}
