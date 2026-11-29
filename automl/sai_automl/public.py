# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Public benchmark datasets for `automl bench` (roadmap X7, spec gate A2), with their official splits.

  ucr:<Name>      UCR / UEA time-series classification archive (timeseriesclassification.com, .ts files, univariate
                  and equal-length multivariate). The archive's TRAIN / TEST split becomes the study's sealed test
                  (protocol.test: manifest), so results are comparable with the literature.
  openml:<id>     an OpenML dataset (dense ARFF, checksum verified against OpenML's MD5). Tabular; the study's own
                  grouped / stratified holdout applies (OpenML task folds are not used).

Downloads are cached (SAI_AUTOML_CACHE, default ~/.cache/sai_automl) with their SHA-256 recorded in the results.
Files are parsed as text only (no pickle, no code), with size limits. Licences: the UCR / UEA archive asks to cite
its maintainers; each OpenML dataset carries its own licence, recorded with the result."""

from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

MAX_BYTES = 300 * 1024 * 1024
UCR_URL = "https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip"
OPENML_META = "https://www.openml.org/api/v1/json/data/{id}"

SUITES = {
    "ucr-lite": [{"name": n, "ucr": n} for n in ("GunPoint", "ECG200", "ItalyPowerDemand", "TwoLeadECG", "Coffee")],
    "uea-lite": [{"name": n, "ucr": n} for n in ("BasicMotions", "Epilepsy", "AtrialFibrillation")],
    "openml-lite": [{"name": "credit-g", "openml": 31}, {"name": "diabetes", "openml": 37},
                    {"name": "blood-transfusion", "openml": 1464}, {"name": "ilpd", "openml": 1480},
                    {"name": "kc1", "openml": 1067}],
}


def cache_dir() -> Path:
    d = Path(os.environ.get("SAI_AUTOML_CACHE") or Path.home() / ".cache" / "sai_automl")
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(url: str) -> tuple[bytes, str]:
    """Bytes of a URL (cached by URL hash) and their SHA-256."""
    f = cache_dir() / hashlib.sha256(url.encode()).hexdigest()[:32]
    if f.exists():
        raw = f.read_bytes()
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "sai-automl-bench"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError(f"{url}: larger than {MAX_BYTES // 2 ** 20} MB")
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(f)
    return raw, hashlib.sha256(raw).hexdigest()


def parse_ts(text: str) -> tuple[np.ndarray, list]:
    """sktime / aeon .ts (equal length, with class labels) -> X [N, C, T], labels."""
    rows, labels, in_data = [], [], False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if not in_data:
            if s.lower().startswith("@equallength") and s.split()[-1].lower() == "false":
                raise ValueError("unequal-length series are not supported")
            if s.lower() == "@data":
                in_data = True
            continue
        parts = s.split(":")
        labels.append(parts[-1].strip())
        dims = [[float(v) if v not in ("?", "NaN") else np.nan for v in d.split(",")] for d in parts[:-1]]
        rows.append(dims)
    X = np.asarray(rows, np.float32)
    if X.ndim != 3:
        raise ValueError("inconsistent dimensions / lengths in the .ts file")
    return X, labels


def ucr(name: str) -> dict:
    if not name.replace("_", "").isalnum():
        raise ValueError(f"bad archive name {name!r}")
    raw, sha = fetch(UCR_URL.format(name=name))
    z = zipfile.ZipFile(io.BytesIO(raw))
    names = {Path(n).name: n for n in z.namelist()}
    parts = {}
    for split in ("TRAIN", "TEST"):
        n = names.get(f"{name}_{split}.ts")
        if not n:
            raise ValueError(f"{name}: no {name}_{split}.ts in the archive")
        info = z.getinfo(n)
        if info.file_size > MAX_BYTES:
            raise ValueError(f"{name}: {split} file too large")
        parts[split] = parse_ts(z.read(n).decode("utf-8", "replace"))
    (Xtr, ytr), (Xte, yte) = parts["TRAIN"], parts["TEST"]
    if Xtr.shape[1:] != Xte.shape[1:]:
        raise ValueError(f"{name}: TRAIN and TEST shapes differ")
    if np.isnan(Xtr).any() or np.isnan(Xte).any():
        raise ValueError(f"{name}: missing values are not supported")
    classes = sorted(set(ytr) | set(yte), key=lambda v: (len(v), v))
    X = np.concatenate([Xtr, Xte])
    y = np.array([classes.index(v) for v in ytr + yte])
    n_tr = len(Xtr)
    return {"handle": {"X": X, "y": y, "classes": classes, "groups": np.arange(len(X))},
            "manifest": {str(i): ("dev" if i < n_tr else "test") for i in range(len(X))},
            "task": "sequence_classification",
            "source": {"archive": "UCR/UEA (timeseriesclassification.com)", "name": name, "sha256": sha,
                       "split": f"official TRAIN {n_tr} / TEST {len(X) - n_tr}", "shape": list(X.shape[1:]),
                       "licence": "cite the UCR / UEA archive maintainers"}}


def parse_arff(text: str) -> tuple[list, dict]:
    """Dense ARFF -> (attribute list [(name, type)], columns {name: values})."""
    import csv
    attrs, data_lines, in_data = [], [], False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if in_data:
            data_lines.append(s)
            continue
        low = s.lower()
        if low.startswith("@attribute"):
            body = s[len("@attribute"):].strip()
            if body.startswith(("'", '"')):
                q = body[0]
                end = body.index(q, 1)
                name, typ = body[1:end], body[end + 1:].strip()
            else:
                name, typ = body.split(None, 1)
            attrs.append((name, "nominal" if typ.startswith("{") else typ.split()[0].lower()))
        elif low.startswith("@data"):
            in_data = True
    if any(d.startswith("{") for d in data_lines[:5]):
        raise ValueError("sparse ARFF is not supported")
    cols = {a: [] for a, _ in attrs}
    for row in csv.reader(data_lines, quotechar="'", skipinitialspace=True):
        if len(row) != len(attrs):
            raise ValueError("ARFF row with the wrong number of values")
        for (a, t), v in zip(attrs, row):
            v = v.strip().strip('"')
            if t in ("numeric", "real", "integer"):
                cols[a].append(np.nan if v == "?" else float(v))
            else:
                cols[a].append(None if v == "?" else v)
    return attrs, cols


def openml(did: int) -> dict:
    meta_raw, _ = fetch(OPENML_META.format(id=int(did)))
    d = json.loads(meta_raw)["data_set_description"]
    if d.get("format", "").lower() != "arff":
        raise ValueError(f"OpenML {did}: format {d.get('format')} is not supported")
    raw, sha = fetch(d["url"])
    if d.get("md5_checksum") and hashlib.md5(raw).hexdigest() != d["md5_checksum"]:
        raise ValueError(f"OpenML {did}: checksum mismatch")
    attrs, cols = parse_arff(raw.decode("utf-8", "replace"))
    target = d.get("default_target_attribute")
    types = dict(attrs)
    if not target or target not in cols:
        raise ValueError(f"OpenML {did}: no usable default target")
    for ign in (d.get("ignore_attribute") or []) + ([d["row_id_attribute"]] if d.get("row_id_attribute") else []):
        cols.pop(ign, None)
    task = "tabular_classification" if types[target] not in ("numeric", "real", "integer") else "tabular_regression"
    out = {k: np.array(v, dtype=object if types[k] not in ("numeric", "real", "integer") else np.float64)
           for k, v in cols.items()}
    return {"columns": out, "target": target, "task": task,
            "source": {"archive": "OpenML", "id": int(did), "name": d.get("name"), "version": d.get("version"),
                       "sha256": sha, "licence": d.get("licence"), "rows": len(out[target])}}
