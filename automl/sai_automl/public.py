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
    """Bytes of a URL (cached by URL hash) and their SHA-256. HTTP(S) only: a URL taken from downloaded metadata
    (OpenML's file URL) can never read a local file (file://) or another scheme."""
    from urllib.parse import urlsplit
    u = urlsplit(str(url))
    if u.scheme not in ("https", "http") or not u.hostname:
        raise ValueError(f"only http(s) downloads are allowed, not {str(url)[:80]!r}")
    f = cache_dir() / hashlib.sha256(url.encode()).hexdigest()[:32]
    if f.exists():
        raw = f.read_bytes()
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "sai-automl-bench"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError(f"{url}: larger than {MAX_BYTES // 2 ** 20} MB")
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")   # per process: two workers may fetch at once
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


# ---- RUL, anomaly and forecasting suites (round 6) -----------------------------------------------------------------
CMAPSS_URL = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
NAB_DATA = "https://raw.githubusercontent.com/numenta/NAB/master/data/{key}"
NAB_LABELS = "https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_windows.json"
M4_URL = "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/{part}/{freq}-{part_l}.csv"
M4_SPEC = {"Monthly": (18, 12), "Quarterly": (8, 4), "Yearly": (6, None), "Weekly": (13, None)}
RUL_CAP = 125                      # the usual piecewise-linear RUL target for C-MAPSS


def cmapss(fd: str = "FD001") -> dict:
    """NASA C-MAPSS turbofan run-to-failure. Official split: train engines -> development, test engines (truncated
    trajectories) -> sealed test; test RUL = the official RUL_FDxxx value + cycles remaining to the truncation point.
    Targets capped at 125 cycles. The official score uses each test engine's last cycle (bench reports it too)."""
    if fd not in ("FD001", "FD002", "FD003", "FD004"):
        raise ValueError("C-MAPSS subsets: FD001..FD004")
    raw, sha = fetch(CMAPSS_URL)
    outer = zipfile.ZipFile(io.BytesIO(raw))
    inner = zipfile.ZipFile(io.BytesIO(outer.read([n for n in outer.namelist() if n.endswith("CMAPSSData.zip")][0])))
    read = lambda n: np.loadtxt(io.StringIO(inner.read(n).decode()))                      # noqa: E731
    tr, te = read(f"train_{fd}.txt"), read(f"test_{fd}.txt")
    true_rul = np.loadtxt(io.StringIO(inner.read(f"RUL_{fd}.txt").decode()))
    names = ["setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]
    cols = {"unit": [], "cycle": [], "rul": [], **{n: [] for n in names}}
    manifest = {}
    for part, arr in (("tr", tr), ("te", te)):
        for u in np.unique(arr[:, 0]).astype(int):
            r = arr[arr[:, 0] == u]
            last = r[:, 1].max()
            rul = last - r[:, 1] + (true_rul[u - 1] if part == "te" else 0)
            uid = f"{part}{u}"
            manifest[uid] = "dev" if part == "tr" else "test"
            cols["unit"] += [uid] * len(r)
            cols["cycle"] += r[:, 1].tolist()
            cols["rul"] += np.minimum(rul, RUL_CAP).tolist()
            for j, n in enumerate(names):
                cols[n] += r[:, 2 + j].tolist()
    out = {k: (np.array(v, dtype=object) if k == "unit" else np.array(v, np.float64)) for k, v in cols.items()}
    return {"columns": out, "manifest": manifest, "task": "sequence_regression",
            "data": {"target": "rul", "entity": "unit", "time": "cycle", "features": names, "window": 30, "hop": 5},
            "source": {"archive": "NASA C-MAPSS (PHM data repository)", "name": fd, "sha256": sha,
                       "split": f"official: {len(np.unique(tr[:, 0]))} train / {len(np.unique(te[:, 0]))} test engines",
                       "target": f"RUL capped at {RUL_CAP}", "licence": "NASA open data (cite Saxena et al., 2008)"}}


def nab(keys: list) -> dict:
    """Numenta Anomaly Benchmark series with their labelled anomaly windows (a row inside a window is 'anomaly').
    Each series' later part is the sealed test (protocol later_interval on the per-series step index)."""
    import datetime as _dt
    labels = json.loads(fetch(NAB_LABELS)[0])
    cols = {"series": [], "t": [], "value": [], "state": []}
    shas = {}
    for key in keys:
        if key not in labels:
            raise ValueError(f"NAB has no labelled series {key}")
        raw, shas[key] = fetch(NAB_DATA.format(key=key))
        lines = raw.decode().strip().splitlines()[1:]
        p = lambda s: _dt.datetime.fromisoformat(s.strip()[:19])                   # noqa: E731
        wins = [(p(a), p(b)) for a, b in labels[key]]
        for i, line in enumerate(lines):
            ts, v = line.split(",")[:2]
            when = p(ts)
            cols["series"].append(key.split("/")[-1].removesuffix(".csv"))
            cols["t"].append(float(i))
            cols["value"].append(float(v))
            cols["state"].append("anomaly" if any(a <= when <= b for a, b in wins) else "normal")
    out = {"series": np.array(cols["series"], dtype=object), "t": np.array(cols["t"]),
           "value": np.array(cols["value"]), "state": np.array(cols["state"], dtype=object)}
    return {"columns": out, "task": "anomaly_detection",
            "data": {"target": "state", "entity": "series", "time": "t", "features": ["value"], "window": 32, "hop": 4},
            "protocol": {"test": "later_interval", "test_fraction": 0.4},
            "source": {"archive": "Numenta Anomaly Benchmark", "name": ",".join(keys), "sha256": shas,
                       "split": "later 40% of each series' steps", "licence": "AGPL-3.0 (NAB repository)",
                       "note": "event metrics, not the NAB score"}}


def m4(freq: str = "Monthly", n_series: int = 50, min_length: int = 100) -> dict:
    """M4 competition series (first n with at least min_length training points); the official test horizon is
    appended and becomes the sealed test (forecast.test_windows 1, horizon = the official horizon)."""
    if freq not in M4_SPEC:
        raise ValueError(f"M4 frequencies: {', '.join(M4_SPEC)}")
    H, season = M4_SPEC[freq]
    tr_raw, sha_tr = fetch(M4_URL.format(part="Train", freq=freq, part_l="train"))
    te_raw, sha_te = fetch(M4_URL.format(part="Test", freq=freq, part_l="test"))
    import csv
    test = {r[0]: [float(v) for v in r[1:] if v] for r in csv.reader(io.StringIO(te_raw.decode())) if r and r[0] != "V1"}
    cols = {"series": [], "t": [], "y": []}
    n = 0
    for r in csv.reader(io.StringIO(tr_raw.decode())):
        if not r or r[0] == "V1":
            continue
        y = [float(v) for v in r[1:] if v]
        if len(y) < min_length or r[0] not in test:
            continue
        full = y + test[r[0]][:H]
        cols["series"] += [r[0]] * len(full)
        cols["t"] += list(map(float, range(len(full))))
        cols["y"] += full
        n += 1
        if n >= n_series:
            break
    out = {"series": np.array(cols["series"], dtype=object), "t": np.array(cols["t"]), "y": np.array(cols["y"])}
    return {"columns": out, "task": "forecasting",
            "data": {"target": "y", "entity": "series", "time": "t"},
            "forecast": {"horizon": H, "season": season, "context": max(2 * H, 36), "test_windows": 1},
            "source": {"archive": "M4 competition", "name": f"{freq} (first {n} series, >= {min_length} points)",
                       "sha256": {"train": sha_tr, "test": sha_te}, "split": f"official test horizon {H}",
                       "licence": "M4 competition data (cite Makridakis et al., 2020)"}}


SUITES.update({
    "ucr-standard": [{"name": n, "ucr": n} for n in (
        "GunPoint", "ECG200", "ItalyPowerDemand", "TwoLeadECG", "Coffee", "ECGFiveDays", "MoteStrain",
        "SonyAIBORobotSurface1", "Plane", "BeetleFly")],
    "rul-full": [{"name": f"C-MAPSS {fd}", "cmapss": fd} for fd in ("FD001", "FD002", "FD003", "FD004")],
    "rul-lite": [{"name": "C-MAPSS FD001", "cmapss": "FD001"}],
    "anomaly-lite": [{"name": "NAB realKnownCause", "nab": ["realKnownCause/machine_temperature_system_failure.csv",
                                                             "realKnownCause/ambient_temperature_system_failure.csv",
                                                             "realKnownCause/cpu_utilization_asg_misconfiguration.csv"]}],
    "forecast-lite": [{"name": "M4 Monthly (50)", "m4": "Monthly", "series": 50}],
})
