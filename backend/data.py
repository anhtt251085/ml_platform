# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Dataset ingestion: every source ends as data.npz (X float32 [N, C, H, W], y, labels, groups) plus meta.json.

Sources: file upload (CSV, NPZ, ZIP of WAV folders), HTTPS URL, synthetic demo data.
Also: connectors.py (S3 / Azure / InfluxDB / PostgreSQL), recordings.py (labelling, live capture), physics.py.

CSV (time series): one row per sample. Columns are mapped explicitly (`mapping`: channels, label, segment, time)
or guessed (numeric columns = channels, `label`, `segment`/`file`/`recording`, `time`). Windows of `window`
samples every `hop` samples never cross a segment; a window's label is its majority label (classification) or
mean (regression); its group is its segment, so train/val/test splits are by recording, never by window. Without a
segment column the file is one recording: windows are grouped in contiguous blocks (block_groups), so overlapping
windows never land on both sides of a split, and the dataset carries a warning. hop >= window/8, and the windows'
total size is checked against MAX_VALUES before any is built.

Templates with a `frontend` (MFCC, band energies) receive raw signals here and store the C front end's features.

Every dataset records a licence; non-commercial or research-only data cannot be packaged for deployment.
"""

from __future__ import annotations

import csv
import hashlib
import io
import ipaddress
import json
import logging
import os
import re
import shutil
import struct
import threading
import uuid
import wave
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import blobstore
from . import config, features, synth

IGNORED = {"time", "timestamp", "t", "ts", "time_s", "index", "idx", "sample"}
SEGMENT = ("segment", "file", "recording", "session", "id", "run", "rec", "recording_id")
TIME = ("time", "timestamp", "t", "ts", "time_s")
LICENCES = {
    "proprietary": {"label": "Own / proprietary data", "commercial": True},
    "cc-by-4.0": {"label": "CC BY 4.0", "commercial": True},
    "cc0": {"label": "CC0 / public domain", "commercial": True},
    "odc-by": {"label": "ODC-By", "commercial": True},
    "cc-by-nc": {"label": "CC BY-NC (non-commercial)", "commercial": False},
    "research-only": {"label": "Research / evaluation only", "commercial": False},
    "unknown": {"label": "Unknown - must be cleared before deployment", "commercial": False},
    "synthetic": {"label": "Synthetic demo data", "commercial": False},
}


class DataError(ValueError):
    pass


log = logging.getLogger(__name__)

# ---- limits on hostile input (checked before anything large is allocated) ------------------------------------------
MAX_CLASSES = 1000                 # classes per dataset (an index far above this is a broken or hostile file)
MAX_RAW_LABELS = 100_000           # distinct label strings in a CSV before windowing
MAX_COLUMNS = 4096                 # CSV columns
MAX_LINE_CHARS = 1 << 20           # one physical CSV line
MAX_ZIP_MEMBERS = 200_000          # members of a .zip / .npz (each costs ~0.5 KB of memory to list)
MAX_ZIP_DIR_BYTES = 64 << 20       # size of the central directory, read whole by zipfile
MAX_NPZ_MEMBERS = 64
MAX_NAME = 200                     # dataset names taken from file names / URLs
_ID = re.compile(r"ds_[0-9a-f]{10}")
_ZIP_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError, OSError, NotImplementedError, RuntimeError, struct.error,
               zipfile.LargeZipFile)


def check_id(did) -> str:
    """A dataset id is ds_ + 10 hex digits: anything else never reaches a path (no traversal, no odd names)."""
    if not isinstance(did, str) or not _ID.fullmatch(did):
        raise DataError("unknown dataset id")
    return did


def clean_name(name, default: str = "dataset") -> str:
    """A display name from a client file name or URL: no control characters, at most MAX_NAME characters."""
    s = re.sub(r"[\x00-\x1f\x7f]", "", str(name or "")).strip()
    return s[:MAX_NAME] or default


def _is_bytes(src) -> bool:
    return isinstance(src, (bytes, bytearray, memoryview))


def _zip(src, what: str) -> zipfile.ZipFile:
    """Open an uploaded archive (bytes or a staged file) after checking its end record: the member count and the
    central directory size are bounded before zipfile builds its member list."""
    try:
        fh = io.BytesIO(src) if _is_bytes(src) else open(src, "rb")
    except OSError:
        raise DataError(f"not a readable {what}") from None
    try:
        end = zipfile._EndRecData(fh)
        if not end:
            raise DataError(f"not a readable {what}")
        if end[zipfile._ECD_ENTRIES_TOTAL] > MAX_ZIP_MEMBERS or end[zipfile._ECD_SIZE] > MAX_ZIP_DIR_BYTES:
            raise DataError(f"the {what} has too many files (at most {MAX_ZIP_MEMBERS:,})")
        fh.seek(0)
        zf = zipfile.ZipFile(fh)
    except DataError:
        fh.close()
        raise
    except _ZIP_ERRORS + (ValueError,):
        fh.close()
        raise DataError(f"not a readable {what}") from None
    if len(zf.infolist()) > MAX_ZIP_MEMBERS:
        zf.close()
        fh.close()
        raise DataError(f"the {what} has too many files (at most {MAX_ZIP_MEMBERS:,})")
    if not _is_bytes(src):
        zf._sai_fh = fh                    # closed with the archive (close_zip)
    return zf


def close_zip(zf):
    zf.close()
    fh = getattr(zf, "_sai_fh", None)
    if fh is not None:
        fh.close()


def _text_lines(src):
    """Text lines of an upload (bytes or a staged file), UTF-8 (BOM dropped, bad bytes replaced), each line at most
    MAX_LINE_CHARS long, read incrementally: a file with one enormous line is refused, not loaded."""
    f = io.TextIOWrapper(io.BytesIO(src) if _is_bytes(src) else open(src, "rb"), encoding="utf-8-sig",
                         errors="replace", newline="")
    try:
        while True:
            line = f.readline(MAX_LINE_CHARS + 1)
            if not line:
                return
            if len(line) > MAX_LINE_CHARS:
                raise DataError(f"a line is longer than {MAX_LINE_CHARS // 1024} KB: is this a CSV file?")
            yield line
    finally:
        f.close()


def _csv_rows(src):
    """csv.reader over _text_lines; parser errors (a field over the size limit, a bad quote) become DataError."""
    it = csv.reader(_text_lines(src))
    n = 0
    while True:
        n += 1
        try:
            row = next(it)
        except StopIteration:
            return
        except csv.Error as e:
            raise DataError(f"CSV line {n}: {e}") from None
        if len(row) > MAX_COLUMNS:
            raise DataError(f"CSV line {n} has {len(row):,} fields: at most {MAX_COLUMNS:,} columns")
        yield row


# ---- network: addresses a fetch may reach -------------------------------------------------------------------------
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def public_address(addr: str) -> bool:
    """True when an address (and any IPv4 address embedded in it: mapped, 6to4, Teredo, NAT64) is globally
    routable unicast: loopback, private, link-local (cloud metadata 169.254.169.254), reserved and multicast are not."""
    try:
        ip = ipaddress.ip_address(str(addr).split("%", 1)[0])
    except ValueError:
        return False
    cands = [ip]
    if ip.version == 6:
        if ip.ipv4_mapped:
            cands.append(ip.ipv4_mapped)
        if ip.sixtofour:
            cands.append(ip.sixtofour)
        if ip.teredo:
            cands.extend(ip.teredo)
        if ip in _NAT64:
            cands.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    return all(c.is_global and not c.is_multicast for c in cands)


FETCH_DEADLINE_S = float(os.environ.get("SAI_PLATFORM_FETCH_DEADLINE", "1800"))   # a whole download (wall clock)


class Deadline:
    """Wall-clock bound on one HTTP exchange: per-read socket timeouts do not stop a server that sends one byte a
    minute. When the time is up the socket is shut down, so a blocked read returns; `expired` tells the caller."""

    def __init__(self, conn, seconds: float):
        self.conn, self.expired = conn, False
        self._t = threading.Timer(max(0.01, float(seconds)), self._fire)
        self._t.daemon = True

    def track(self):
        """Remember the connection's socket once connected: http.client drops conn.sock when the response
        takes the connection over (HTTP/1.0, Connection: close), but the response still reads from it."""
        self._sock = getattr(self.conn, "sock", None) or getattr(self, "_sock", None)

    def _fire(self):
        self.expired = True
        sock = getattr(self.conn, "sock", None) or getattr(self, "_sock", None)
        try:
            if sock is not None:
                import socket
                sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._t.cancel()
        return False


# ---- storage -----------------------------------------------------------------------------------------------------
MAX_VALUES = 400_000_000          # 1.6 GB of float32 once decoded: larger datasets go through a worker import


def _commit(write) -> str:
    """Create a dataset folder atomically: `write(folder, did)` fills a staging folder under DATA_DIR/tmp, which is
    renamed to datasets/<did> only when complete. A crash or an error never leaves a half-written dataset (the
    retention sweep removes staging folders a crash left behind); the folder reaches object storage before the
    caller records it, and if that upload fails nothing is kept."""
    did = "ds_" + uuid.uuid4().hex[:10]
    final = config.DATA_DIR / "datasets" / did
    stage = config.DATA_DIR / "tmp" / f"dsstage_{did}"
    stage.mkdir(parents=True)
    try:
        write(stage, did)
        final.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(stage, final)
        except OSError:                           # another file system: copy, then swap in
            shutil.copytree(stage, final.with_name(final.name + ".part"))
            os.rename(final.with_name(final.name + ".part"), final)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(final.with_name(final.name + ".part"), ignore_errors=True)
        raise
    shutil.rmtree(stage, ignore_errors=True)
    try:
        blobstore.put_dir(final)                  # object storage: other machines fetch it on first use
    except Exception as e:                        # noqa: BLE001 - an outage: keep nothing half-stored
        log.warning("object storage: storing dataset %s failed: %s", did, e)
        shutil.rmtree(final, ignore_errors=True)
        try:
            blobstore.delete_dir(final)
        except Exception:                         # noqa: BLE001
            pass
        raise DataError("the dataset could not be written to storage; try again") from None
    return did


def _check_arrays(X, y):
    if X.ndim != 4 or 0 in X.shape:
        raise DataError(f"windows must be [N, C, H, W] with every size at least 1; got {list(X.shape)}")
    if y.ndim != 1 or len(y) != len(X):
        raise DataError(f"y must hold one label per window ({len(X)}); got shape {list(y.shape)}")


def _save(X, y, labels, meta: dict, groups=None, template: dict | None = None) -> dict:
    X = np.asarray(X, np.float32)
    y = np.asarray(y)
    _check_arrays(X, y)
    if len(labels) > MAX_CLASSES and meta.get("task") != "regression":
        raise DataError(f"{len(labels):,} classes: at most {MAX_CLASSES:,}")
    if not np.isfinite(X).all():
        bad = int((~np.isfinite(X)).sum())
        raise DataError(f"{bad} sample values are NaN or infinite: clean the recording (or drop those rows)")
    if meta.get("task") == "regression" and not np.isfinite(np.asarray(y, np.float64)).all():
        raise DataError("some regression targets are NaN or infinite")
    if len(X) < 10:
        raise DataError(f"only {len(X)} windows: at least 10 are needed (100+ per class recommended)")
    fe = (template or {}).get("frontend")
    if fe and X.shape[2] == 1 and X.shape[3] == int(fe["raw_length"]):
        X = features.apply(fe, X)                     # raw signal -> the C front end's features
        meta["frontend"] = fe
    elif fe and list(X.shape[1:]) != list(features.output_shape(fe, X.shape[1])):
        raise DataError(f"this model type expects raw windows of {fe['raw_length']} samples or features of shape "
                        f"{list(features.output_shape(fe, X.shape[1]))}; got {list(X.shape[1:])}")
    elif fe:
        meta["frontend"] = fe
    if groups is None:
        groups = np.arange(len(X))
    groups = np.asarray([str(g) for g in groups])
    lic = meta.get("licence") or ("synthetic" if meta.get("synthetic") else "unknown")
    if lic not in LICENCES:
        raise DataError(f"licence must be one of {', '.join(LICENCES)}")
    meta["licence"] = lic
    meta["commercial_use"] = LICENCES[lic]["commercial"]
    if "name" in meta:
        meta["name"] = clean_name(meta["name"])
    if len(groups) != len(X):
        raise DataError("groups must hold one entry per window")
    out = {}

    def write(d, did):
        np.savez_compressed(d / "data.npz", X=X, y=y, labels=np.array(labels), groups=groups)
        prior = list(meta.get("warnings") or [])    # the source's own warnings (describe() would replace them)
        m = {**meta, "id": did, **describe(X, y, labels, meta.get("task", "classification"), groups)}
        m["warnings"] = prior + [w for w in m.get("warnings", []) if w not in prior]
        m["quality"] = quality(X, y, groups, meta.get("task", "classification"), m.pop("_raw_stats", None))
        m["warnings"] = m.get("warnings", []) + m["quality"]["warnings"]
        (d / "meta.json").write_text(json.dumps(m, indent=1))
        out.update(m)

    _commit(write)
    return out


save = _save            # public name for other ingest sources (physics, recordings, connectors)


def _local(did: str):
    """The dataset's folder on this machine (fetched from object storage when another machine wrote it)."""
    d = config.DATA_DIR / "datasets" / check_id(did)
    if blobstore.enabled() and not (d / "meta.json").exists():
        try:
            blobstore.ensure_dir(d)
        except Exception as e:                     # noqa: BLE001 - outage, object deleted meanwhile ...
            log.warning("object storage: fetching dataset %s failed: %s", did, e)
            raise DataError(f"dataset {did} is not available right now (storage); try again") from None
    return d


def _reading(did: str, fn):
    """Run a reader of the dataset's files: missing files -> 'not found', damaged ones -> a clear DataError."""
    try:
        return fn()
    except DataError:
        raise
    except FileNotFoundError:
        raise DataError(f"dataset {did} not found") from None
    except (ValueError, KeyError, TypeError, MemoryError) + _ZIP_ERRORS as e:
        log.warning("dataset %s unreadable: %s: %s", did, type(e).__name__, e)
        raise DataError(f"dataset {did} is damaged and cannot be read; import it again") from None


def load(did: str):
    d = _local(did)
    if not (d / "data.npz").exists() or not (d / "meta.json").exists():
        raise DataError(f"dataset {did} not found")

    def read():
        with np.load(d / "data.npz", allow_pickle=False) as z:
            return z["X"], z["y"], [str(s) for s in z["labels"]], json.loads((d / "meta.json").read_text())
    return _reading(did, read)


def load_meta(did: str) -> dict:
    """meta.json of any dataset (windows or time series)."""
    f = _local(did) / "meta.json"
    if not f.exists():
        raise DataError(f"dataset {did} not found")
    return _reading(did, lambda: json.loads(f.read_text()))


def load_groups(did: str) -> np.ndarray | None:
    def read():
        with np.load(_local(did) / "data.npz", allow_pickle=False) as z:
            return z["groups"] if "groups" in z else None
    return _reading(did, read)


def describe(X, y, labels, task, groups=None) -> dict:
    info = {"n": int(len(X)), "shape": list(X.shape[1:]), "channels": int(X.shape[1]), "height": int(X.shape[2]),
            "width": int(X.shape[3]), "labels": list(labels),
            "recordings": int(len(set(groups.tolist()))) if groups is not None else None}
    if task == "regression":
        info["target_stats"] = {"min": float(np.min(y)), "max": float(np.max(y)), "mean": float(np.mean(y))}
    else:
        cnt = Counter(int(v) for v in y)
        info["class_counts"] = {labels[k] if k < len(labels) else str(k): cnt[k] for k in sorted(cnt)}
    prev = []
    for k in (sorted(set(int(v) for v in y))[:6] if task != "regression" else [0]):
        idx = int(np.argmax(y == k)) if task != "regression" else 0
        ex = X[idx]
        if ex.shape[1] == 1:
            step = max(1, ex.shape[2] // 128)
            prev.append({"label": labels[k] if task != "regression" else f"{float(y[idx]):.1f}",
                         "kind": "series", "series": ex[:3, 0, ::step].round(4).tolist()})
        else:
            prev.append({"label": labels[k], "kind": "image", "image": ex[0].round(3).tolist()})
    info["preview"] = prev
    warnings = []
    if task != "regression":
        counts = list(info["class_counts"].values())
        if min(counts) < 20:
            warnings.append(f"some classes have very few windows (min {min(counts)}); aim for 100+ per class")
        if max(counts) > 5 * max(min(counts), 1):
            warnings.append("strong class imbalance; the trainer uses class weights, but more data is better")
    info["warnings"] = warnings
    return info


def quality(X, y, groups, task, raw_stats: dict | None = None) -> dict:
    """Data quality report: duplicates, clipping, recordings per class, sample-rate jitter."""
    h = [hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest() for x in X]
    dup = len(h) - len(set(h))
    first: dict[str, str] = {}
    cross = 0
    for hh, g in zip(h, groups):
        if hh in first and first[hh] != g:
            cross += 1
        first.setdefault(hh, g)
    lo, hi = X.min(axis=(0, 2, 3)), X.max(axis=(0, 2, 3))
    clip = [float(np.mean((X[:, c] == lo[c]) | (X[:, c] == hi[c]))) for c in range(X.shape[1])]
    rep = {"duplicate_windows": int(dup), "duplicates_across_recordings": int(cross),
           "clipping_fraction_per_channel": [round(v, 4) for v in clip],
           "recordings": int(len(set(groups.tolist())))}
    if task != "regression":
        rep["recordings_per_class"] = {str(int(k)): int(len(set(groups[y == k].tolist()))) for k in np.unique(y)}
    if raw_stats:
        rep.update(raw_stats)
    w = []
    if dup:
        w.append(f"{dup} duplicate windows" + (f", {cross} of them across recordings (split leakage risk)" if cross else ""))
    if max(clip) > 0.01:
        w.append(f"channel {int(np.argmax(clip))} sits at its min/max in {max(clip):.1%} of samples: sensor clipping?")
    if task != "regression" and min(rep["recordings_per_class"].values()) < 3 and rep["recordings"] < len(X):
        w.append("some classes come from fewer than 3 recordings: test accuracy will not generalise")
    if raw_stats and raw_stats.get("sample_period_jitter", 0) > 0.05:
        w.append(f"sample period jitter {raw_stats['sample_period_jitter']:.1%}: check the logger's sample rate")
    rep["warnings"] = w
    return rep


# ---- sources -----------------------------------------------------------------------------------------------------
def from_synthetic(template: dict, n_per_class: int = 300, seed: int = 7) -> dict:
    X, y, labels = synth.generate(template["synth"], n_per_class, seed)
    groups = np.arange(len(X)) // 10              # synthetic "recordings" of 10 windows
    return _save(X, y, labels, {"source": "synthetic", "template": template["id"], "task": template["task"],
                                "name": f"Synthetic demo - {template['name']}", "synthetic": True,
                                "licence": "synthetic"}, groups, template)


def min_hop(window: int) -> int:
    """The smallest hop accepted: windows overlap at most 7/8 (bounds the number of windows a file can make)."""
    return max(1, int(window) // 8)


def _bounds(seg) -> list[tuple[int, int]]:
    """Runs of equal segment values (one vectorised pass)."""
    seg = np.asarray(seg)
    if not len(seg):
        return []
    cut = np.flatnonzero(seg[1:] != seg[:-1]) + 1
    edges = [0, *cut.tolist(), len(seg)]
    return list(zip(edges[:-1], edges[1:]))


def _check_windowing(bounds, channels: int, window: int, hop: int):
    """Before any window is built: hop lower bound and the decoded size (windows x channels x window values)."""
    if window < 1:
        raise DataError("window must be at least 1 sample")
    if hop < min_hop(window):
        raise DataError(f"hop must be at least {min_hop(window)} samples for windows of {window} (at most 7/8 overlap)")
    n = sum(max(0, (b - a - window) // hop + 1) for a, b in bounds)
    if n * channels * window > MAX_VALUES:
        raise DataError(f"{n:,} windows x {channels} channels x {window} samples is more than {MAX_VALUES:,} values: "
                        "use a larger hop, a shorter window or fewer channels")


def _windows(arr, lab, seg, window, hop, regression):
    """Windows of `window` samples every `hop` samples, never crossing a segment. Returns the windows, their labels,
    their segment and their start sample."""
    Xs, ys, gs, starts = [], [], [], []
    bounds = _bounds(seg)
    _check_windowing(bounds, arr.shape[1] if arr.ndim > 1 else 1, window, hop)
    for a, b in bounds:
        for s in range(a, b - window + 1, hop):
            Xs.append(arr[s:s + window].T)
            w = lab[s:s + window]
            if regression:
                ys.append(float(np.mean(np.asarray(w, dtype=float))))
            else:
                ys.append(Counter(w.tolist() if isinstance(w, np.ndarray) else w).most_common(1)[0][0])
            gs.append(seg[a])
            starts.append(s)
    return Xs, ys, gs, starts


BLOCK_WINDOWS = 4          # a file without a segment column: one group per block of 4 windows' length of samples


def block_groups(starts, window: int, prefix: str = "block") -> np.ndarray:
    """Groups for windows of one continuous signal: contiguous blocks of BLOCK_WINDOWS * window samples (block >=
    window), so windows that overlap share a group (except the few that straddle a block edge) and train / test
    splits by group never put the same samples on both sides."""
    block = BLOCK_WINDOWS * int(window)
    return np.asarray([f"{prefix}{int(s) // block}" for s in starts])


def csv_preview(raw, rows: int = 12) -> dict:
    """Header, first rows and a guessed column mapping, for the column-mapping step of the wizard."""
    if not _is_bytes(raw):
        with open(raw, "rb") as f:
            raw = f.read(2_000_000)
    head = bytes(raw[:2_000_000])
    if len(raw) > 2_000_000:                           # the last line may be cut: drop it
        head = head[:head.rfind(b"\n") + 1] or head
    data = []
    for r in _csv_rows(head):
        data.append(r)
        if len(data) > 50_000:
            break
    if len(data) < 2:
        raise DataError("CSV has no data rows")
    header = [h.strip() for h in data[0]]
    low = [h.lower() for h in header]
    numeric = []
    for i in range(len(header)):
        try:
            [float(r[i]) for r in data[1:min(len(data), 50)] if len(r) > i]
            numeric.append(True)
        except ValueError:
            numeric.append(False)
    guess = {"label": next((h for h, l in zip(header, low) if l == "label"), None),
             "segment": next((h for h, l in zip(header, low) if l in SEGMENT), None),
             "time": next((h for h, l in zip(header, low) if l in TIME), None)}
    used = {guess["label"], guess["segment"], guess["time"]}
    guess["channels"] = [h for h, l, num in zip(header, low, numeric) if num and h not in used and l not in IGNORED]
    return {"header": header, "rows": data[1:rows + 1], "numeric": numeric, "guess": guess, "n_rows": len(data) - 1}


def _check_mapping(m) -> dict:
    """A client column mapping: {label: str, channels: [str], segment?: str, time?: str}."""
    if not isinstance(m, dict):
        raise DataError("mapping must be an object {label, channels, segment, time}")
    for k in ("label", "segment", "time"):
        if m.get(k) is not None and not isinstance(m[k], str):
            raise DataError(f"mapping.{k} must be a column name")
    ch = m.get("channels")
    if ch is not None and not (isinstance(ch, list) and all(isinstance(c, str) for c in ch)):
        raise DataError("mapping.channels must be a list of column names")
    if ch is not None and len(ch) > MAX_COLUMNS:
        raise DataError(f"at most {MAX_COLUMNS} channel columns")
    return m


def _parse_csv(src, header_map, regression: bool, anomaly: bool):
    """Stream the rows of a mapped CSV into compact arrays: channel values (float32), label / segment codes (int32,
    with their names) or float labels, times. Memory stays near the size of the numbers, not of Python rows."""
    header, chans, li, si, ti = header_map
    chunks, buf, n = [], [], 0
    lab_codes, lab_vals, lab_names, lab_idx = [], [], [], {}
    seg_codes, seg_names, seg_idx = [], [], {}
    times = []
    width = len(header)
    rows = _csv_rows(src)
    next(rows, None)                                   # header
    line = 1
    for row in rows:
        line += 1
        if not row or not any(c.strip() for c in row):
            continue                                   # blank line
        if len(row) < width:
            raise DataError(f"row {line} has {len(row)} fields, header has {width}")
        try:
            buf.append([float(row[i]) for i in chans])
            if ti is not None:
                times.append(float(row[ti]))
        except ValueError:
            raise DataError(f"row {line}: a channel or time value is not numeric") from None
        lab = row[li].strip()
        if regression:
            try:
                lab_vals.append(float(lab))
            except ValueError:
                raise DataError("regression labels must be numeric") from None
        else:
            if anomaly:
                lab = "normal" if lab.lower() in ("normal", "0", "ok", "healthy") else "anomaly"
            k = lab_idx.get(lab)
            if k is None:
                if len(lab_names) >= MAX_RAW_LABELS:
                    raise DataError(f"more than {MAX_RAW_LABELS:,} different labels: is the label column right?")
                k = lab_idx[lab] = len(lab_names)
                lab_names.append(lab)
            lab_codes.append(k)
        sg = row[si] if si is not None else ""
        k = seg_idx.get(sg)
        if k is None:
            k = seg_idx[sg] = len(seg_names)
            seg_names.append(sg)
        seg_codes.append(k)
        n += 1
        if n * len(chans) > MAX_VALUES:
            raise DataError(f"more than {MAX_VALUES:,} values: too large to import (split the file)")
        if len(buf) >= 65536:
            chunks.append(np.asarray(buf, np.float32).reshape(-1, len(chans)))
            buf = []
    if buf:
        chunks.append(np.asarray(buf, np.float32).reshape(-1, len(chans)))
    arr = np.concatenate(chunks) if chunks else np.zeros((0, len(chans)), np.float32)
    lab = np.asarray(lab_vals, np.float64) if regression else np.asarray(lab_codes, np.int32)
    return arr, lab, lab_names, np.asarray(seg_codes, np.int32), seg_names, times


def from_csv_bytes(raw, template: dict, name: str, window: int | None = None, hop: int | None = None,
                   mapping: dict | None = None, licence: str | None = None) -> dict:
    """raw: the file's bytes, or the path of a staged upload (read incrementally)."""
    task = template["task"]
    if template["input"]["kind"] in ("image",):
        raise DataError("this model type takes 2-D frames; upload an NPZ with X [N, 1, H, W] and y [N]")
    first = next(_csv_rows(raw), None)
    if not first:
        raise DataError("CSV has no data rows")
    header = [h.strip() for h in first]
    m = _check_mapping(mapping) if mapping else csv_preview(raw)["guess"]
    if not m.get("label") or m["label"] not in header:
        raise DataError("choose the label column (a 'label' column, or map one)")
    missing = [c for c in m.get("channels") or [] if c not in header]
    if missing or not m.get("channels"):
        raise DataError(f"channel columns not found: {missing or 'none selected'}")
    li = header.index(m["label"])
    si = header.index(m["segment"]) if m.get("segment") in header else None
    ti = header.index(m["time"]) if m.get("time") in header else None
    chans = [header.index(c) for c in m["channels"]]
    regression = task == "regression"
    data, labs, lab_names, segs, seg_names, times = _parse_csv(raw, (header, chans, li, si, ti), regression,
                                                               task == "anomaly")
    if len(data) < 2:
        raise DataError("CSV has no data rows")
    fe = template.get("frontend")
    window = int(window or (fe or {}).get("raw_length") or template.get("window") or 128)
    hop = int(hop or template.get("hop") or window // 2)
    if not np.isfinite(data).all():
        raise DataError("some channel values are NaN or infinite: clean the recording")
    Xs, ys, gs, starts = _windows(data, labs, segs, window, hop, regression)
    if not regression:
        ys = [lab_names[k] for k in ys]
    gs = [seg_names[k] for k in gs]
    if len(Xs) < 10:
        raise DataError(f"only {len(Xs)} windows of {window} samples; provide longer recordings or a shorter window")
    raw_stats = None
    if len(times) > 2:
        dt = np.diff(np.asarray(times))
        dt = dt[dt > 0]
        if len(dt):
            raw_stats = {"sample_period": float(np.median(dt)),
                         "sample_period_jitter": float(np.std(dt) / max(np.median(dt), 1e-12))}
    X = np.array(Xs, np.float32)[:, :, None, :]
    if regression:
        y, labels = np.array(ys, np.float32), template["labels"]
    else:
        labels = sorted(set(ys), key=lambda v: (v != "normal", v)) if task == "anomaly" else sorted(set(ys))
        if len(labels) > MAX_CLASSES:
            raise DataError(f"{len(labels):,} classes: at most {MAX_CLASSES:,} (is the label column right?)")
        index = {v: i for i, v in enumerate(labels)}
        y = np.array([index[v] for v in ys])
    expected = (template.get("input") or {}).get("channels")
    warn = [f"{len(m['channels'])} channel columns mapped, the model type was designed for {expected}"] \
        if expected and not fe and len(m["channels"]) != expected else []
    if si is not None:
        groups = np.array(gs)
    else:                  # one continuous recording: overlapping windows must not land in both train and test
        groups = block_groups(starts, window)
        warn.append(f"no segment column: the file is treated as one recording and split in contiguous blocks of "
                    f"{BLOCK_WINDOWS * window} samples (overlapping windows stay together); map a segment / recording "
                    "column if it holds several recordings")
    meta = {"source": "csv", "name": name, "template": template["id"], "task": task, "warnings": warn,
            "channel_names": list(m["channels"]), "window": window, "hop": hop, "mapping": m,
            "licence": licence, "_raw_stats": raw_stats}
    return _save(X, y, labels, meta, groups, template)


def _npz_guard(zf: zipfile.ZipFile):
    """Refuse decompression bombs and hostile arrays before numpy inflates anything: the declared uncompressed size
    of every member, and the header of every .npy member (whatever its name: np.load reads any member with the
    .npy magic): element count, byte size, no object (pickle) dtype, a bounded `labels` array."""
    infos = zf.infolist()
    if len(infos) > MAX_NPZ_MEMBERS:
        raise DataError(f"the .npz holds {len(infos):,} files: at most {MAX_NPZ_MEMBERS}")
    total, values = 0, 0
    for info in infos:
        total += info.file_size
        if total > MAX_VALUES * 4 + 4096 * len(infos):   # decoded bytes: the float32 budget (+ headers)
            raise DataError("the arrays in this .npz are too large to import here (ask for a worker import)")
        try:
            with zf.open(info) as f:
                if f.read(6) != b"\x93NUMPY":
                    continue
            with zf.open(info) as f:
                ver = np.lib.format.read_magic(f)
                if ver == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                elif ver == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(f)
                else:
                    raise DataError(f"{info.filename}: unsupported .npy version {ver}")
        except DataError:
            raise
        except (ValueError, TypeError, SyntaxError) + _ZIP_ERRORS as e:
            raise DataError(f"{clean_name(info.filename)}: not a readable array ({type(e).__name__})") from None
        if dtype.hasobject:
            raise DataError(f"{clean_name(info.filename)}: object arrays (pickle) are refused")
        count = int(np.prod(shape, dtype=np.int64)) if shape else 1
        if count > MAX_VALUES or count * max(1, dtype.itemsize) > MAX_VALUES * 4:
            raise DataError(f"{clean_name(info.filename)} has {count:,} values: too large")
        if info.filename.removesuffix(".npy") == "labels" and count > MAX_CLASSES:
            raise DataError(f"labels holds {count:,} names: at most {MAX_CLASSES:,} classes")
        values += count
        if values > MAX_VALUES:
            raise DataError(f"the arrays hold more than {MAX_VALUES:,} values: too large to import here")


def from_npz_bytes(raw, template: dict, name: str, licence: str | None = None) -> dict:
    """raw: the file's bytes or the path of a staged upload."""
    zf = _zip(raw, ".npz")
    try:
        _npz_guard(zf)
    finally:
        close_zip(zf)
    try:
        z = np.load(io.BytesIO(raw) if _is_bytes(raw) else raw, allow_pickle=False)
    except Exception:
        raise DataError("not a readable .npz (pickled objects are refused)") from None
    with z:
        if "X" not in z or "y" not in z:
            raise DataError("NPZ needs arrays X and y")
        try:                               # arrays load lazily: a pickled array is refused here
            X = np.asarray(z["X"], np.float32)
            y = np.asarray(z["y"])
            names = [str(s) for s in np.asarray(z["labels"]).reshape(-1)] if "labels" in z else None
            groups = np.asarray(z["groups"]) if "groups" in z else None
        except (ValueError, TypeError, MemoryError) + _ZIP_ERRORS:
            raise DataError("NPZ arrays must be readable numeric arrays (pickled objects are refused)") from None
    if X.ndim == 2:
        X = X[:, None, None, :]
    elif X.ndim == 3:
        X = X[:, :, None, :]
    elif X.ndim != 4:
        raise DataError("X must be [N, T], [N, C, T] or [N, C, H, W]")
    if y.ndim != 1:
        raise DataError(f"y must be one label per window, shape [N]; got {list(y.shape)}")
    if groups is not None and groups.ndim != 1:
        raise DataError("groups must be one entry per window, shape [N]")
    if len(X) != len(y) or (groups is not None and len(groups) != len(y)):
        raise DataError("X, y (and groups) have different lengths")
    _check_arrays(X, y)
    task = template["task"]
    try:
        y, labels = _npz_labels(y, names, task, template)
    except (ValueError, TypeError) as e:
        raise DataError(f"labels: {e}") from None
    return _save(X, y, labels, {"source": "npz", "name": name, "template": template["id"], "task": task,
                                "licence": licence}, groups, template)


def _npz_labels(y, names, task, template):
    if task == "regression":
        return y.astype(np.float32), template["labels"]
    if names:
        if len(names) > MAX_CLASSES:
            raise ValueError(f"{len(names):,} names: at most {MAX_CLASSES:,} classes")
        if y.dtype.kind not in "iu":
            raise ValueError("with a `labels` array, y must hold class indices")
        if len(y) and (y.min() < 0 or y.max() >= len(names)):
            raise ValueError(f"class indices must be in 0..{len(names) - 1}")
        return y.astype(int), names
    if y.dtype.kind in "iu":
        if len(y) and y.min() < 0:
            raise ValueError("class indices must be >= 0")
        if len(y) and int(y.max()) >= MAX_CLASSES:
            raise ValueError(f"class index {int(y.max()):,}: at most {MAX_CLASSES:,} classes (indices 0..N-1, "
                             "or give a `labels` array)")
        return y.astype(int), [str(i) for i in range(int(y.max()) + 1)]
    strs = [str(v) for v in y]
    labels = sorted(set(strs))
    if len(labels) > MAX_CLASSES:
        raise ValueError(f"{len(labels):,} different labels: at most {MAX_CLASSES:,} classes")
    index = {v: i for i, v in enumerate(labels)}
    return np.array([index[v] for v in strs]), labels


SPEAKER = re.compile(r"^([0-9a-f]{8})_nohash_", re.I)     # Speech Commands naming: <speaker>_nohash_<n>.wav


def from_wav_zip(raw, template: dict, name: str, licence: str | None = None) -> dict:
    """ZIP of <label>/<file>.wav (16-bit PCM mono). Clips are trimmed/zero-padded to the front end's raw length.
    Groups: the speaker id in Speech Commands names, else the file name."""
    fe = template.get("frontend")
    if not fe:
        raise DataError("WAV folders are accepted by model types with an audio front end (e.g. keyword spotting)")
    zf = _zip(raw, ".zip")
    try:
        return _wav_zip(zf, fe, template, name, licence)
    finally:
        close_zip(zf)


def _wav_zip(zf, fe, template, name, licence):
    L = int(fe["raw_length"])
    n_wav = sum(1 for i in zf.infolist() if not i.is_dir() and i.filename.lower().endswith(".wav"))
    if n_wav * L > MAX_VALUES:                        # every clip becomes L float32 samples
        raise DataError(f"{n_wav:,} WAV files x {L} samples is more than {MAX_VALUES:,} values: too large to import "
                        "here (split the archive)")
    Xs, labs, gs, rates = [], [], [], set()
    for info in zf.infolist():
        if info.is_dir() or not info.filename.lower().endswith(".wav") or "/" not in info.filename.strip("/"):
            continue
        parts = info.filename.strip("/").split("/")
        label, fname = parts[-2], parts[-1]
        if label.startswith("_") or label.startswith("."):
            continue
        if info.file_size > 50 * 1024 * 1024:
            raise DataError(f"{info.filename} is larger than 50 MB")
        try:
            with zf.open(info) as f, wave.open(f) as w:
                if w.getsampwidth() != 2 or w.getnchannels() != 1:
                    raise DataError(f"{info.filename}: need 16-bit mono PCM")
                rates.add(w.getframerate())
                a = np.frombuffer(w.readframes(min(w.getnframes(), L)), dtype="<i2").astype(np.float32) / 32768.0
        except DataError:
            raise
        except (wave.Error, ValueError) + _ZIP_ERRORS as e:
            raise DataError(f"{clean_name(info.filename)}: not a valid WAV file ({type(e).__name__})") from None
        a = a[:L] if len(a) >= L else np.pad(a, (0, L - len(a)))
        Xs.append(a)
        labs.append(label)
        mm = SPEAKER.match(fname)
        gs.append(mm.group(1) if mm else fname)
    if len(Xs) < 10:
        raise DataError("found fewer than 10 WAV files in <label>/<file>.wav folders")
    if rates != {int(fe["sample_rate"])}:
        raise DataError(f"sample rate {sorted(rates)} Hz; this model type expects {fe['sample_rate']} Hz")
    labels = sorted(set(labs))
    if len(labels) > MAX_CLASSES:
        raise DataError(f"{len(labels):,} label folders: at most {MAX_CLASSES:,} classes")
    index = {v: i for i, v in enumerate(labels)}
    X = np.array(Xs, np.float32)[:, None, None, :]
    y = np.array([index[v] for v in labs])
    return _save(X, y, labels, {"source": "wav-zip", "name": name, "template": template["id"],
                                "task": template["task"], "licence": licence}, np.array(gs), template)


def ingest_bytes(raw, filename: str, template: dict, **kw) -> dict:
    """raw: the file's bytes, or the path of a staged upload (parsed incrementally: a worker importing a 2 GB file
    does not hold it, nor its rows as Python objects, in memory)."""
    size = len(raw) if _is_bytes(raw) else Path(raw).stat().st_size
    if size > config.MAX_UPLOAD_BYTES:
        raise DataError("file too large")
    low = str(filename or "").strip().lower()          # the type comes from the real extension
    filename = clean_name(filename, "upload")
    lic = kw.get("licence")
    if low.endswith(".npz"):
        return from_npz_bytes(raw, template, filename, lic)
    if low.endswith(".zip"):
        return from_wav_zip(raw, template, filename, lic)
    if low.endswith((".csv", ".txt")):
        return from_csv_bytes(raw, template, filename, kw.get("window"), kw.get("hop"), kw.get("mapping"), lic)
    raise DataError("supported files: .csv (time series), .npz (arrays), .zip (label folders of WAV files)")


def safe_fetch(url: str, limit: int, dest: Path | None = None):
    """HTTPS GET that cannot reach internal services: the host must resolve only to public addresses, the
    connection goes to the address that was checked (no DNS rebinding), redirects are refused. The body is
    streamed to `dest` (a file, constant memory; returns dest) or, without it, returned as bytes."""
    import http.client
    import socket
    import ssl
    from urllib.parse import urlsplit

    u = urlsplit(url)
    if u.scheme != "https" or not u.hostname:
        raise DataError("only https:// URLs are accepted")
    if u.port not in (None, 443):
        raise DataError("only the standard HTTPS port is allowed")
    try:
        infos = socket.getaddrinfo(u.hostname, 443, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise DataError("the host name does not resolve") from None
    addrs = {i[4][0] for i in infos}
    for a in addrs:
        if not public_address(a):
            raise DataError("the URL points to a private or reserved network address")
    ip = sorted(addrs)[0]
    ctx = ssl.create_default_context()

    class _Pinned(http.client.HTTPSConnection):
        def connect(self):
            sock = socket.create_connection((ip, 443), timeout=60)
            self.sock = ctx.wrap_socket(sock, server_hostname=u.hostname)

    conn = _Pinned(u.hostname, 443, timeout=120, context=ctx)
    watch = Deadline(conn, FETCH_DEADLINE_S)
    try:
        with watch:
            conn.request("GET", (u.path or "/") + (f"?{u.query}" if u.query else ""),
                         headers={"User-Agent": "sai-platform-ingest/0.3", "Host": u.hostname})
            watch.track()
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                raise DataError("the URL redirects; give the final https:// address of the file")
            if resp.status != 200:
                raise DataError(f"download failed: HTTP {resp.status}")
            if dest is None:
                raw = resp.read(limit + 1)
                total = len(raw)
            else:
                total = 0
                with open(dest, "wb") as f:
                    while total <= limit:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        total += len(chunk)
                        f.write(chunk)
        if watch.expired:                     # the socket was shut down under a read: not a complete file
            raise DataError(f"download took longer than {FETCH_DEADLINE_S:g} s")
    except (OSError, http.client.HTTPException) as e:
        if dest is not None:
            Path(dest).unlink(missing_ok=True)
        if watch.expired:
            raise DataError(f"download took longer than {FETCH_DEADLINE_S:g} s") from None
        raise DataError(f"download failed: {type(e).__name__}") from None
    except DataError:
        if dest is not None:
            Path(dest).unlink(missing_ok=True)
        raise
    finally:
        conn.close()
    if total > limit:
        if dest is not None:
            Path(dest).unlink(missing_ok=True)
        raise DataError("file too large")
    return raw if dest is None else dest


def url_name(url: str) -> str:
    return url.rstrip("/").rsplit("/", 1)[-1].split("?")[0] or "download.csv"


def stage_url(url: str) -> Path:
    """Download a URL into uploads/ (streamed: constant memory). The caller ingests it inline when small, else
    hands it to an `ingest` job, and removes it."""
    dst = config.DATA_DIR / "uploads" / f"ingest_{uuid.uuid4().hex}"
    return safe_fetch(url, config.MAX_UPLOAD_BYTES, dst)


def ingest_url(url: str, template: dict, **kw) -> dict:
    """Small files only (up to config.INLINE_INGEST_BYTES); larger ones go through stage_url + an ingest job."""
    staged = stage_url(url)
    try:
        if staged.stat().st_size > config.INLINE_INGEST_BYTES:
            raise DataError("file too large to parse inline; it is imported by a worker job")
        raw = staged.read_bytes()
    finally:
        staged.unlink(missing_ok=True)
    return ingest_bytes(raw, url_name(url), template, **kw)


# ---- time series for forecasting -------------------------------------------------------------------------------
# A forecasting dataset is long format: one row per (series, time) with a numeric value. It is stored as
# series.npz (series id, time, value) with meta kind "series"; it never becomes windows (the AutoML engine builds
# rolling-origin backtests from it, and the sealed test is the last horizon of every series).
SERIES_COLS = ("series", "id", "entity", "unique_id", "item", "sensor", "machine")
VALUE_COLS = ("value", "y", "target", "reading", "load", "demand")
LABEL_COLS = ("anomaly", "is_anomaly", "label", "fault", "alarm")
MAX_SERIES_POINTS = 5_000_000


def _parse_time(vals: list[str]) -> np.ndarray:
    try:
        return np.array([float(v) for v in vals])
    except ValueError:
        pass
    from datetime import datetime
    out = []
    for v in vals:
        try:
            out.append(datetime.fromisoformat(v.strip().replace("Z", "+00:00")).timestamp())
        except ValueError:
            raise DataError(f"time value {v!r} is neither a number nor an ISO date") from None
    return np.array(out)


def save_series(series: np.ndarray, t: np.ndarray, y: np.ndarray, meta: dict, label: np.ndarray | None = None) -> dict:
    """label (optional): 1 where a sample is a known anomaly, 0 elsewhere; used only to score alarms on the sealed
    test, never to train or calibrate."""
    series = np.asarray([str(s) for s in series])
    t, y = np.asarray(t, np.float64), np.asarray(y, np.float64)
    if not (len(series) == len(t) == len(y)) or len(y) == 0:
        raise DataError("series, time and value columns must have the same, non-zero length")
    if len(y) > MAX_SERIES_POINTS:
        raise DataError(f"{len(y):,} points: at most {MAX_SERIES_POINTS:,} per dataset")
    if not np.isfinite(y).all() or not np.isfinite(t).all():
        raise DataError("some values or times are missing / not finite: fill or drop those rows")
    order = np.lexsort((t, series))
    series, t, y = series[order], t[order], y[order]
    if label is not None:
        label = (np.asarray(label, np.float64) > 0).astype(np.int8)[order]
    ids, first, counts = np.unique(series, return_index=True, return_counts=True)
    if counts.min() < 8:
        raise DataError(f"series {ids[counts.argmin()]!r} has only {counts.min()} points: at least 8 per series")
    same = (series[1:] == series[:-1]) & (t[1:] == t[:-1])       # sorted by (series, time): one vectorised pass
    dup = int(len(np.unique(series[1:][same]))) if same.any() else 0
    if dup:
        raise DataError(f"{dup} series have repeated time stamps: one value per (series, time)")
    lic = meta.get("licence") or ("synthetic" if meta.get("synthetic") else "unknown")
    if lic not in LICENCES:
        raise DataError(f"licence must be one of {', '.join(LICENCES)}")
    steps = [float(np.median(np.diff(t[a:a + n]))) for a, n in zip(first[:50], counts[:50])]
    if "name" in meta:
        meta["name"] = clean_name(meta["name"])
    out = {}

    def write(d, did):
        np.savez_compressed(d / "series.npz", series=series, t=t, y=y,
                            **({"label": label} if label is not None else {}))
        out.update({**meta, "id": did, "kind": "series", "task": "forecasting", "licence": lic,
                    "commercial_use": LICENCES[lic]["commercial"], "n": int(len(y)), "n_series": int(len(ids)),
                    "min_length": int(counts.min()), "max_length": int(counts.max()),
                    "median_step": float(np.median(steps)), "shape": None, "labels": [],
                    "warnings": meta.get("warnings", []),
                    "anomaly_labels": int(label.sum()) if label is not None else None})
        (d / "meta.json").write_text(json.dumps(out, indent=1))

    _commit(write)
    return out


def load_series(did: str) -> tuple[dict, dict]:
    d = _local(did)
    if not (d / "series.npz").exists():
        raise DataError(f"dataset {did} is not a time-series dataset")

    def read():
        with np.load(d / "series.npz", allow_pickle=False) as z:
            cols = {"series": z["series"].astype(object), "t": z["t"], "y": z["y"]}
            lab = z["label"] if "label" in z else None
        return cols, lab, json.loads((d / "meta.json").read_text())
    cols, lab, meta = _reading(did, read)
    if lab is not None:
        meta["_label"] = lab                      # known anomalies: alarm scoring only (never in the handle)
    return cols, meta


def from_series_csv(raw, name: str, licence: str = "unknown", series_col: str | None = None,
                    time_col: str | None = None, value_col: str | None = None) -> dict:
    """Long-format CSV (one row per series and time) -> a forecasting dataset. Columns are named explicitly or
    guessed: series id (optional: one series), time (number or ISO date), value. raw: bytes or a staged file;
    reading stops as soon as the file has more than MAX_SERIES_POINTS rows."""
    rows = []
    for r in _csv_rows(raw):
        if r and any(c.strip() for c in r):
            rows.append(r)
            if len(rows) > MAX_SERIES_POINTS + 1:
                raise DataError(f"more than {MAX_SERIES_POINTS:,} rows: at most {MAX_SERIES_POINTS:,} points per dataset")
    if len(rows) < 9:
        raise DataError("the CSV needs a header and at least 8 rows")
    head = [h.strip() for h in rows[0]]
    low = [h.lower() for h in head]

    def pick(given, names, what, required=True):
        if given:
            if given not in head:
                raise DataError(f"no column {given!r} ({what}); columns: {', '.join(head)}")
            return head.index(given)
        for nm in names:
            if nm in low:
                return low.index(nm)
        if required:
            raise DataError(f"cannot tell which column is the {what}; name it (columns: {', '.join(head)})")
        return None
    si = pick(series_col, SERIES_COLS, "series id", required=False)
    ti = pick(time_col, TIME, "time")
    vi = pick(value_col, VALUE_COLS, "value")
    body = [r for r in rows[1:] if r and any(c.strip() for c in r)]
    try:
        y = np.array([float(r[vi]) for r in body])
    except (ValueError, IndexError):
        raise DataError(f"column {head[vi]!r} must be numeric on every row") from None
    t = _parse_time([r[ti] for r in body])
    s = np.array([r[si].strip() for r in body] if si is not None else ["s0"] * len(body))
    li = pick(None, LABEL_COLS, "anomaly label", required=False)
    lab = None
    if li is not None and li not in (si, ti, vi):
        try:
            lab = np.array([float(r[li] or 0) for r in body])
        except (ValueError, IndexError):
            raise DataError(f"column {head[li]!r} (anomaly labels) must be 0 / 1") from None
    return save_series(s, t, y, {"name": name, "source": "upload (time series)", "licence": licence,
                                  "columns": {"series": head[si] if si is not None else None, "time": head[ti],
                                              "value": head[vi], "anomaly": head[li] if lab is not None else None}},
                       lab)


def series_demo(n_series: int = 12, length: int = 144, season: int = 12, seed: int = 7,
                anomalies: bool = True) -> dict:
    """Synthetic monthly-like series: level, trend, season and noise differing per series (some with no season).
    anomalies: one labelled spike in the last 12 samples of every other series (to try the alarms).
    Sizes are clamped before anything is generated: series x length <= MAX_SERIES_POINTS, season >= 1."""
    n_series = max(1, min(int(n_series), 1000))
    length = max(16, min(int(length), MAX_SERIES_POINTS // n_series))
    season = max(1, min(int(season), length))
    rng = np.random.default_rng(seed)
    s, t, y, lab = [], [], [], []
    for k in range(n_series):
        lvl, tr = rng.uniform(50, 500), rng.uniform(-0.3, 1.0)
        amp = rng.uniform(0, 0.25) * lvl if k % 3 else 0.0
        e = rng.normal(0, 0.03 * lvl, length)
        v = lvl + tr * np.arange(length) + amp * np.sin(2 * np.pi * (np.arange(length) + k) / season) + e
        lb = np.zeros(length)
        if anomalies and k % 2 == 0:
            i = length - 1 - int(rng.integers(2, 10))
            v[i] += 0.4 * lvl
            lb[i] = 1
        s += [f"s{k:02d}"] * length
        t += list(range(length))
        y += v.tolist()
        lab += lb.tolist()
    return save_series(np.array(s), np.array(t, float), np.array(y), {
        "name": f"Synthetic demo - {n_series} seasonal series", "source": "synthetic", "synthetic": True,
        "season_hint": season}, np.array(lab) if anomalies else None)
