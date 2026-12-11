# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Image anomaly detection on pretrained CNN features (research baselines; not deployable on an MCU).

  patchcore   Roth et al., 2022: locally aggregated layer-1 + layer-2 features of an ImageNet ResNet-18; memory bank
              of normal patch embeddings reduced by a greedy coreset; score = the largest nearest-neighbour distance
              over the frame's patches.
  padim       Defard et al., 2021: the same embeddings (a fixed random subset of channels); a Gaussian per patch
              position with shrinkage; score = the largest Mahalanobis distance.

The backbone is the first two stages of torchvision's ResNet-18 (weights resnet18-f37072fd.pth, downloaded once,
SHA-256 prefix checked, loaded with weights_only), rebuilt here in plain PyTorch so torchvision is not needed.
Frames are standardized, mapped to 3 channels (repeated / first three) and upsampled 4x."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from .base import Unsupported, file_hash, read_meta, write_meta

WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHTS_SHA_PREFIX = "f37072fd"
LICENCE = "ResNet-18 ImageNet weights from torchvision (BSD-3-Clause code; ImageNet terms of access apply)"


def _offline() -> bool:
    import os
    return any(os.environ.get(k, "").strip().lower() in ("1", "true", "yes")
               for k in ("SAI_AUTOML_OFFLINE", "HF_HUB_OFFLINE"))


def _cached() -> Path:
    from ..public import cache_dir
    return cache_dir() / "resnet18-f37072fd.pth"


def _sha_ok(raw: bytes) -> bool:
    return hashlib.sha256(raw).hexdigest().startswith(WEIGHTS_SHA_PREFIX)


def weights_path() -> Path:
    """The cached ResNet-18 weights, downloaded once. The cache file is written atomically (another worker never
    reads half a file) and a cached file that fails its checksum (a crash mid-write before this round, disk
    corruption) is dropped and fetched again instead of blocking the family for good. Offline (no cache and
    SAI_AUTOML_OFFLINE / HF_HUB_OFFLINE set, or the download fails), the candidate fails with that reason."""
    import os
    f = _cached()
    if f.exists():
        if _sha_ok(f.read_bytes()):
            return f
        f.unlink(missing_ok=True)
    if _offline():
        raise Unsupported("blocked: the pretrained ResNet-18 weights are not cached and downloads are off "
                          "(SAI_AUTOML_OFFLINE / HF_HUB_OFFLINE)")
    from ..public import fetch
    try:
        raw, sha = fetch(WEIGHTS_URL)
    except Exception as e:                    # noqa: BLE001 - network of any kind: a clean, typed reason
        raise Unsupported(f"blocked: the pretrained ResNet-18 weights could not be downloaded ({type(e).__name__}: "
                          f"{str(e)[:200]})") from None
    if not sha.startswith(WEIGHTS_SHA_PREFIX):
        raise RuntimeError("ResNet-18 weights checksum mismatch")
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    tmp.replace(f)
    return f


def backbone():
    """ResNet-18 stem + layer1 + layer2 with the torchvision state-dict names; frozen, eval mode."""
    import torch
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(cout)
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)) \
                if stride != 1 or cin != cout else None

        def forward(self, x):
            r = x if self.downsample is None else self.downsample(x)
            h = torch.relu(self.bn1(self.conv1(x)))
            return torch.relu(self.bn2(self.conv2(h)) + r)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.maxpool = nn.MaxPool2d(3, 2, 1)
            self.layer1 = nn.Sequential(Block(64, 64, 1), Block(64, 64, 1))
            self.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128, 1))

        def forward(self, x):
            x = self.maxpool(torch.relu(self.bn1(self.conv1(x))))
            f1 = self.layer1(x)
            return f1, self.layer2(f1)

    net = Net()
    sd = torch.load(weights_path(), map_location="cpu", weights_only=True)
    keep = {k: v for k, v in sd.items() if k.split(".")[0] in ("conv1", "bn1", "layer1", "layer2")}
    missing, unexpected = net.load_state_dict(keep, strict=False)
    if [m for m in missing if not m.endswith("num_batches_tracked")] or unexpected:
        raise RuntimeError(f"ResNet-18 weights do not match the backbone: {missing[:3]} {unexpected[:3]}")
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()


def embed(net, X: np.ndarray, batch: int = 64) -> np.ndarray:
    """Frames [N, C, H, W] -> patch embeddings [N, 192, h, w] (layer1 + upsampled layer2, 3x3 average)."""
    import torch
    F = torch.nn.functional
    X = np.asarray(X, np.float32)
    if X.ndim != 4:
        raise Unsupported("pretrained image anomaly models read frames [N, C, H, W]")
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.from_numpy(X[i:i + batch])
            x = x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else (x[:, :3] if x.shape[1] >= 3 else
                                                                torch.cat([x, x[:, :1]], 1)[:, :3])
            x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)
            f1, f2 = net(x)
            f2 = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
            e = F.avg_pool2d(torch.cat([f1, f2], 1), 3, 1, 1)
            out.append(e.numpy())
    return np.concatenate(out)


def coreset(P: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Greedy k-center coreset (on a random 64-d projection, as in PatchCore)."""
    rng = np.random.default_rng(seed)
    if len(P) <= k:
        return P
    proj = P @ rng.normal(size=(P.shape[1], 64)) / 8.0
    sel = [int(rng.integers(len(P)))]
    d = np.linalg.norm(proj - proj[sel[0]], axis=1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        sel.append(j)
        d = np.minimum(d, np.linalg.norm(proj - proj[j], axis=1))
    return P[sel]


class PretrainedAnomaly:
    def __init__(self, family: str):
        if family not in ("patchcore", "padim"):
            raise Unsupported(f"unknown pretrained anomaly family {family}")
        self.family, self.state, self._net = family, None, None

    def net(self):
        if self._net is None:
            self._net = backbone()
        return self._net

    def fit(self, train, valid, config: dict, budget: dict, callbacks=None) -> dict:
        t0 = time.time()
        E = embed(self.net(), train[0])                      # [N, D, h, w]
        N, D, h, w = E.shape
        seed = int(budget.get("seed", 0))
        if self.family == "patchcore":
            P = E.transpose(0, 2, 3, 1).reshape(-1, D)
            k = max(16, min(int(len(P) * float(config.get("coreset", 0.1))), 4000))
            self.state = {"bank": coreset(P, k, seed).astype(np.float32)}
        else:
            idx = np.sort(np.random.default_rng(seed).choice(D, min(int(config.get("dims", 64)), D), replace=False))
            Z = E[:, idx].transpose(2, 3, 0, 1).reshape(h * w, N, -1)            # [pos, N, d]
            mu = Z.mean(1)
            d = Z.shape[2]
            inv = np.empty((h * w, d, d), np.float32)
            shrink = float(config.get("shrinkage", 0.01))
            for p in range(h * w):
                C = np.cov(Z[p], rowvar=False) if N > 1 else np.eye(d)
                C = (1 - shrink) * C + shrink * np.trace(C) / d * np.eye(d) + 1e-5 * np.eye(d)
                inv[p] = np.linalg.inv(C)
            self.state = {"idx": idx, "mu": mu.astype(np.float32), "inv": inv}
        if callbacks:
            callbacks(step=1, fidelity=1.0)
        return {"params": None, "fit_seconds": time.time() - t0}

    def score(self, X) -> np.ndarray:
        import torch
        E = embed(self.net(), X)
        N, D, h, w = E.shape
        if self.family == "patchcore":
            bank = torch.from_numpy(self.state["bank"])
            P = torch.from_numpy(E.transpose(0, 2, 3, 1).reshape(N, h * w, D).astype(np.float32))
            return np.array([float(torch.cdist(P[i], bank).min(1).values.max()) for i in range(N)])
        Z = E[:, self.state["idx"]].transpose(0, 2, 3, 1).reshape(N, h * w, -1) - self.state["mu"][None]
        return np.einsum("npd,pde,npe->np", Z, self.state["inv"], Z).max(1)

    def predict(self, X, *, output_kind: str = "auto"):
        if output_kind == "probabilities":
            raise Unsupported("an anomaly detector returns scores, not probabilities")
        return self.score(X).astype(np.float64)

    def save(self, path: Path) -> dict:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.savez(path / "state.npz", **self.state)
        meta = {"adapter": "pretrained_anomaly", "family": self.family, "backbone": LICENCE,
                "weights_sha256_prefix": WEIGHTS_SHA_PREFIX, "sha256": file_hash(path / "state.npz")}
        write_meta(path, meta)
        return meta

    def load(self, path: Path):
        meta = read_meta(path)
        if file_hash(Path(path) / "state.npz") != meta["sha256"]:
            raise RuntimeError("checkpoint hash mismatch; refusing to load it")
        with np.load(Path(path) / "state.npz", allow_pickle=False) as z:
            self.state = {k: z[k] for k in z.files}


def available() -> str | None:
    """None when the family can run; otherwise the reason (a registry `check`: the candidate is then SKIPPED with
    it instead of failing every trial). Offline without cached weights is such a reason."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return "blocked: install torch"
    try:
        if not _cached().exists() and _offline():
            return ("blocked: the pretrained ResNet-18 weights are not cached and downloads are off "
                    "(SAI_AUTOML_OFFLINE / HF_HUB_OFFLINE)")
    except OSError as e:                      # cache directory not writable
        return f"blocked: weights cache unavailable ({e})"
    return None

