# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Anomaly-detection adapters (roadmap N6): fitted on *normal* examples only, they return an anomaly score
(higher = more anomalous). The decision threshold is not learned here: it is calibrated by the trial on held-out
normal examples (conformal quantile at the target false-alarm rate, roadmap N7).

  robust_z            median / MAD per feature, score = max |z|   (window features or tabular features)
  pca                 reconstruction error after projecting on the principal subspace
  isolation_forest    scikit-learn IsolationForest (negated score_samples)
  one_class_svm       scikit-learn OneClassSVM (negated decision function)
  reconstruction_ae   PyTorch autoencoder: 1-D conv encoder + dense decoder on raw windows (SAI Core can compile it:
                      the platform's anomaly packages compute the same reconstruction score on the MCU), or a dense
                      autoencoder on tabular features
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

from .base import Unsupported, file_hash, read_meta, write_meta


def _patch_stats(X: np.ndarray, grid: int) -> np.ndarray:
    """Frames [N, C, H, W] -> per grid cell: mean, std, max, mean gradient of each channel -> [N, grid*grid, 4C]."""
    N, C, H, W = X.shape
    gh, gw = min(grid, H), min(grid, W)
    hb, wb = np.linspace(0, H, gh + 1).astype(int), np.linspace(0, W, gw + 1).astype(int)
    cells = []
    for i in range(gh):
        for j in range(gw):
            p = X[:, :, hb[i]:hb[i + 1], wb[j]:wb[j + 1]]
            g = np.abs(np.diff(p, axis=2)).mean((2, 3)) if p.shape[2] > 1 else np.zeros((N, C))
            cells.append(np.concatenate([p.mean((2, 3)), p.std((2, 3)), p.max((2, 3)), g], 1))
    return np.stack(cells, 1)


class ClassicalAnomaly:
    def __init__(self, family: str):
        self.family = family
        self.state = None

    def fit(self, train, valid, config: dict, budget: dict, callbacks=None) -> dict:
        X = np.asarray(train[0], np.float64)
        if len(X) < 4:
            raise ValueError("fewer than 4 normal training examples")
        f = self.family
        if f == "patch_gaussian" and X.ndim != 4:
            raise Unsupported("patch_gaussian reads frames [N, C, H, W]")
        if f == "robust_z":
            med = np.median(X, 0)
            mad = np.median(np.abs(X - med), 0) * 1.4826
            self.state = {"med": med, "mad": np.where(mad < 1e-9, 1.0, mad)}
        elif f == "pca":
            from sklearn.decomposition import PCA
            k = max(1, min(X.shape[1] - 1, int(round(config.get("components", 0.5) * X.shape[1]))))
            self.state = PCA(n_components=k, random_state=int(budget.get("seed", 0))).fit(X)
        elif f == "isolation_forest":
            from sklearn.ensemble import IsolationForest
            self.state = IsolationForest(n_estimators=config.get("n_estimators", 200),
                                         max_samples=config.get("max_samples", "auto"),
                                         random_state=int(budget.get("seed", 0)), n_jobs=int(budget.get("threads", 1))).fit(X)
        elif f == "patch_gaussian":
            P = _patch_stats(np.asarray(train[0], np.float64), int(config.get("grid", 4)))   # [N, cells, d]
            mu = P.mean(0)
            d = P.shape[2]
            inv = []
            for c in range(P.shape[1]):
                Z = P[:, c] - mu[c]
                cov = Z.T @ Z / max(1, len(Z) - 1)
                shrink = float(config.get("shrinkage", 0.1))
                cov = (1 - shrink) * cov + shrink * np.trace(cov) / d * np.eye(d) + 1e-6 * np.eye(d)
                inv.append(np.linalg.inv(cov))
            self.state = {"grid": int(config.get("grid", 4)), "mu": mu, "inv": np.stack(inv)}
        elif f == "one_class_svm":
            from sklearn.svm import OneClassSVM
            self.state = OneClassSVM(nu=config.get("nu", 0.05), gamma=config.get("gamma", "scale")).fit(X)
        else:
            raise Unsupported(f"unknown anomaly family {f}")
        if callbacks:
            callbacks(step=1, fidelity=1.0)
        return {"params": None}

    def score(self, X) -> np.ndarray:
        X = np.asarray(X, np.float64)
        f, s = self.family, self.state
        if f == "patch_gaussian":                   # the most anomalous patch decides (localized defects)
            Z = _patch_stats(X, s["grid"]) - s["mu"][None]
            return np.einsum("ncd,cde,nce->nc", Z, s["inv"], Z).max(1)
        if f == "robust_z":
            return np.max(np.abs(X - s["med"]) / s["mad"], 1)
        if f == "pca":
            R = s.inverse_transform(s.transform(X))
            return np.mean((X - R) ** 2, 1)
        if f == "isolation_forest":
            return -s.score_samples(X)
        return -s.decision_function(X)

    def predict(self, X, *, output_kind: str = "auto"):
        if output_kind == "probabilities":
            raise Unsupported("an anomaly detector returns scores, not probabilities")
        return self.score(X)

    def save(self, path: Path) -> dict:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.pkl").write_bytes(pickle.dumps(self.state, protocol=5))
        meta = {"adapter": "anomaly", "family": self.family, "sha256": file_hash(path / "model.pkl")}
        write_meta(path, meta)
        return meta

    def load(self, path: Path):
        meta = read_meta(path)
        f = Path(path) / "model.pkl"
        if file_hash(f) != meta["sha256"]:
            raise RuntimeError("checkpoint hash mismatch; refusing to load it")
        self.state = pickle.loads(f.read_bytes())


def build_ae(c_in: int, T: int | None, cfg: dict):
    """Sequence AE (T given): conv(stride 2) x L -> flatten -> dense bottleneck -> dense C*T. Tabular AE (T None):
    dense encoder / decoder. Mirrors what the platform maps to SAI Core (fully connected after convolutions)."""
    import torch
    nn = torch.nn
    w, L, z = int(cfg.get("width", 16)), int(cfg.get("layers", 2)), int(cfg.get("bottleneck", 8))

    class SeqAE(nn.Module):
        def __init__(self):
            super().__init__()
            k = int(cfg.get("kernel", 5))
            layers, c, t = [], c_in, T
            for _ in range(L):
                layers += [nn.Conv1d(c, w, k, stride=2, padding=k // 2), nn.ReLU()]
                c, t = w, (t + 1) // 2
            self.enc, self.flat = nn.Sequential(*layers), c * t
            self.bott = nn.Linear(self.flat, z)
            self.dec = nn.Linear(z, c_in * T)

        def forward(self, x):
            h = torch.relu(self.bott(self.enc(x).flatten(1)))
            return self.dec(h).view(x.shape[0], c_in, T)

    class TabAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(c_in, w), nn.ReLU(), nn.Linear(w, z), nn.ReLU())
            self.dec = nn.Sequential(nn.Linear(z, w), nn.ReLU(), nn.Linear(w, c_in))

        def forward(self, x):
            return self.dec(self.enc(x))

    class ImgAE(nn.Module):
        """Frames: conv k x k stride 2 x L -> flatten -> dense bottleneck -> dense C*H*W."""
        def __init__(self):
            super().__init__()
            k = int(cfg.get("kernel", 3)) | 1
            H, W = T
            layers, c, h, w_ = [], c_in, H, W
            for _ in range(L):
                layers += [nn.Conv2d(c, w, k, stride=2, padding=k // 2), nn.ReLU()]
                c, h, w_ = w, (h + 1) // 2, (w_ + 1) // 2
            self.enc, self.flat = nn.Sequential(*layers), c * h * w_
            self.bott = nn.Linear(self.flat, z)
            self.dec = nn.Linear(z, c_in * H * W)

        def forward(self, x):
            h = torch.relu(self.bott(self.enc(x).flatten(1)))
            return self.dec(h).view(x.shape[0], c_in, *T)

    if isinstance(T, (list, tuple)):
        return ImgAE()
    return SeqAE() if T else TabAE()


class AEAnomaly:
    family = "reconstruction_ae"

    def __init__(self):
        self.net, self.meta = None, {}

    def _build(self, c_in, T, config: dict):
        """The autoencoder (a subclass may build another one, e.g. from an architecture spec); its output has
        the input's shape."""
        return build_ae(c_in, T, config)

    def fit(self, train, valid, config: dict, budget: dict, callbacks=None) -> dict:
        import torch
        torch.manual_seed(int(budget.get("seed", 0)))
        torch.set_num_threads(int(budget.get("threads", 1)))
        X = np.asarray(train[0], np.float32)
        Xv = np.asarray(valid[0], np.float32) if valid is not None and len(valid[0]) else X[:0]
        T = [int(X.shape[2]), int(X.shape[3])] if X.ndim == 4 else (X.shape[2] if X.ndim == 3 else None)
        c_in = X.shape[1]
        if len(X) == 0:
            raise ValueError("empty training partition")
        size = c_in * (T[0] * T[1] if isinstance(T, list) else (T or 1))
        if T and size > 4096:
            raise Unsupported(f"input of {size} values too large for the dense decoder (max 4096)")
        self.net = self._build(c_in, T, config)
        self.meta = {"config": config, "c_in": c_in, "T": T}
        opt = torch.optim.AdamW(self.net.parameters(), lr=float(config.get("lr", 1e-3)),
                                weight_decay=float(config.get("weight_decay", 1e-5)))
        xt, xv = torch.tensor(X), torch.tensor(Xv)
        bs, epochs = int(config.get("batch", 64)), max(1, int(budget.get("epochs", 30)))
        deadline = time.time() + float(budget.get("max_seconds", 1e9))
        g = torch.Generator().manual_seed(int(budget.get("seed", 0)))
        best, best_state, bad, best_epoch = float("inf"), None, 0, 0
        for ep in range(epochs):
            self.net.train()
            perm = torch.randperm(len(xt), generator=g)
            for i in range(0, len(xt), bs):
                b = xt[perm[i:i + bs]]
                opt.zero_grad()
                loss = ((self.net(b) - b) ** 2).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"training diverged: non-finite reconstruction loss at epoch {ep} "
                                             f"(learning rate {config.get('lr', 1e-3)}); the model is not kept")
                loss.backward()
                opt.step()
                if time.time() > deadline:
                    break
            self.net.eval()
            with torch.no_grad():
                vl = float(((self.net(xv) - xv) ** 2).mean()) if len(xv) else float(loss)
            if not np.isfinite(vl):
                raise FloatingPointError(f"non-finite validation reconstruction loss at epoch {ep}")
            if vl < best - 1e-9:
                best, bad, best_epoch = vl, 0, ep + 1
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
            if callbacks:
                callbacks(step=ep + 1, fidelity=(ep + 1) / epochs, value=vl)
            if bad >= int(budget.get("patience", 6)) or time.time() > deadline:
                break
        if best_state:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return {"params": int(sum(p.numel() for p in self.net.parameters())), "best_epoch": best_epoch or 1}

    def score(self, X) -> np.ndarray:
        import torch
        with torch.no_grad():
            x = torch.tensor(np.asarray(X, np.float32))
            out = []
            for i in range(0, len(x), 512):
                r = self.net(x[i:i + 512])
                out.append(((r - x[i:i + 512]) ** 2).reshape(len(r), -1).mean(1).numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def predict(self, X, *, output_kind: str = "auto"):
        if output_kind == "probabilities":
            raise Unsupported("an anomaly detector returns scores, not probabilities")
        return self.score(X).astype(np.float64)

    def save(self, path: Path) -> dict:
        import torch
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path / "weights.pt")
        meta = {"adapter": "anomaly_ae", "family": self.family, **self.meta, "sha256": file_hash(path / "weights.pt")}
        write_meta(path, meta)
        return meta

    def load(self, path: Path):
        import torch
        meta = read_meta(path)
        if file_hash(Path(path) / "weights.pt") != meta["sha256"]:
            raise RuntimeError("checkpoint hash mismatch; refusing to load it")
        self.meta = {k: meta[k] for k in ("config", "c_in", "T")}
        self.net = self._build(meta["c_in"], meta["T"], meta["config"])
        self.net.load_state_dict(torch.load(Path(path) / "weights.pt", map_location="cpu", weights_only=True))
        self.net.eval()

    def export_onnx(self, path: Path) -> Path:
        import torch
        T = self.meta["T"]
        shape = (1, self.meta["c_in"], *T) if isinstance(T, list) else \
            ((1, self.meta["c_in"], T) if T else (1, self.meta["c_in"]))
        from .deep import onnx_export
        onnx_export(self.net, torch.zeros(*shape), path)
        return Path(path)
