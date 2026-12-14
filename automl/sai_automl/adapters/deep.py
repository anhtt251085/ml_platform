# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""PyTorch sequence adapters: 1-D CNN, TCN, GRU, LSTM and a small Transformer over [N, C, T] windows.

Causal deployment (protocol.causal) is respected: TCN convolutions are causal, recurrent models are
unidirectional and the Transformer uses a causal mask and reads the last position. Training: AdamW, early
stopping on the validation loss, an epoch budget (the trial's fidelity) and a wall-clock budget; every epoch is
reported to the trial callback (pruning, heartbeats). Checkpoints are state dicts loaded with weights_only=True."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .base import Unsupported, file_hash, read_meta, write_meta


def _torch():
    import torch
    return torch


def build_net(family: str, c_in: int, T: int, n_out: int, cfg: dict, causal: bool):
    torch = _torch()
    nn = torch.nn
    w, L, drop = int(cfg.get("width", 32)), int(cfg.get("layers", 2)), float(cfg.get("dropout", 0.1))

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            k = int(cfg.get("kernel", 5))
            if not isinstance(T, (list, tuple)) and int(T) < 2 ** (L - 1):
                # L - 1 max-pools of 2 (the SAI lowering has the same ones): a shorter window has nothing left
                raise Unsupported(f"cnn1d with {L} layers needs windows of at least {2 ** (L - 1)} samples "
                                  f"(got {int(T)}); use fewer layers or a longer window")
            layers, c = [], c_in
            for i in range(L):
                layers += [nn.Conv1d(c, w, k, padding=k // 2), nn.BatchNorm1d(w), nn.ReLU()]
                if i < L - 1:
                    layers.append(nn.MaxPool1d(2))
                c = w
            self.body, self.drop, self.head = nn.Sequential(*layers), nn.Dropout(drop), nn.Linear(w, n_out)

        def forward(self, x):
            return self.head(self.drop(self.body(x).mean(-1)))

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            k = int(cfg.get("kernel", 3))
            self.inp = nn.Conv1d(c_in, w, 1)
            self.blocks = nn.ModuleList()
            for i in range(L):
                d = 2 ** i
                self.blocks.append(nn.ModuleDict({"c": nn.Conv1d(w, w, k, dilation=d), "n": nn.BatchNorm1d(w)}))
            self.k, self.drop, self.head = k, nn.Dropout(drop), nn.Linear(w, n_out)

        def forward(self, x):
            h = self.inp(x)
            for i, b in enumerate(self.blocks):
                pad = (self.k - 1) * (2 ** i)
                z = nn.functional.pad(h, (pad, 0) if causal else (pad // 2, pad - pad // 2))
                h = h + torch.relu(b["n"](b["c"](z)))
            return self.head(self.drop(h[:, :, -1] if causal else h.mean(-1)))

    class RNN(nn.Module):
        def __init__(self, cell):
            super().__init__()
            bi = bool(cfg.get("bidirectional", False)) and not causal
            self.rnn = cell(c_in, w, num_layers=L, batch_first=True, dropout=drop if L > 1 else 0.0, bidirectional=bi)
            self.drop, self.head = nn.Dropout(drop), nn.Linear(w * (2 if bi else 1), n_out)

        def forward(self, x):
            out, _ = self.rnn(x.transpose(1, 2))
            return self.head(self.drop(out[:, -1]))

    class Former(nn.Module):
        def __init__(self):
            super().__init__()
            heads = int(cfg.get("heads", 2))
            if w % heads:
                raise Unsupported(f"width {w} is not divisible by heads {heads}")
            self.emb = nn.Linear(c_in, w)
            self.pos = nn.Parameter(torch.zeros(1, T, w))
            layer = nn.TransformerEncoderLayer(w, heads, dim_feedforward=2 * w, dropout=drop, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, L)
            self.head = nn.Linear(w, n_out)
            self.register_buffer("mask", torch.triu(torch.full((T, T), float("-inf")), 1) if causal else None)

        def forward(self, x):
            h = self.emb(x.transpose(1, 2)) + self.pos[:, :x.shape[-1]]
            h = self.enc(h, mask=self.mask)
            return self.head(h[:, -1] if causal else h.mean(1))

    class NAS(nn.Module):
        """nas1d genome: blocks x (conv k{b} dilation d{b} -> BN -> ReLU [-> maxpool 2 if p{b}]), GAP, dense."""
        def __init__(self):
            super().__init__()
            layers, c, t = [], c_in, T
            for b in range(int(cfg.get("blocks", 2))):
                wb, k, d = int(cfg.get(f"w{b}", 32)), int(cfg.get(f"k{b}", 5)), int(cfg.get(f"d{b}", 1))
                layers += [nn.Conv1d(c, wb, k, padding=d * (k // 2), dilation=d), nn.BatchNorm1d(wb), nn.ReLU()]
                if int(cfg.get(f"p{b}", 0)) and t >= 4:
                    layers.append(nn.MaxPool1d(2))
                    t //= 2
                c = wb
            self.body, self.drop, self.head = nn.Sequential(*layers), nn.Dropout(drop), nn.Linear(c, n_out)

        def forward(self, x):
            return self.head(self.drop(self.body(x).mean(-1)))

    class CNN2D(nn.Module):
        """Frames [N, C, H, W]: L x (conv k x k SAME -> BN -> ReLU [-> max-pool 2 except the last]) -> GAP -> dense."""
        def __init__(self):
            super().__init__()
            k = int(cfg.get("kernel", 3))
            H, W = T
            layers, c = [], c_in
            for i in range(L):
                layers += [nn.Conv2d(c, w, k, padding=k // 2), nn.BatchNorm2d(w), nn.ReLU()]
                if i < L - 1 and H >= 4 and W >= 4:
                    layers.append(nn.MaxPool2d(2))
                    H, W = H // 2, W // 2
                c = w
            self.body, self.drop, self.head = nn.Sequential(*layers), nn.Dropout(drop), nn.Linear(w, n_out)

        def forward(self, x):
            return self.head(self.drop(self.body(x).mean((-2, -1))))

    nets = {"cnn1d": CNN, "tcn": TCN, "nas1d": NAS, "cnn2d": CNN2D, "gru": lambda: RNN(nn.GRU), "lstm": lambda: RNN(nn.LSTM),
            "transformer_small": Former}
    if family not in nets:
        raise Unsupported(f"unknown deep family {family}")
    return nets[family]()


class DeepAdapter:
    def __init__(self, family: str, classification: bool, n_classes: int = 0, causal: bool = True):
        self.family, self.classification, self.n_classes, self.causal = family, classification, n_classes, causal
        self.net = None
        self.meta: dict = {}

    def _dims(self, X) -> tuple:
        """(N, channels, T) of the training input; T is [H, W] for 2-D frames."""
        if self.family == "cnn2d":
            if X.ndim != 4:
                raise Unsupported("cnn2d needs [N, C, H, W] frames")
            return X.shape[0], X.shape[1], [int(X.shape[2]), int(X.shape[3])]
        if X.ndim != 3:
            raise Unsupported("deep sequence models need [N, C, T] windows")
        return X.shape

    def _build(self, c_in, T, n_out: int, config: dict):
        """The network (a subclass may build another one, e.g. from an architecture spec)."""
        return build_net(self.family, c_in, T, n_out, config, self.causal)

    def fit(self, train, valid, config: dict, budget: dict, callbacks=None) -> dict:
        torch = _torch()
        torch.manual_seed(int(budget.get("seed", 0)))
        torch.set_num_threads(int(budget.get("threads", 1)))
        dev = torch.device("cuda" if budget.get("device") == "cuda" and torch.cuda.is_available() else "cpu")
        X, y = train
        Xv, yv = valid if valid is not None else (X[:0], y[:0])
        N, C, T = self._dims(X)
        if N == 0:
            raise ValueError("empty training partition")
        n_out = self.n_classes if self.classification else 1
        self.net = self._build(C, T, n_out, config).to(dev)
        y_mu, y_sd = (0.0, 1.0) if self.classification else (float(np.mean(y)), float(np.std(y) + 1e-8))
        self.meta = {"family": self.family, "config": config, "c_in": C, "T": T, "n_out": n_out, "causal": self.causal,
                     "classification": self.classification, "n_classes": self.n_classes, "y_mu": y_mu, "y_sd": y_sd}
        opt = torch.optim.AdamW(self.net.parameters(), lr=float(config.get("lr", 1e-3)),
                                weight_decay=float(config.get("weight_decay", 1e-4)))
        lossf = torch.nn.CrossEntropyLoss() if self.classification else torch.nn.MSELoss()
        xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long) if self.classification else torch.tensor((y - y_mu) / y_sd, dtype=torch.float32)
        xv = torch.tensor(Xv, dtype=torch.float32).to(dev)
        yvt = torch.tensor(yv, dtype=torch.long) if self.classification else torch.tensor((yv - y_mu) / y_sd, dtype=torch.float32)
        yvt = yvt.to(dev)
        bs = int(config.get("batch", 64))
        epochs = max(1, int(budget.get("epochs", 30)))
        deadline = time.time() + float(budget.get("max_seconds", 1e9))
        best, best_state, patience, bad, best_epoch = math.inf, None, int(budget.get("patience", 6)), 0, 0
        g = torch.Generator().manual_seed(int(budget.get("seed", 0)))
        hist, start = [], 0
        # knowledge distillation (X1): soft teacher probabilities for the training examples
        soft = budget.get("soft_targets")
        kd_a, kd_T = float(budget.get("kd_alpha", 0.5)), float(budget.get("kd_temperature", 2.0))
        st = None
        if soft is not None and self.classification:
            st = torch.tensor(np.clip(np.asarray(soft, np.float64), 1e-8, 1.0), dtype=torch.float32)
            st = st ** (1.0 / kd_T)
            st = st / st.sum(1, keepdim=True)          # teacher distribution at temperature T

        def batch_loss(out, b):
            if self.classification:
                hard = lossf(out, yt[b].to(dev))
                if st is None:
                    return hard
                logp = torch.log_softmax(out / kd_T, 1)
                kd = torch.nn.functional.kl_div(logp, st[b].to(dev), reduction="batchmean") * kd_T * kd_T
                return (1 - kd_a) * hard + kd_a * kd
            return lossf(out[:, 0], yt[b].to(dev))
        # freeze-thaw (X3): continue a paused run from its saved state
        if budget.get("resume") and Path(budget["resume"]).exists():
            # weights_only: tensors, numbers and lists only, never arbitrary pickled objects (the paused state is
            # written by save_resume below and holds nothing else)
            r = torch.load(budget["resume"], map_location="cpu", weights_only=True)
            self.net.load_state_dict(r["net"])
            opt.load_state_dict(r["opt"])
            g.set_state(r["rng"])
            hist, start, best, bad, best_epoch = r["hist"], r["epoch"], r["best"], r["bad"], r["best_epoch"]
            best_state = r["best_state"]
        for ep in range(start, epochs):
            self.net.train()
            perm = torch.randperm(N, generator=g)
            for i in range(0, N, bs):
                b = perm[i:i + bs]
                if len(b) < 2 and N >= 2:
                    continue
                opt.zero_grad()
                out = self.net(xt[b].to(dev))
                loss = batch_loss(out, b)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"training diverged: non-finite training loss at epoch {ep} "
                                             f"(learning rate {config.get('lr', 1e-3)}); the model is not kept")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
                if time.time() > deadline:           # one huge epoch must not overrun the trial's budget
                    break
            self.net.eval()
            with torch.no_grad():
                if len(xv):
                    o = self.net(xv)
                    vl = float(lossf(o, yvt) if self.classification else lossf(o[:, 0], yvt))
                else:
                    vl = float(loss)
            if not math.isfinite(vl):
                raise FloatingPointError(f"non-finite validation loss at epoch {ep}")
            hist.append(vl)
            if vl < best - 1e-6:
                best, bad, best_epoch = vl, 0, ep + 1
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
            if callbacks:
                callbacks(step=ep + 1, fidelity=(ep + 1) / epochs, value=vl)
            if bad >= patience or time.time() > deadline:
                break
        if budget.get("save_resume"):                 # the paused state (before restoring the best epoch)
            Path(budget["save_resume"]).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"net": self.net.state_dict(), "opt": opt.state_dict(), "rng": g.get_state(), "hist": hist,
                        "epoch": len(hist), "best": best, "bad": bad, "best_epoch": best_epoch,
                        "best_state": best_state}, budget["save_resume"])
        if best_state is not None:
            self.net.load_state_dict(best_state)
        qat = int(budget.get("qat_epochs", 0))
        if qat > 0:                                   # quantization-aware fine-tuning (N3, round 18)
            self.net.to("cpu")
            self.qat_finetune((X, y), config, {**budget, "qat_epochs": qat})
        self.net.to("cpu").eval()
        return {"params": int(sum(p.numel() for p in self.net.parameters())), "epochs_run": len(hist),
                "best_epoch": best_epoch or len(hist), "best_valid_loss": best, "curve": [float(v) for v in hist]}

    def qat_finetune(self, train, config: dict, budget: dict) -> dict:
        """Quantization-aware fine-tuning (round 18) of the fitted network, in place: the INT8 activation ranges are
        calibrated once (as PTQ does) and kept fixed, weights are fake-quantized per output channel (per tensor for
        recurrent matrices) with straight-through gradients, for `qat_epochs` epochs at a tenth of the learning
        rate (at least budget["qat_min_steps"] optimiser steps on small data), stopping at budget["deadline"] (an
        absolute time). The ranges are kept in meta["qat_ranges"] so the
        INT8 twin and an export use the ones the weights were trained against.
        Returns {"epochs", "seconds", "stopped"}."""
        torch = _torch()
        t0 = time.time()
        X, y = train
        N = len(X)
        bs = int(config.get("batch", 64))
        epochs = max(0, int(budget.get("qat_epochs", 3)))
        if epochs and budget.get("qat_min_steps"):  # small data: at least this many optimiser steps (<= 100 epochs)
            epochs = max(epochs, min(100, math.ceil(int(budget["qat_min_steps"]) / max(1, math.ceil(N / bs)))))
        deadline = float(budget.get("deadline") or 1e18)
        lossf = torch.nn.CrossEntropyLoss() if self.classification else torch.nn.MSELoss()
        y_mu, y_sd = self.meta.get("y_mu", 0.0), self.meta.get("y_sd", 1.0)
        xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long) if self.classification else \
            torch.tensor((np.asarray(y, np.float64) - y_mu) / y_sd, dtype=torch.float32)
        before = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        finish = self._qat_begin(np.asarray(X[:int(budget.get("calibration_examples", 256))], np.float32))
        g = torch.Generator().manual_seed(int(budget.get("seed", 0)) + 7)
        opt = torch.optim.AdamW(self.net.parameters(), lr=float(config.get("lr", 1e-3)) / 10,
                                weight_decay=float(config.get("weight_decay", 1e-4)))
        done, stopped = 0, None
        try:
            for _ in range(epochs):
                if time.time() > deadline:
                    stopped = "time budget"
                    break
                self.net.train()
                perm = torch.randperm(N, generator=g)
                for i in range(0, N, bs):
                    b = perm[i:i + bs]
                    if len(b) < 2 and N >= 2:
                        continue
                    opt.zero_grad()
                    out = self.net(xt[b])
                    loss = lossf(out, yt[b]) if self.classification else lossf(out[:, 0], yt[b])
                    if not torch.isfinite(loss):
                        stopped = "diverged"
                        break
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                    opt.step()
                if stopped:
                    break
                done += 1
        except FloatingPointError:                    # non-finite INT8 ranges (quant.qparams): same as a NaN loss
            stopped = "diverged"
        finally:
            finish()
            self.net.eval()
        if stopped == "diverged" or not all(bool(torch.isfinite(v).all()) for v in self.net.state_dict().values()
                                            if v.is_floating_point()):
            # a diverged fine-tune never leaves a NaN model behind: the float weights before QAT come back
            self.net.load_state_dict(before)
            self.meta.pop("qat_ranges", None)
            stopped, done = "diverged (non-finite loss): the weights before QAT are kept", 0
        self.meta["qat_epochs"] = done
        return {"epochs": done, "seconds": round(time.time() - t0, 3), "stopped": stopped}

    def _qat_begin(self, X_calib):
        """Put the fake-quant of the INT8 twin on the network with calibrated, fixed ranges; returns the function
        that removes it (keeping the trained float weights and recording the ranges). A subclass whose network
        has an exact export scheme puts that one on instead."""
        from torch.nn.utils import parametrize

        from .quant import attach
        h = attach(self.net)
        h.calibrate(X_calib)

        def finish():
            self.meta["qat_ranges"] = [[float(lo), float(hi)] for lo, hi in h.ranges()]
            h.remove()
            for mod in self.net.modules():            # keep the QAT-trained float weights, drop the fake-quant
                if parametrize.is_parametrized(mod):
                    for name in list(mod.parametrizations.keys()):
                        parametrize.remove_parametrizations(mod, name, leave_parametrized=False)
        return finish

    def predict(self, X, *, output_kind: str = "auto") -> np.ndarray:
        torch = _torch()
        with torch.no_grad():
            outs = []
            for i in range(0, len(X), 512):
                outs.append(self.net(torch.tensor(X[i:i + 512], dtype=torch.float32)).numpy())
            o = np.concatenate(outs) if outs else np.zeros((0, self.meta["n_out"]))
        if self.classification:
            from .base import softmax
            return softmax(o.astype(np.float64))
        if output_kind == "probabilities":
            raise Unsupported("a regressor has no probabilities")
        return o[:, 0].astype(np.float64) * self.meta["y_sd"] + self.meta["y_mu"]

    def save(self, path: Path) -> dict:
        torch = _torch()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path / "weights.pt")
        meta = {"adapter": "deep", **self.meta, "sha256": file_hash(path / "weights.pt")}
        write_meta(path, meta)
        return meta

    def load(self, path: Path):
        torch = _torch()
        meta = read_meta(path)
        if file_hash(Path(path) / "weights.pt") != meta["sha256"]:
            raise RuntimeError("checkpoint hash mismatch; refusing to load it")
        self.meta = {k: v for k, v in meta.items() if k not in ("adapter", "sha256")}
        self.family, self.classification = meta["family"], meta["classification"]
        self.n_classes, self.causal = meta["n_classes"], meta["causal"]
        self.net = self._build(meta["c_in"], meta["T"], meta["n_out"], meta["config"])
        self.net.load_state_dict(torch.load(Path(path) / "weights.pt", map_location="cpu", weights_only=True))
        self.net.eval()

    def export_onnx(self, path: Path) -> Path:
        torch = _torch()
        T = self.meta["T"]
        x = torch.zeros(1, self.meta["c_in"], *(T if isinstance(T, list) else [T]))
        onnx_export(self.net, x, path)
        return Path(path)


def onnx_export(net, x, path):
    """torch.onnx.export with the TorchScript exporter where the installed torch still has the `dynamo` switch
    (2.5+; its default became the dynamo exporter), without it on versions that never had or have dropped it."""
    torch = _torch()
    kw = dict(input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, opset_version=17)
    try:
        torch.onnx.export(net, x, str(path), dynamo=False, **kw)
    except TypeError as e:
        if "dynamo" not in str(e):
            raise
        torch.onnx.export(net, x, str(path), **kw)


def spec_json(meta: dict) -> str:
    return json.dumps({k: meta[k] for k in ("family", "config", "c_in", "T", "n_out", "causal")}, sort_keys=True)
