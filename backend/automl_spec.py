# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Custom architectures as AutoML candidates: architecture-library entries, model-pool (Studio) template sizes and
any inline spec become engine candidates next to the built-in families.

Each one is a study-config model (sai_automl plugins: adapter `backend.automl_spec:SpecAdapter`, its layers in
`options`). The engine searches its width multiplier and training settings with the same split, sealed test,
early stopping, INT8 twin and leaderboard as every other candidate; the SAI profiler costs every configuration
with SAI's plan search on the target boards (backend/automl_bridge.SaiProfiler -> to_spec), so RAM, flash and
latency limits and objectives apply as they do to the built-in networks; a frozen winner becomes a platform
project with that architecture (the normal pipeline retrains, compiles and packages it).

Only SAI-supported operators can appear (archspec.normalize refuses the rest), so whatever the search picks is
deployable by construction."""

from __future__ import annotations

import math
import re


from . import archspec

PREFIX = "arch__"
WIDTHS = [0.5, 0.75, 1.0, 1.5, 2.0]
TASKS = {"classification": ("sequence_classification", "image_classification"),
         "regression": ("sequence_regression", "image_regression"),
         "detection": ("anomaly_detection",)}
MAX_AE_VALUES = 4096                  # reconstruction head size the engine's autoencoders allow


def candidate_id(source: str, key: str, layers: list | None = None) -> str:
    """The engine candidate id of a custom architecture. With `layers`, it ends in a hash of them: the engine's
    candidate registry is per process, so two studies (two tenants' "custom 1", or a library entry edited between
    two studies) must never share an id for different layers (round 21)."""
    base = re.sub(r"[^A-Za-z0-9]+", "_", f"{source}_{key}").strip("_")
    if layers is None:
        return PREFIX + base[:60]
    import hashlib
    import json
    h = hashlib.sha256(json.dumps(layers, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return PREFIX + base[:50] + "_" + h


def is_spec(candidate_id: str) -> bool:
    return str(candidate_id).startswith(PREFIX)


def _lcm_heads(layers: list) -> int:
    h = 1
    for layer in layers:
        if layer.get("op") == "attention":
            k = int(layer.get("heads", 2))
            h = h * k // math.gcd(h, k)
    return h


def scale_layers(layers: list, width: float) -> list:
    """The layers with every width (conv / pwconv / fc out, recurrent units) times `width` (the head is added by
    archspec from `outputs` and is not scaled). Widths stay >= 4 and multiples of the attention heads."""
    if abs(float(width) - 1.0) < 1e-9:
        return [dict(x) for x in layers]
    m = _lcm_heads(layers)
    out = []
    for layer in layers:
        x = dict(layer)
        key = "out" if x.get("op") in ("conv", "pwconv", "fc") else "units" if x.get("op") in archspec.RECURRENT else None
        if key and key in x:
            v = max(4, int(round(int(x[key]) * float(width))))
            x[key] = max(m, int(round(v / m)) * m)
        out.append(x)
    return out


FEATURE_OPS = ("conv", "dwconv", "pwconv", "residual", "lstm", "gru", "rnn", "attention")
DEPTHS = [0.5, 0.75, 1.0, 1.5]
KERNEL_DELTAS = [-2, 0, 2]
DILATIONS = [1, 2]


def restructure(layers: list, depth: float = 1.0, kernel: int = 0, dilation: int = 1) -> list:
    """Structural variants of an architecture, all from SAI operators (archspec decides whether they build):
    depth < 1 keeps the first feature layers (conv, dwconv, pwconv, residual, recurrent, attention) and the tail
    after the last one (gap / fc / dropout); depth > 1 repeats the last feature layer (stride 1, same width);
    kernel adds an even delta to every kernel > 1 (parity kept); dilation multiplies the dilation of every
    convolution with a kernel > 1."""
    out = [dict(x) for x in layers]
    fi = [i for i, x in enumerate(out) if x.get("op") in FEATURE_OPS]
    if fi and abs(float(depth) - 1.0) > 1e-9:
        last = out[fi[-1]]
        if depth < 1:
            n = max(1, math.ceil(float(depth) * len(fi)))
            keep = out[:fi[n - 1] + 1]
            if keep[-1].get("op") in archspec.RECURRENT and last.get("op") in archspec.RECURRENT:
                keep[-1]["sequences"] = last.get("sequences", False)      # ends the sequence part like the original
            out = keep + out[fi[-1] + 1:]
        else:
            extra = max(1, int(round((float(depth) - 1.0) * len(fi))))
            copy = {**last, **({"stride": 1} if last.get("op") in ("conv", "dwconv") else {})}
            if last.get("op") in archspec.RECURRENT:          # the copies run before it and pass the sequence on
                copies = [{**last, "sequences": True} for _ in range(extra)]
                out = out[:fi[-1]] + copies + out[fi[-1]:]
            else:
                out = out[:fi[-1] + 1] + [dict(copy) for _ in range(extra)] + out[fi[-1] + 1:]
    for x in out:
        if x.get("op") in ("conv", "dwconv", "residual") and int(x.get("k", 3)) > 1:
            if kernel:
                x["k"] = min(31, max(1, int(x.get("k", 3)) + int(kernel)))
            if int(dilation) > 1 and x["op"] != "residual" and int(x.get("k", 3)) > 1:
                x["dilation"] = int(x.get("dilation", 1)) * int(dilation)
    return out


def spec_for(layers: list, input_spec: dict, n_out: int, width: float = 1.0, structure: dict | None = None) -> dict:
    """The normalized architecture spec of a custom candidate on the study's input (engine input_spec), at a
    width multiplier and, with `structure` ({"depth", "kernel", "dilation"}), a structural variant."""
    st = structure or {}
    if st:
        layers = restructure(layers, float(st.get("depth", 1.0)), int(st.get("kernel", 0)),
                             int(st.get("dilation", 1)))
    if input_spec.get("kind") == "image":
        inp = {"channels": int(input_spec["channels"]), "height": int(input_spec["height"]),
               "width": int(input_spec["width"])}
    elif input_spec.get("kind") == "tabular":
        inp = {"channels": 1, "height": 1, "width": len(input_spec["features"])}
    else:
        inp = {"channels": int(input_spec["channels"]), "height": 1, "width": int(input_spec["window"])}
    return archspec.normalize({"input": inp, "layers": scale_layers(layers, width), "outputs": int(n_out)})


def sources(p: dict, org_id: str | None) -> list[dict]:
    """The custom architectures a study asked for: {"name", "layers", "source", "key"} each.
    p["architectures"]: library ids; p["templates"]: [{"template": id, "size": tiny|small|base}] (model pool,
    including Studio-published ones); p["custom_specs"]: [{"name", "layers"}] (any spec, e.g. from the Studio
    editor)."""
    from . import archlib, store
    out = []
    for aid in p.get("architectures") or []:
        a = archlib.get(str(aid), org_id)
        if not a:
            raise ValueError(f"architecture {str(aid)[:80]!r} not found in the library")
        out.append({"name": a["name"], "layers": a["layers"], "source": "library", "key": a["id"],
                    "tasks": a.get("tasks"), "inputs": a.get("inputs")})
    for t in p.get("templates") or []:
        tpl = store.template(str((t or {}).get("template") or ""))
        size = str((t or {}).get("size") or "small")
        if tpl and tpl.get("status") == "draft" and not p.get("_drafts"):
            tpl = None                           # drafts: Model Studio only (as everywhere else on the platform)
        if not tpl or size not in (tpl.get("variants") or {}):
            raise ValueError(f"template size {str(t)[:120]} not found in the model pool")
        out.append({"name": f"{tpl.get('name', tpl['id'])} ({size})", "layers": tpl["variants"][size],
                    "source": "pool", "key": f"{tpl['id']}_{size}", "tasks": [tpl.get("task") or "classification"]})
    for i, s in enumerate(p.get("custom_specs") or []):
        if not isinstance(s, dict) or not isinstance(s.get("layers"), list) or not s["layers"]:
            raise ValueError(f"custom_specs[{i}]: needs a non-empty layers list")
        name = str(s.get("name") or f"custom {i + 1}")[:60]
        out.append({"name": name, "layers": s["layers"], "source": "custom", "key": f"{i}_{name}"})
    return out


def models_for(srcs: list[dict], task: str, input_spec: dict, n_out: int,
               structure: bool = True) -> tuple[list[dict], list[dict]]:
    """Study-config models for the custom architectures that build on this input ({"id", "reason"} for the rest).
    A spec must build as given; variants (width, and with `structure` depth / kernel / dilation) that do not build
    are skipped per trial with the reason. Every variant is costed with SAI's plans before it trains."""
    models, skipped = [], []
    base = task.split("_", 1)[-1]
    for s in srcs:
        cid = candidate_id(s["source"], s["key"], s["layers"])
        anomaly = task == "anomaly_detection"
        if base not in TASKS:
            skipped.append({"id": cid, "name": s["name"], "reason": f"custom architectures support classification, "
                                                                    f"regression and anomaly detection, not {task}"})
            continue
        want = "anomaly" if anomaly else base
        if s.get("tasks") and want not in s["tasks"]:
            skipped.append({"id": cid, "name": s["name"], "reason": f"made for {', '.join(s['tasks'])}"})
            continue
        kind = "2d" if input_spec.get("kind") == "image" else "timeseries"
        dense = all(x.get("op") in ("fc", "dropout") for x in s["layers"])
        if s.get("inputs") and kind not in s["inputs"] and not ("features" in s["inputs"] and dense):
            skipped.append({"id": cid, "name": s["name"],            # (dense networks read any flat vector)
                            "reason": f"made for {', '.join(s['inputs'])} input, not {kind}"})
            continue
        size = ae_size(input_spec)
        if anomaly and size > MAX_AE_VALUES:
            skipped.append({"id": cid, "name": s["name"], "reason": f"an autoencoder reconstructs {size} input "
                                                                    f"values (at most {MAX_AE_VALUES})"})
            continue
        try:
            spec = spec_for(s["layers"], input_spec, size if anomaly else n_out)
        except (archspec.SpecError, KeyError, TypeError, ValueError) as e:
            skipped.append({"id": cid, "name": s["name"], "reason": f"does not build on this input: {e}"})
            continue
        image = input_spec.get("kind") == "image"
        models.append({
            "id": cid, "family": "spec_ae" if anomaly else "spec",
            "adapter": "backend.automl_spec:SpecAEAdapter" if anomaly else "backend.automl_spec:SpecAdapter",
            "tasks": list(TASKS["detection"]) if anomaly else [t for t in TASKS[base] if t.startswith("image") == image],
            "input_kind": "image_raw" if image else "sequence_raw", "fit_mode": "iterative",
            "deploy": {"sai": "xmodels" if spec.get("layout") == "sequence" else "core", "onnx": False,
                       "int8_twin": True},
            "space": [{"name": "width", "kind": "categorical", "choices": WIDTHS, "default": 1.0},
                      *(_structure_space(s["layers"]) if structure else []),
                      {"name": "lr", "kind": "float", "low": 1e-4, "high": 3e-3, "log": True, "default": 1e-3},
                      {"name": "weight_decay", "kind": "float", "low": 1e-6, "high": 1e-2, "log": True,
                       "default": 1e-4},
                      {"name": "batch", "kind": "categorical", "choices": [32, 64, 128], "default": 64}],
            "options": {"layers": s["layers"], "name": s["name"], "source": s["source"], "key": s["key"],
                        "anomaly": anomaly},
            "license": "customer / platform architecture", "notes": f"{s['source']} architecture: {s['name']}"})
    return models, skipped


def _structure_space(layers: list) -> list:
    """The structural parameters that change something in this architecture."""
    sp = []
    if any(x.get("op") in FEATURE_OPS for x in layers):
        sp.append({"name": "depth", "kind": "categorical", "choices": DEPTHS, "default": 1.0})
    if any(x.get("op") in ("conv", "dwconv", "residual") and int(x.get("k", 3)) > 1 for x in layers):
        sp.append({"name": "kernel", "kind": "categorical", "choices": KERNEL_DELTAS, "default": 0})
    if any(x.get("op") in ("conv", "dwconv") and int(x.get("k", 3)) > 1 for x in layers):
        sp.append({"name": "dilation", "kind": "categorical", "choices": DILATIONS, "default": 1})
    return sp


def to_spec(candidate_id: str, cfg: dict, input_spec: dict) -> dict:
    """The spec of a custom candidate at a configuration (its registered layers, scaled by `width`)."""
    from .automl_bridge import engine
    engine()
    from sai_automl import registry
    try:
        c = registry.get(candidate_id)
    except KeyError:
        raise ValueError(f"unsupported: custom architecture {candidate_id} is not registered in this study") from None
    layers = (c.options or {}).get("layers")
    if not layers:
        raise ValueError(f"unsupported: {candidate_id} has no architecture spec")
    n_out = ae_size(input_spec) if (c.options or {}).get("anomaly") else int(input_spec.get("n_out") or 1)
    return spec_for(layers, input_spec, n_out, float(cfg.get("width", 1.0)), cfg)


def ae_size(input_spec: dict) -> int:
    """Values an autoencoder reconstructs: the whole window (C * T) or frame (C * H * W)."""
    if input_spec.get("kind") == "image":
        return int(input_spec["channels"]) * int(input_spec["height"]) * int(input_spec["width"])
    if input_spec.get("kind") == "tabular":
        return len(input_spec["features"])
    return int(input_spec["channels"]) * int(input_spec["window"])


# ---- the engine adapter -----------------------------------------------------------------------------------------
def _torch_module(spec: dict):
    import torch

    class SpecModule(torch.nn.Module):
        """archspec.SpecNet on the engine's inputs: [N, C, T] windows or [N, C, H, W] frames."""

        def __init__(self):
            super().__init__()
            self.spec = spec
            self.net = archspec.SpecNet(spec)

        def forward(self, x):
            if x.dim() == 3:
                x = x.unsqueeze(2)                       # [N, C, T] -> [N, C, 1, T]
            if self.net.sequence:                      # archspec.to_sequence in torch
                n, c, h, w = x.shape
                x = x[:, :, 0, :].transpose(1, 2) if h == 1 else x.permute(0, 2, 1, 3).reshape(n, h, c * w)
            return self.net(x)
    return SpecModule()


def _deep_adapter():
    from .automl_bridge import engine
    engine()                                   # the engine package on the path (trial workers already have it)
    from sai_automl.adapters.deep import DeepAdapter
    return DeepAdapter


class SpecAdapter(_deep_adapter()):
    """Engine ModelAdapter for a custom architecture: the engine's deep training loop (early stopping, pruning
    callbacks, distillation, QAT, freeze-thaw, INT8 twin) around archspec.SpecNet. Constructed by the engine with
    task / n_classes / classification / causal and options={"layers": ...}."""

    def __init__(self, task=None, n_classes=0, classification=True, causal=True, options=None):
        super().__init__("spec", classification, n_classes, causal)
        self.task, self.options = task, dict(options or {})

    def _dims(self, X):
        if X.ndim == 4:
            return X.shape[0], X.shape[1], [int(X.shape[2]), int(X.shape[3])]
        if X.ndim != 3:
            from sai_automl.adapters.base import Unsupported
            raise Unsupported("custom architectures read [N, C, T] windows or [N, C, H, W] frames")
        return X.shape

    def _build(self, c_in, T, n_out, config):
        ispec = ({"kind": "image", "channels": int(c_in), "height": int(T[0]), "width": int(T[1])}
                 if isinstance(T, list) else {"kind": "sequence", "channels": int(c_in), "window": int(T)})
        return _torch_module(spec_for(self.options["layers"], ispec, n_out, float(config.get("width", 1.0)), config))

    # ---- INT8 exactly as the platform exports it (round 18) ------------------------------------------------------
    def _exact(self):
        """The SpecNet when it is a SAI Core network (the platform's QDQ exporter quantizes it); None for sequence
        networks (SAI's front end quantizes those itself: the engine's generic INT8 twin stands in)."""
        sn = getattr(self.net, "net", None)
        return sn if sn is not None and not getattr(sn, "sequence", True) else None

    def int8_twin(self, X_calib, n: int = 256):
        """The INT8 twin of a SAI Core architecture, with backend/qexport's scheme: BatchNorm folded, weights
        symmetric per output channel ([-127, 127]), activations asymmetric per tensor with the exporter's
        calibration (99.99th percentile, full range at the input, global pooling and head; pools keep their
        input's scale), or the fixed ranges a QAT fine-tune trained against."""
        import copy

        from sai_automl.adapters.quant import int8_copy
        if self._exact() is None:
            return int8_copy(self, X_calib, n)
        q = copy.deepcopy(self)
        sn = q.net.net
        sn.fold_bn()
        act = _act_from_meta(self.meta.get("qat_act")) or _calibrate(sn, X_calib[:n])
        sn.set_qat(act)
        q.net.eval()
        return q, act

    def _qat_begin(self, X_calib):
        """QAT the way the platform pipeline fine-tunes (backend/trainer.qat_finetune): on the BN-folded network,
        the exporter's calibrated activation ranges fixed, weights fake-quantized per output channel."""
        sn = self._exact()
        if sn is None:
            return super()._qat_begin(X_calib)
        sn.fold_bn()
        act = _calibrate(sn, X_calib)
        sn.set_qat(act)

        def finish():
            sn.set_qat(None)
            _identity_bn(sn)                     # the folded weights in the network's own (BatchNorm) structure
            self.meta["qat_act"] = {k: [float(v[0]), int(v[1])] for k, v in act.items()}
        return finish


def _act_from_meta(m):
    return {k: (float(v[0]), int(v[1])) for k, v in m.items()} if m else None


def _calibrate(sn, X):
    """qexport's activation calibration on engine inputs ([N, C, T] windows or [N, C, H, W] frames)."""
    import numpy as np

    from . import qexport
    X = np.asarray(X, np.float32)
    if X.ndim == 3:
        X = X[:, :, None, :]
    act, _ = qexport.calibrate(sn, np.ascontiguousarray(X))
    return act


def _identity_bn(sn):
    """Give every BN-folded convolution an identity BatchNorm again (weight 1, bias 0, mean 0, variance 1 - eps),
    so the network keeps its state-dict layout (checkpoints load) and computes exactly the folded convolution."""
    import torch
    for m in sn.modules():
        if isinstance(m, archspec._Conv) and isinstance(m.bn, torch.nn.Identity):
            bn = torch.nn.BatchNorm2d(m.conv.out_channels)
            with torch.no_grad():
                bn.running_var.fill_(1.0 - bn.eps)
            bn.eval()
            m.bn = bn


def _ae_base():
    from .automl_bridge import engine
    engine()
    from sai_automl.adapters.anomaly import AEAnomaly
    return AEAnomaly


class SpecAEAdapter(_ae_base()):
    """Engine anomaly adapter for an autoencoder architecture (library ae-*, or any spec): trained on normal
    windows to reconstruct them (the spec's head outputs C * T values), scored by reconstruction error; the
    engine calibrates the alarm threshold as for its own autoencoder."""
    family = "spec_ae"

    def __init__(self, task=None, n_classes=0, classification=False, causal=True, options=None):
        super().__init__()
        self.task, self.options = task, dict(options or {})

    def _build(self, c_in, T, config):
        import torch
        ispec = ({"kind": "image", "channels": int(c_in), "height": int(T[0]), "width": int(T[1])}
                 if isinstance(T, list) else {"kind": "sequence", "channels": int(c_in), "window": int(T)})
        inner = _torch_module(spec_for(self.options["layers"], ispec, ae_size(ispec),
                                       float(config.get("width", 1.0)), config))

        class Recon(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner(x).reshape(x.shape)
        return Recon()
