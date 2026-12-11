# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""The release half of a study (split out of study.py, no behaviour change): freezing the selected pipeline
(refit, ensembles, forecasters, calibration), the one-time sealed test evaluation, prediction, the report,
exports and trial replay. Mixed into `study.Study`."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import config as C
from . import data as D
from . import metrics as M
from . import preprocess, registry
from .trial import load_subset, make_adapter, quantizable, run_trial, view_of

EPOCHS = {"smoke": 12, "standard": 40, "thorough": 80, "research": 60}


class StudyError(RuntimeError):
    pass


def write_json_atomic(path: Path, obj, **kw):
    """Write JSON so that a reader (or a crash mid-write) never sees half a file; concurrent writers never share a
    temporary file (round 21)."""
    import os
    import threading
    import uuid
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(obj, **kw))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class ReleaseMixin:
    # -- freeze & refit -----------------------------------------------------------------------------------------
    def freeze(self, trial_id: int | None = None) -> dict:
        lk = self._lock()                          # one writer: no other coordinator / freeze / evaluation meanwhile
        try:
            return self._freeze(trial_id)
        finally:
            self._unlock(lk)

    def _dev_scale(self, ds, config: dict) -> float | None:
        """The int16 input scale of a configuration, fitted on all development rows (None: float input)."""
        if preprocess.front_end(self.cfg, config)["input_format"] != "int16":
            return None
        return preprocess.input_scale(self.cfg, ds)

    def _frozen_scale(self, man: dict) -> float | None:
        """The int16 input scale frozen with the selection (sealed test, predict, exports never recompute it from
        the data they score). Manifests from before the scale was frozen: recomputed on the development data."""
        if preprocess.front_end(self.cfg, man["config"])["input_format"] != "int16":
            return None
        s = man.get("input_scale") or ((man.get("refit") or {}).get("front_end") or {}).get("input_scale")
        if s:
            return float(s)
        return preprocess.input_scale(self.cfg, load_subset(self.dir / "data" / "dev.npz"))

    def _freeze(self, trial_id: int | None = None) -> dict:
        if (self.dir / "selection_manifest.json").exists():
            return json.loads((self.dir / "selection_manifest.json").read_text())
        lb = self.leaderboard()
        if not lb:
            raise StudyError("nothing to freeze: no completed trial")
        pick = next((r for r in lb if r["trial"] == trial_id), None) if trial_id else (self._pick(lb) or lb[0])
        if not pick and trial_id:                  # a completed search trial chosen on the Pareto view (round 18)
            from .study import SEARCH_STAGES
            t_ = next((x for x in self.store.trials() if x["id"] == trial_id), None)
            if t_ and t_["status"] == "COMPLETED" and t_["stage"] in SEARCH_STAGES and t_["candidate"] != "ensemble":
                pick = self._row(t_)
        if not pick:
            raise StudyError(f"trial {trial_id} is not on the leaderboard")
        if not pick["feasible"]:
            raise StudyError(f"trial {pick['trial']} violates constraints ({'; '.join(pick['violations'])}); "
                             "no feasible model to freeze")
        t = next(x for x in self.store.trials() if x["id"] == pick["trial"])
        ds = load_subset(self.dir / "data" / "dev.npz")
        if pick["candidate"] == "ensemble":
            return self._freeze_ensemble(pick, t, ds)
        cand = registry.get(pick["candidate"])
        if self.cfg["task"] == "forecasting":
            return self._freeze_forecast(pick, t, cand, ds)
        sc16 = self._dev_scale(ds, pick["config"])  # int16: fitted on all development rows, frozen below
        ex = preprocess.build(ds, np.arange(ds.n), self.cfg, pick["config"], scale=sc16)
        fe = preprocess.front_end(self.cfg, pick["config"])
        if fe["input_format"] == "int16":         # the device's int16 scale ships with the model
            fe["input_scale"] = sc16
        anom = self.cfg["task"] == "anomaly_detection"
        cal_part = None
        if anom:                                   # fit on normal development data; hold normal data out for the threshold
            from .trial import _split_normals, _subset
            fit_idx, cal_idx = _split_normals(ex, float(self.cfg["anomaly"].get("calibration_fraction", 0.25)),
                                              int(self.cfg["protocol"]["seeds"][0]))
            cal_part, ex = _subset(ex, cal_idx), _subset(ex, fit_idx)
        teacher = t["result"].get("teacher")
        info, meta = {}, {}
        if self.cfg["selection"]["refit"]:
            fdir = self.dir / "final"
            if fdir.exists():
                shutil.rmtree(fdir)
            ad, pipe, info, meta, recipe = self._refit(cand, pick["config"], t, ds, ex, fe, fdir, teacher)
        else:
            pipe = preprocess.Pipeline(view_of(cand, ds.kind), fe["bands"], fe.get("stft")).fit(ex)
            ad, recipe = make_adapter(cand, ds, self.cfg), {}
        if anom:
            recipe["fit_on"] = "all development rows (normal only; held-out normals set the threshold)"
        calib = self._calibration(t, ds, ad, pipe, cal_part, cand)
        man = {"frozen_at": time.time(), "trial": pick["trial"], "candidate": pick["candidate"],
               "config": pick["config"], "config_hash": C.digest(pick["config"]), "seeds": pick["seeds"],
               "primary_metric": self.primary, "dev_primary": pick["primary"], "dev_primary_std": pick["primary_std"],
               "refit": recipe if self.cfg["selection"]["refit"] else None, "fit": info,
               "model_sha256": meta.get("sha256") if self.cfg["selection"]["refit"] else None,
               "threshold_policy": ("argmax of temperature-scaled probabilities" if ds.classification else
                                    f"score > conformal threshold at false-alarm rate {self.cfg['calibration']['anomaly_far']}"
                                    if anom else None),
               "metric_basis": pick.get("metric_basis"), "dev_primary_float": pick.get("primary_float"),
               "dev_primary_int8": pick.get("primary_int8"), "pick_rule": self.cfg["selection"].get("pick"),
               "objectives": self.objectives, "pareto": pick.get("pareto"),
               "calibration": calib, "ensemble": None, "deploy": self._deploy(cand.id), "distilled_from": teacher,
               "dataset_sha256": json.loads((self.dir / "dataset_manifest.json").read_text())["source"]["sha256"],
               "split_hash": json.loads((self.dir / "splits.json").read_text())["hash"],
               "config_digest": self.store.get("config_digest"), "resources": pick.get("resources"),
               "input_scale": sc16}
        write_json_atomic(self.dir / "selection_manifest.json", man, indent=1, default=float)
        return man
    def _refit(self, cand, config, t, ds, ex, fe, fdir: Path, teacher=None):
        """Fit one configuration on all development examples (fixed epochs: the trial's median best epoch) and save
        it with its pipeline under fdir. A distilled student first refits its teacher on the same examples."""
        from .trial import augmented, augmenting
        if augmenting(self.cfg, config) and self.cfg["task"] != "anomaly_detection":
            ex = augmented(ex, self.cfg, int(self.cfg["protocol"]["seeds"][0]))
        pipe = preprocess.Pipeline(view_of(cand, ds.kind), fe["bands"], fe.get("stft")).fit(ex)
        ad = make_adapter(cand, ds, self.cfg)
        seed = int(self.cfg["protocol"]["seeds"][0])
        epochs = t["result"].get("best_epoch") or EPOCHS.get(self.cfg["search"]["preset"], 30)
        q = self.cfg.get("quantization") or {}
        threads = self.cfg["execution"]["cpu_threads_per_trial"]
        # round 18: the refit repeats the trial's QAT when it was kept on most of the trial's folds
        qat_on = bool(quantizable(cand) and q.get("mode", "none") != "none"
                      and ((t["result"] or {}).get("qat") or {}).get("kept"))
        recipe = {"fit_on": "all development rows", "seed": seed, "epochs": epochs, "early_stopping": False,
                  "front_end": fe, "quantization": (q.get("mode") + (" + QAT" if qat_on else "")) if quantizable(cand)
                  else "none (classical model, float)",
                  "pipeline": "fold-local pipeline refitted on all development rows"}
        if qat_on:
            recipe["qat_epochs"] = int(q.get("qat_epochs", 3))
        Xf = pipe.transform(ex)
        budget = {"seed": seed, "epochs": epochs, "patience": 10 ** 6, "threads": threads,
                  "qat_epochs": int(q.get("qat_epochs", 3)) if qat_on else 0,
                  "qat_min_steps": int(q.get("qat_min_steps", 0))}
        if ex.weight is not None:                  # data.weight: used by adapters that take sample weights
            budget["sample_weight"] = np.asarray(ex.weight, np.float64)
        y = ex.y
        if teacher:
            tc = registry.get(teacher["candidate"])
            tt = next((x for x in self.store.trials() if x["id"] == teacher.get("trial")), None)
            tcfg = {**teacher["config"], **{k: config[k] for k in ("window", "decimate", "bands") if k in config}}
            tpipe = preprocess.Pipeline(view_of(tc, ds.kind), fe["bands"], fe.get("stft")).fit(ex)
            tad = make_adapter(tc, ds, self.cfg)
            tep = ((tt or {}).get("result") or {}).get("best_epoch") or epochs
            tad.fit((tpipe.transform(ex), ex.y), None, tcfg, {"seed": seed, "epochs": tep, "patience": 10 ** 6,
                                                              "threads": threads}, None)
            tp = tad.predict(tpipe.transform(ex), output_kind="auto")
            if ds.classification:
                budget.update(soft_targets=tp, kd_alpha=teacher["alpha"], kd_temperature=teacher["temperature"])
            else:
                y = (1 - teacher["alpha"]) * np.asarray(ex.y, np.float64) + teacher["alpha"] * tp
            recipe["distillation"] = {"teacher": teacher["candidate"], "alpha": teacher["alpha"],
                                      "temperature": teacher["temperature"] if ds.classification else None,
                                      "teacher_epochs": tep}
        info = ad.fit((Xf, y), None, config, budget, None)
        meta = ad.save(fdir / "model")
        (fdir / "pipeline.json").write_text(json.dumps({"view": pipe.view, "bands": pipe.bands, "state": pipe.state,
                                                        "front_end": fe}))
        np.save(fdir / "int8_calibration_inputs.npy", Xf[:int(q.get("calibration_examples", 256))])
        return ad, pipe, info, meta, recipe
    def _freeze_ensemble(self, pick, t, ds) -> dict:
        from .adapters.base import file_hash
        if not self.cfg["selection"]["refit"]:
            raise StudyError("an ensemble needs selection.refit: true")
        members = t["config"]["members"]
        fdir = self.dir / "final"
        if fdir.exists():
            shutil.rmtree(fdir)
        sc16 = self._dev_scale(ds, members[0]["config"])
        ex = preprocess.build(ds, np.arange(ds.n), self.cfg, members[0]["config"], scale=sc16)
        trials = {x["id"]: x for x in self.store.trials()}
        out = []
        for i, m in enumerate(members):
            mt = trials[m["trial"]]
            cand = registry.get(m["candidate"])
            fe_m = preprocess.front_end(self.cfg, m["config"])
            if fe_m["input_format"] == "int16":
                fe_m["input_scale"] = sc16
            _, _, info, meta, recipe = self._refit(cand, m["config"], mt, ds, ex, fe_m,
                                                   fdir / "members" / str(i), mt["result"].get("teacher"))
            out.append({**m, "dir": f"members/{i}", "sha256": meta["sha256"], "refit": recipe})
        (fdir / "pipeline.json").write_text(json.dumps({"view": "ensemble", "state": {}}))
        (fdir / "ensemble.json").write_text(json.dumps({"members": out}, indent=1, default=float))
        calib = self._calibration(t, ds, None, None, None, None)
        man = {"frozen_at": time.time(), "trial": pick["trial"], "candidate": "ensemble", "config": members[0]["config"],
               "config_hash": C.digest(t["config"]), "seeds": pick["seeds"], "primary_metric": self.primary,
               "dev_primary": pick["primary"], "dev_primary_std": pick["primary_std"],
               "refit": {"fit_on": "all development rows, every member"}, "fit": {},
               "model_sha256": file_hash(fdir / "ensemble.json"), "metric_basis": pick.get("metric_basis"),
               "threshold_policy": "argmax of the weighted mean of member probabilities" if ds.classification else None,
               "pick_rule": self.cfg["selection"].get("pick"), "objectives": self.objectives, "pareto": pick.get("pareto"),
               "calibration": calib, "deploy": self._deploy("ensemble", t["config"]),
               "ensemble": {"rule": "greedy forward selection with replacement on out-of-fold predictions (Caruana 2004)",
                            "members": out, "history": t["result"].get("history"),
                            "int8_members": [i for i, m in enumerate(out) if m.get("int8")]},
               "input_scale": sc16,
               "dataset_sha256": json.loads((self.dir / "dataset_manifest.json").read_text())["source"]["sha256"],
               "split_hash": json.loads((self.dir / "splits.json").read_text())["hash"],
               "config_digest": self.store.get("config_digest"), "resources": pick.get("resources")}
        write_json_atomic(self.dir / "selection_manifest.json", man, indent=1, default=float)
        return man
    def _freeze_forecast(self, pick, t, cand, ds) -> dict:
        from . import forecasting
        seed = int(self.cfg["protocol"]["seeds"][0])
        ad = forecasting.make(cand, self.cfg)
        b = forecasting.examples(ds, self.cfg, np.arange(ds.n), None, pick["config"], train=True)
        info = ad.fit(b, None, pick["config"], {"seed": seed, "epochs": t["result"].get("best_epoch")
                                                or EPOCHS.get(self.cfg["search"]["preset"], 30),
                                                "threads": self.cfg["execution"]["cpu_threads_per_trial"]}) or {}
        fdir = self.dir / "final"
        if fdir.exists():
            shutil.rmtree(fdir)
        meta = ad.save(fdir / "model")
        (fdir / "pipeline.json").write_text(json.dumps({"view": "series", "state": {}}))
        anomaly = None
        if cand.id == "ets_bank":                 # alarms from the one-step error, threshold on development data
            from . import online
            hist = [ds.target[r].astype(np.float64) for r in forecasting.series_index(ds).values()]
            res = online.bank_residuals(hist, ad.model)
            anomaly = online.alarm_threshold([np.abs(r) for r in res],
                                             float(self.cfg["calibration"].get("anomaly_far", 0.01)))
            anomaly["score"] = "|y - one-step forecast of the best member| / its running mean absolute error"
            anomaly["cusum"] = online.change_threshold(
                res, float(self.cfg["calibration"].get("change_per_1000", 1.0)),
                float(self.cfg["calibration"].get("change_k", 1.0)))
        f = self.dir / "trials" / str(t["id"]) / "predictions_dev.json"
        cal = None
        if f.exists():
            R = np.asarray(json.loads(f.read_text())["abs_residuals"], np.float64)
            if len(R):
                cal = forecasting.conformal(R, float(self.cfg["calibration"]["alpha"]))
        man = {"frozen_at": time.time(), "trial": pick["trial"], "candidate": pick["candidate"], "config": pick["config"],
               "config_hash": C.digest(pick["config"]), "seeds": pick["seeds"], "primary_metric": self.primary,
               "dev_primary": pick["primary"], "dev_primary_std": pick["primary_std"], "metric_basis": "float",
               "refit": {"fit_on": "all development history (sliding windows)", "seed": seed}, "fit": info,
               "model_sha256": meta.get("sha256"), "calibration": cal, "anomaly": anomaly,
               "threshold_policy": ("anomaly alarm: score > conformal threshold at false-alarm rate "
                                    f"{anomaly['far']}") if anomaly and anomaly.get("threshold") else None,
               "ensemble": None,
               "deploy": self._deploy(cand.id), "pick_rule": self.cfg["selection"].get("pick"),
               "objectives": self.objectives, "forecast": forecasting.settings(self.cfg),
               "dataset_sha256": json.loads((self.dir / "dataset_manifest.json").read_text())["source"]["sha256"],
               "split_hash": json.loads((self.dir / "splits.json").read_text())["hash"],
               "config_digest": self.store.get("config_digest"), "resources": pick.get("resources")}
        write_json_atomic(self.dir / "selection_manifest.json", man, indent=1, default=float)
        return man
    def _calibration(self, t, ds, ad, pipe, cal_part, cand) -> dict | None:
        """N7: calibration constants from out-of-fold predictions of the frozen configuration (classification,
        regression) or held-out normal data (anomaly threshold), on the INT8 twin when INT8 is the selection basis."""
        from . import calibration as CAL
        c = self.cfg["calibration"]
        use_q = (self.cfg.get("quantization") or {}).get("select_on") == "int8" and quantizable(cand) \
            and (self.cfg.get("quantization") or {}).get("mode") != "none"
        if self.cfg["task"] == "anomaly_detection":
            if not self.cfg["selection"]["refit"] or cal_part is None:
                return None
            Xc = pipe.transform(cal_part)
            out = CAL.anomaly_threshold(ad.predict(Xc), float(c["anomaly_far"]))
            if use_q:
                from .adapters.quant import int8_twin
                qa, _ = int8_twin(ad, np.load(self.dir / "final" / "int8_calibration_inputs.npy"))
                out["threshold_int8"] = CAL.anomaly_threshold(qa.predict(Xc), float(c["anomaly_far"]))["threshold"]
            return out
        f = self.dir / "trials" / str(t["id"]) / "predictions_dev.json"
        if not f.exists():
            return None
        oof = json.loads(f.read_text())
        key = "pred_int8" if use_q and oof.get("pred_int8") else "pred"
        seed0 = oof["seed"][0] if oof["seed"] else None
        m = np.array([s_ == seed0 for s_ in oof["seed"]])          # one prediction per example (first seed)
        y = np.asarray(oof["y"])[m]
        pred = np.asarray(oof[key], np.float64)[m]
        groups = np.asarray(oof["group"], dtype=object)[m] if oof["group"] and oof["group"][0] is not None else None
        if ds.classification:
            if c["classification"] == "none":
                return None
            out = CAL.classification(pred, y.astype(np.int64), groups)
        else:
            out = CAL.regression(np.abs(y.astype(np.float64) - pred), float(c["alpha"]), float(c["adaptive_gamma"]), groups)
        out["basis"] = "int8" if key == "pred_int8" else "float"
        return out
    def _final(self):
        man = json.loads((self.dir / "selection_manifest.json").read_text())
        meta_ds = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        from .adapters.base import file_hash, read_meta
        if man.get("ensemble"):
            from .ensemble import EnsembleModel, Passthrough
            if file_hash(self.dir / "final" / "ensemble.json") != man["model_sha256"]:
                raise StudyError("the final ensemble does not match the frozen selection manifest")
            mem = []
            for m_ in man["ensemble"]["members"]:
                mdir = self.dir / "final" / m_["dir"]
                if read_meta(mdir / "model")["sha256"] != m_["sha256"]:
                    raise StudyError(f"ensemble member {m_['dir']} does not match the frozen selection manifest")
                ad = self._adapter_for(registry.get(m_["candidate"]), meta_ds)
                ad.load(mdir / "model")
                p = json.loads((mdir / "pipeline.json").read_text())
                pipe = preprocess.Pipeline(p["view"], p.get("bands", 4))
                pipe.state = p["state"]
                mem.append((ad, pipe, float(m_["weight"])))
            return man, None, EnsembleModel(mem), Passthrough()
        cand = registry.get(man["candidate"])
        mdir = self.dir / "final" / "model"
        m = read_meta(mdir)
        if m["sha256"] != man["model_sha256"]:
            raise StudyError("the final model does not match the frozen selection manifest")
        ad = self._adapter_for(cand, meta_ds)
        ad.load(mdir)
        p = json.loads((self.dir / "final" / "pipeline.json").read_text())
        pipe = preprocess.Pipeline(p["view"], p.get("bands", 4))
        pipe.state = p["state"]
        return man, cand, ad, pipe
    def _adapter_for(self, cand, meta_ds):
        if meta_ds["task"] == "forecasting":
            from . import forecasting
            ad = forecasting.make(cand, self.cfg)
        elif cand.adapter == "classical":
            from .adapters.classical import ClassicalAdapter
            ad = ClassicalAdapter(cand.family, meta_ds["task"].endswith("classification"), len(meta_ds["classes"]))
        elif cand.adapter == "custom":
            from .plugins import make_custom
            ad = make_custom(cand, task=meta_ds["task"], n_classes=len(meta_ds["classes"]),
                             classification=meta_ds["task"].endswith("classification"),
                             causal=bool(self.cfg["protocol"].get("causal", True)))
        elif cand.adapter == "foundation":
            from .adapters.foundation import FoundationAdapter
            ad = FoundationAdapter(cand.family, meta_ds["task"].endswith("classification"), len(meta_ds["classes"]))
        elif cand.adapter == "anomaly":
            from .adapters.anomaly import ClassicalAnomaly
            ad = ClassicalAnomaly(cand.family)
        elif cand.adapter == "anomaly_ae":
            from .adapters.anomaly import AEAnomaly
            ad = AEAnomaly()
        elif cand.adapter == "rocket":
            from .adapters.rocket import RocketAdapter
            ad = RocketAdapter(meta_ds["task"].endswith("classification"), len(meta_ds["classes"]), cand.family)
        elif cand.adapter == "pretrained_anomaly":
            from .adapters.pretrained_anomaly import PretrainedAnomaly
            ad = PretrainedAnomaly(cand.family)
        else:
            from .adapters.deep import DeepAdapter
            ad = DeepAdapter(cand.family, meta_ds["task"].endswith("classification"), len(meta_ds["classes"]))
        return ad
    # -- sealed test ----------------------------------------------------------------------------------------------
    def evaluate_sealed(self) -> dict:
        lk = self._lock()                          # check-then-write of the one-time test under the study lock
        try:
            return self._evaluate_sealed()
        finally:
            self._unlock(lk)

    def _evaluate_sealed(self) -> dict:
        if not (self.dir / "selection_manifest.json").exists():
            raise StudyError("freeze the selection first; the test set opens only for a frozen selection")
        out = self.dir / "final_test_metrics.json"
        if out.exists():
            raise StudyError("the sealed test set was already used for this study; a new evaluation is a new "
                             "(exploratory) study and cannot reuse this test as independent confirmation")
        if not self.cfg["selection"]["refit"]:
            raise StudyError("evaluation needs the refitted final model (selection.refit: true)")
        man, cand, ad, pipe = self._final()
        from . import calibration as CAL
        ds = load_subset(self.dir / "sealed" / "test.npz")
        if self.cfg["task"] == "forecasting":
            from . import forecasting
            ev = forecasting.evaluate(load_subset(self.dir / "data" / "dev.npz"), ds, self.cfg, ad, man["config"],
                                      man.get("calibration"), man.get("anomaly"))
            prim = M.value(ev["metrics"], self.primary)
            res = {"opened_at": time.time(), "selection": man["trial"], "candidate": man["candidate"], "n": ev["n"],
                   "metrics": ev["metrics"], "primary": prim, "metric_basis": "float", "dev_primary": man["dev_primary"],
                   "generalization_gap": (prim - man["dev_primary"]) if prim is not None else None,
                   "per_group": ev["per_group"], "worst_group": None, "bootstrap_by_group": None,
                   "anomaly": ev.get("anomaly")}
            write_json_atomic(out, res, indent=1, default=float)
            (self.dir / "predictions_test.json").write_text(json.dumps({"id": ev["ids"], "pred": ev["pred"]}, default=float))
            self.write_report(res)
            return res
        ex = preprocess.build(ds, np.arange(ds.n), self.cfg, man["config"], scale=self._frozen_scale(man))
        if not len(ex):
            raise StudyError("the test partition produced no examples")
        X = pipe.transform(ex)
        pred = ad.predict(X, output_kind="auto")
        q = self.cfg.get("quantization") or {}
        pred_q = None
        ens_q = bool((man.get("ensemble") or {}).get("int8_members"))
        if q.get("mode", "none") != "none" and quantizable(cand):
            from .adapters.quant import int8_twin
            qa, _ = int8_twin(ad, np.load(self.dir / "final" / "int8_calibration_inputs.npy"))
            pred_q = qa.predict(X, output_kind="auto")
        elif ens_q:                                # the ensemble was blended with INT8 members: test it the same way
            from .adapters.quant import int8_twin
            from .ensemble import EnsembleModel
            mq = []
            for i, (m_ad, m_pipe, w_) in enumerate(ad.members):
                if i in man["ensemble"]["int8_members"]:
                    mdir = self.dir / "final" / man["ensemble"]["members"][i]["dir"]
                    m_ad, _ = int8_twin(m_ad, np.load(mdir / "int8_calibration_inputs.npy"))
                mq.append((m_ad, m_pipe, w_))
            pred_q = EnsembleModel(mq).predict(X, output_kind="auto")
        rul = self.primary == "rul_score" or "rul" in str(self.cfg["data"].get("target", "")).lower()
        n_cls = len(ds.classes)
        cal = man.get("calibration") or {}
        use_q = (man.get("metric_basis", "float").startswith("int8") or ens_q) and pred_q is not None
        task = self.cfg["task"]
        extra = {}
        if task == "anomaly_detection":
            kw = dict(groups=ex.groups, times=ex.times, debounce=int(self.cfg["anomaly"].get("debounce", 1)),
                      tolerance=int(self.cfg["anomaly"].get("tolerance", 0)), step_seconds=self.cfg["data"].get("step_seconds"))
            m = M.anomaly(ex.y, pred, cal.get("threshold", float("inf")), **kw)
            if pred_q is not None:
                extra["int8"] = M.anomaly(ex.y, pred_q, cal.get("threshold_int8", cal.get("threshold", float("inf"))), **kw)
            pg = {}
        else:
            m = M.compute(task, ex.y, pred, n_cls, rul)
            if pred_q is not None:
                extra["int8"] = {k: v for k, v in M.compute(task, ex.y, pred_q, n_cls, rul).items() if k != "confusion"}
            pg = M.per_group(task, ex.y, pred_q if use_q else pred, ex.groups, self.primary, n_cls, rul)
            base = pred_q if use_q else pred
            if ds.classification and cal.get("temperature"):
                pc = CAL.apply_temperature(base, cal["temperature"])
                extra["calibration"] = {"temperature": cal["temperature"], "ece_raw": CAL.ece(base, ex.y),
                                        "ece_calibrated": CAL.ece(pc, ex.y),
                                        "log_loss_raw": M.value(M.compute(task, ex.y, base, n_cls), "log_loss"),
                                        "log_loss_calibrated": M.value(M.compute(task, ex.y, pc, n_cls), "log_loss")}
            elif not ds.classification and cal.get("q") is not None:
                extra["intervals"] = CAL.evaluate_intervals(ex.y, base, cal, ex.groups, ex.times)
        prim = M.value(extra["int8"], self.primary) if use_q else M.value(m, self.primary)
        rb = self.cfg.get("robustness") or {}
        if rb.get("enabled", True) and len(ex):    # L5: shift tests in this same (single) opening
            from . import robustness as RB
            RB.resolve(self.cfg)
            names = rb.get("perturbations") or (RB.DEFAULT + RB.registered())
            if task == "anomaly_detection":
                sc = lambda p: M.value(M.anomaly(ex.y, p, cal.get("threshold", float("inf")), **kw), self.primary)  # noqa: E731
            else:
                sc = lambda p: M.value(M.compute(task, ex.y, p, n_cls, rul), self.primary)                      # noqa: E731
            rr = RB.run(ex, lambda e: ad.predict(pipe.transform(e), output_kind="auto"), sc, names,
                        int(self.cfg["protocol"]["seeds"][0]))
            base = M.value(m, self.primary)
            extra["robustness"] = {"basis": "float", "clean": base, "perturbed": rr,
                                   "delta": {k: (v - base) if isinstance(v, (int, float)) and base is not None else None
                                             for k, v in rr.items()}}
        res = {"opened_at": time.time(), "selection": man["trial"], "candidate": man["candidate"], "n": len(ex),
               "metrics": m, "primary": prim,
               "metric_basis": ("blend with int8 (simulated) members, as on development" if ens_q else
                                "int8 (simulated)") if use_q else "float",
               "primary_float": M.value(m, self.primary), "dev_primary": man["dev_primary"],
               "generalization_gap": (prim - man["dev_primary"]) if prim is not None else None,
               "per_group": pg, "worst_group": M.worst_group(pg, self.primary, self.lower_better) if pg else None,
               "bootstrap_by_group": M.group_bootstrap(task, ex.y, pred_q if use_q else pred, ex.groups, self.primary, n_cls, rul)
               if task != "anomaly_detection" else None,
               "classes": ds.classes, **extra}
        write_json_atomic(out, res, indent=1, default=float)
        (self.dir / "predictions_test.json").write_text(json.dumps(
            {"id": ex.ids.tolist(), "y": np.asarray(ex.y).tolist(), "pred": pred.tolist()}, default=float))
        self.write_report(res)
        return res
    # -- inference -------------------------------------------------------------------------------------------------
    def predict(self, X=None, columns: dict | None = None, proba: bool = False) -> dict:
        """Predictions of the frozen, refitted model on new data (no labels needed). Classification: labels (and
        temperature-calibrated probabilities with proba=True); regression: values (and conformal intervals);
        anomaly: scores and alarms at the frozen threshold."""
        man, cand, ad, pipe = self._final()
        meta = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        task = self.cfg["task"]
        if task == "forecasting":                  # columns hold recent history; forecast the next horizon per series
            from . import forecasting
            cols = {k: D._as_column(v) for k, v in (columns or {}).items()}
            if not cols:
                raise StudyError("forecasting predict() takes columns (recent history of each series)")
            ds = D._from_columns(task, cols, self.cfg["data"])
            b = forecasting.Batch(*(_last_context(ds, self.cfg, man["config"])))
            point, quant = ad.predict(b)
            res = {"series": b.series, "point": point.tolist()}
            if quant is not None:
                res["quantiles"] = quant.tolist()
            elif (man.get("calibration") or {}).get("q_by_horizon"):
                qh = np.asarray(man["calibration"]["q_by_horizon"])
                res["interval"] = np.stack([point - qh, point + qh], -1).tolist()
            return res
        notes = []
        if columns is not None:
            cols = {k: D._as_column(v) for k, v in columns.items()}
            d = dict(self.cfg["data"])
            d.pop("weight", None)                      # sample weights are a training input, not needed to predict
            # the training feature list and its categoricals (never the incoming column order)
            feats, cats = list(meta["features"]), list(meta.get("categorical") or [])
            missing = [f for f in feats if f not in cols]
            if missing:
                raise StudyError(f"predict(): missing feature column(s) {missing}; the model was trained on "
                                 f"{feats}")
            need = set(feats) | {d.get(k) for k in ("entity", "run", "time") if d.get(k)} | {d.get("target")}
            extra = [c for c in cols if c not in need]
            if extra:
                notes.append(f"ignored column(s) not used by the model: {extra[:20]}")
                for c in extra:
                    cols.pop(c)
            for f in feats:                            # a numeric feature sent as text: parse it, never one-hot it
                if f not in cats and cols[f].dtype == object:
                    try:
                        cols[f] = cols[f].astype(np.float64)
                    except (TypeError, ValueError):
                        raise StudyError(f"predict(): feature {f!r} must be numeric (as in training)") from None
            d.update(features=feats, categorical=cats)
            tgt = d.get("target")
            n = len(next(iter(cols.values())))
            if tgt and tgt not in cols:                # labels are not needed to predict
                cols[tgt] = np.array([meta["classes"][0] if meta["classes"] else 0] * n, dtype=object)
            ds = D._from_columns(task, cols, d)
            ds.categorical = [c for c in ds.categorical if c in cats]
        else:
            X = np.asarray(X)
            y = np.zeros(len(X), np.int64) if meta["classes"] else np.zeros(len(X))
            h = {"X": X, "y": y}
            if meta["classes"]:
                h["classes"] = meta["classes"]
            ds = D._from_handle(task, h)
        ex = preprocess.build(ds, np.arange(ds.n), self.cfg, man["config"], scale=self._frozen_scale(man))
        out = ad.predict(pipe.transform(ex), output_kind="auto")
        cal = man.get("calibration") or {}
        res = {"ids": ex.ids.tolist(), "groups": ex.groups.tolist() if ex.groups is not None else None}
        if notes:
            res["notes"] = notes
        if task == "anomaly_detection":
            thr = cal.get("threshold", float("inf"))
            res.update(score=out.tolist(), alarm=(out > thr).tolist(), threshold=thr)
        elif meta["classes"]:
            from . import calibration as CAL
            p = CAL.apply_temperature(out, cal["temperature"]) if cal.get("temperature") else out
            res["label"] = [meta["classes"][int(i)] for i in p.argmax(1)]
            if proba:
                res["proba"] = p.tolist()
                res["classes"] = meta["classes"]
        else:
            res["value"] = out.tolist()
            if cal.get("q") is not None:
                res["interval"] = [[float(v - cal["q"]), float(v + cal["q"])] for v in out]
        return res
    # -- reports --------------------------------------------------------------------------------------------------
    def write_report(self, test: dict | None = None):
        from . import report
        report.write(self, test)
    # -- export -----------------------------------------------------------------------------------------------------
    def export(self, fmt: str = "onnx", tolerance: float = 1e-4) -> dict:
        if not ((self.dir / "final" / "model").exists() or (self.dir / "final" / "ensemble.json").exists()):
            raise StudyError("freeze (with refit) before exporting")
        man, cand, ad, pipe = self._final()
        out = self.dir / "export"
        out.mkdir(exist_ok=True)
        (out / "preprocessing.json").write_text(json.dumps({"view": pipe.view, "state": pipe.state}, indent=1))
        if man.get("calibration"):                 # N7 constants travel with every export
            (out / "calibration.json").write_text(json.dumps(man["calibration"], indent=1, default=float))
        if fmt == "native":
            shutil.copytree(self.dir / "final", out / "native", dirs_exist_ok=True)
            return {"format": "native", "path": str(out / "native")}
        if fmt == "c":                             # on-device forecasters: the engine's C runtime
            if cand is None or not cand.deploy.get("c"):
                raise StudyError("C export is for on-device forecasters (ets_online, theta_online)")
            from . import cexport
            return cexport.forecast(self, man, cand, ad, out)
        if fmt != "onnx":
            raise StudyError("export formats: onnx, native, c")
        if cand is None:
            raise StudyError("an ensemble exports natively (use --format native): one model file per member")
        if cand.adapter in ("anomaly", "forecast", "foundation", "custom", "pretrained_anomaly", "rocket"):
            raise StudyError(f"{cand.id} exports natively only (use --format native); ONNX for it is ongoing")
        ds = load_subset(self.dir / "data" / "dev.npz")
        ex = preprocess.build(ds, np.arange(min(ds.n, 4000)), self.cfg, man["config"], scale=self._frozen_scale(man))
        X = pipe.transform(ex)[:64]
        if cand.adapter in ("deep", "anomaly_ae"):
            path = ad.export_onnx(out / "model.onnx")
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            ref = ad.net(__import__("torch").tensor(X)).detach().numpy()
            got = sess.run(None, {"x": X.astype(np.float32)})[0]
        elif cand.adapter in ("anomaly", "forecast", "foundation", "custom", "pretrained_anomaly", "rocket"):
            raise StudyError(f"{cand.id} exports natively only (use --format native); ONNX for it is ongoing")
        else:
            try:
                from skl2onnx import to_onnx
            except ImportError:
                raise StudyError("ONNX export of classical models needs skl2onnx (ongoing: not installed here); "
                                 "use --format native") from None
            onx = to_onnx(ad.model, X[:1].astype(np.float32))
            path = out / "model.onnx"
            path.write_bytes(onx.SerializeToString())
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            outs = sess.run(None, {sess.get_inputs()[0].name: X.astype(np.float32)})
            got = np.asarray(outs[-1] if ds.classification else outs[0], np.float64)
            if ds.classification and got.dtype == object:
                got = np.array([[d[k] for k in sorted(d)] for d in outs[-1]])
            ref = ad.predict(X)
        diff = float(np.max(np.abs(np.asarray(got, np.float64).reshape(len(X), -1) - np.asarray(ref, np.float64).reshape(len(X), -1))))
        rep = {"format": "onnx", "path": str(path), "parity_max_abs_diff": diff, "tolerance": tolerance,
               "parity_inputs": int(len(X)), "verified": diff <= tolerance,
               "note": "inputs are the preprocessed model inputs; preprocessing.json holds the fold-local pipeline"}
        (out / "export_report.json").write_text(json.dumps(rep, indent=1))
        if not rep["verified"]:
            raise StudyError(f"exported model differs from the native one by {diff:g} > {tolerance:g}")
        return rep
    # -- replay -----------------------------------------------------------------------------------------------------
    def replay(self, trial_id: int, tolerance: float = 1e-4) -> dict:
        t = next((x for x in self.store.trials() if x["id"] == trial_id), None)
        if not t or t["status"] != "COMPLETED":
            raise StudyError(f"trial {trial_id} is not a completed trial")
        spec = self._spec(f"replay-{trial_id}", t["candidate"], t["config"], t["seeds"], t["fidelity"], t["stage"])
        res = run_trial(spec)
        a, b = t["result"]["primary"], res.get("primary")
        ok = b is not None and abs(a - b) <= tolerance * max(1.0, abs(a))
        shutil.rmtree(self.dir / "trials" / f"replay-{trial_id}", ignore_errors=True)
        return {"trial": trial_id, "recorded": a, "replayed": b, "tolerance": tolerance, "reproduced": ok}


def _last_context(ds, cfg, trial_cfg):
    """Forecast inputs from the end of each series' history (future covariates must extend H steps past it)."""
    from . import forecasting
    fs = forecasting.settings(cfg)
    L = int((trial_cfg or {}).get("window") or fs["context"])
    H = fs["horizon"]
    pc = list(cfg["data"].get("past_covariates") or [])
    fc = list(cfg["data"].get("future_covariates") or [])
    Y, P, Fu, O, S, ids, ser = [], [], [], [], [], [], []
    for e, r in forecasting.series_index(ds).items():
        y = ds.target[r].astype(np.float32)
        hist = r[:len(r) - (H if fc else 0)]           # with future covariates, the last H rows carry only them
        yh = ds.target[hist].astype(np.float32)
        if len(hist) < L:
            raise StudyError(f"series {e}: {len(hist)} steps of history, the model needs {L}")
        Y.append(yh[-L:]); O.append(np.zeros(H, np.float32)); S.append(yh)
        P.append(forecasting._cov(ds, pc, hist[-L:])); Fu.append(forecasting._cov(ds, fc, r[len(hist):len(hist) + H]))
        ids.append(f"{e}|{ds.time[hist[-1]]:g}"); ser.append(e)
        del y
    return np.stack(Y), np.stack(P), np.stack(Fu), np.stack(O), S, ids, ser
