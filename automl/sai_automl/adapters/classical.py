# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Classical adapters: scikit-learn families and gradient-boosting libraries (XGBoost, LightGBM, CatBoost).

Inputs are the fold-local pipeline's float matrices (tabular features, or window features for sequences).
Checkpoints are pickles of our own estimators; their SHA-256 is recorded at save and verified before load, so an
artifact that was replaced is refused (never unpickle an unverified file)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .base import Unsupported, file_hash, read_meta, write_meta


def _elasticnet_penalty() -> dict:
    """scikit-learn 1.8 made l1_ratio alone select the elastic-net penalty and deprecated `penalty` (removed in
    1.10); older versions ignore l1_ratio unless penalty="elasticnet" is given."""
    import re

    import sklearn
    m = re.match(r"(\d+)\.(\d+)", sklearn.__version__)
    return {} if m and (int(m[1]), int(m[2])) >= (1, 8) else {"penalty": "elasticnet"}


def _new(cls, _dropped: list | None = None, **kw):
    """Construct an estimator with only the keyword arguments its installed version accepts (library drift: e.g.
    scikit-learn 1.10 removed LogisticRegression(penalty=...)). Dropped ones are appended to `_dropped` so the
    trial reports them instead of crashing on a TypeError deep inside the library."""
    import inspect
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):               # no introspectable signature: pass everything
        return cls(**kw)
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return cls(**kw)                          # **kwargs (XGBoost, LightGBM): the library validates them
    gone = sorted(k for k in kw if k not in params)
    if gone and _dropped is not None:
        _dropped.append(f"{cls.__name__}: {', '.join(gone)} not accepted by the installed version (ignored)")
    return cls(**{k: v for k, v in kw.items() if k in params})


def _make(family: str, classification: bool, cfg: dict, seed: int, threads: int, dropped: list | None = None):
    import functools
    _n = functools.partial(_new, _dropped=dropped)
    if family == "dummy":
        from sklearn.dummy import DummyClassifier, DummyRegressor
        return DummyClassifier(strategy="prior") if classification else DummyRegressor(strategy="mean")
    if family == "linear":
        from sklearn.linear_model import LogisticRegression, Ridge
        return (_n(LogisticRegression, C=cfg.get("C", 1.0), max_iter=2000) if classification
                else _n(Ridge, alpha=cfg.get("alpha", 1.0)))
    if family == "elastic_net":
        from sklearn.linear_model import ElasticNet, LogisticRegression
        if classification:
            return _n(LogisticRegression, solver="saga", C=cfg.get("C", 1.0), l1_ratio=cfg.get("l1_ratio", 0.5),
                        max_iter=3000, random_state=seed, **_elasticnet_penalty())
        return _n(ElasticNet, alpha=cfg.get("alpha", 0.01), l1_ratio=cfg.get("l1_ratio", 0.5), max_iter=5000)
    if family in ("random_forest", "extra_trees"):
        from sklearn import ensemble as E
        cls = {("random_forest", True): E.RandomForestClassifier, ("random_forest", False): E.RandomForestRegressor,
               ("extra_trees", True): E.ExtraTreesClassifier, ("extra_trees", False): E.ExtraTreesRegressor}[(family, classification)]
        return _n(cls, n_estimators=cfg.get("n_estimators", 200), max_depth=cfg.get("max_depth"),
                   min_samples_leaf=cfg.get("min_samples_leaf", 1), max_features=cfg.get("max_features", "sqrt"),
                   random_state=seed, n_jobs=threads)
    if family == "hist_gb":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        cls = HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
        return _n(cls, learning_rate=cfg.get("learning_rate", 0.1), max_leaf_nodes=cfg.get("max_leaf_nodes", 31),
                   l2_regularization=cfg.get("l2", 0.0), max_iter=cfg.get("max_iter", 200),
                   min_samples_leaf=cfg.get("min_samples_leaf", 20), random_state=seed)
    if family == "mlp":
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        cls = MLPClassifier if classification else MLPRegressor
        return _n(cls, hidden_layer_sizes=(cfg.get("width", 64),) * cfg.get("layers", 2), alpha=cfg.get("alpha", 1e-4),
                    learning_rate_init=cfg.get("lr", 1e-3), max_iter=cfg.get("max_iter", 300), early_stopping=True,
                    random_state=seed)
    if family == "xgboost":
        import xgboost as xgb
        cls = xgb.XGBClassifier if classification else xgb.XGBRegressor
        return cls(n_estimators=cfg.get("n_estimators", 300), max_depth=cfg.get("max_depth", 6),
                   learning_rate=cfg.get("learning_rate", 0.1), subsample=cfg.get("subsample", 1.0),
                   colsample_bytree=cfg.get("colsample_bytree", 1.0), min_child_weight=cfg.get("min_child_weight", 1.0),
                   reg_lambda=cfg.get("reg_lambda", 1.0), random_state=seed, n_jobs=threads)
    if family == "lightgbm":
        import lightgbm as lgb
        cls = lgb.LGBMClassifier if classification else lgb.LGBMRegressor
        return cls(n_estimators=cfg.get("n_estimators", 300), num_leaves=cfg.get("num_leaves", 31),
                   learning_rate=cfg.get("learning_rate", 0.1), min_child_samples=cfg.get("min_child_samples", 20),
                   colsample_bytree=cfg.get("colsample_bytree", 1.0), subsample=cfg.get("subsample", 1.0),
                   subsample_freq=1 if cfg.get("subsample", 1.0) < 1.0 else 0, reg_lambda=cfg.get("reg_lambda", 1e-3),
                   random_state=seed, n_jobs=threads, verbose=-1)
    if family == "catboost":
        import catboost as cb
        cls = cb.CatBoostClassifier if classification else cb.CatBoostRegressor
        return cls(iterations=cfg.get("iterations", 300), depth=cfg.get("depth", 6),
                   learning_rate=cfg.get("learning_rate", 0.1), random_seed=seed, thread_count=threads, verbose=False)
    raise Unsupported(f"unknown classical family {family}")


def _early_stopping_ok(y, classification: bool, fraction: float = 0.1) -> bool:
    """scikit-learn's MLP early stopping holds out `fraction` of the training data (stratified for a classifier):
    it fails on tiny data or a class with one example, so it is only switched on when that split exists."""
    n = len(y)
    n_val = int(np.ceil(fraction * n))
    if not classification:
        return n_val >= 2 and n - n_val >= 2
    _, counts = np.unique(y, return_counts=True)
    return counts.min() >= 2 and n_val >= len(counts) and n - n_val >= len(counts)


class ClassicalAdapter:
    def __init__(self, family: str, classification: bool, n_classes: int = 0):
        self.family, self.classification, self.n_classes = family, classification, n_classes
        self.model = None
        self.labels = None              # training labels when they were re-encoded to 0..k-1 (classes_ index them)

    def fit(self, train, valid, config: dict, budget: dict, callbacks=None) -> dict:
        X, y = train
        X, y = np.asarray(X), np.asarray(y)
        seed = int(budget.get("seed", 0))
        if X.shape[0] == 0:
            raise ValueError("empty training partition")
        if len(y) != X.shape[0]:
            raise ValueError(f"{X.shape[0]} training examples but {len(y)} targets")
        notes, dropped = [], []
        self.labels = None
        present = np.unique(y) if self.classification else None
        if self.classification and len(present) < 2:
            # one class in this fold's training data (extreme imbalance, tiny data): every family either refuses
            # it or learns a constant, so the constant (prior) predictor is used and said so
            from sklearn.dummy import DummyClassifier
            self.model = DummyClassifier(strategy="prior")
            notes.append(f"only class {present[0]!r} in the training partition: constant prior predictor used")
        else:
            self.model = _make(self.family, self.classification, config, seed, int(budget.get("threads", 1)),
                               dropped)
            if self.classification and not np.array_equal(present, np.arange(len(present))):
                # labels must be 0..k-1 for some libraries (XGBoost) when a class is absent from the fold
                self.labels = present
                y = np.searchsorted(present, y)
            if self.family == "mlp" and not _early_stopping_ok(y, self.classification):
                self.model.set_params(early_stopping=False)
                notes.append("too few examples per class for a validation split: MLP early stopping off")
        w = budget.get("sample_weight")
        if w is not None and self.accepts_sample_weight():
            self.model.fit(X, y, sample_weight=np.asarray(w, np.float64))
        else:
            self.model.fit(X, y)
        if callbacks:
            callbacks(step=1, fidelity=1.0)
        out = {"params": self._n_params()}
        if w is not None:
            out["sample_weight"] = "used" if self.accepts_sample_weight() else "ignored (the estimator takes none)"
        notes += dropped
        if notes:
            out["notes"] = notes
        return out

    def accepts_sample_weight(self) -> bool:
        """The estimator's fit() takes sample_weight (data.weight is then used; otherwise ignored with a note)."""
        import inspect
        try:
            m = self.model if self.model is not None else _make(self.family, self.classification, {}, 0, 1)
            return "sample_weight" in inspect.signature(m.fit).parameters
        except Exception:                        # noqa: BLE001 - unknown / unavailable family: no weights
            return False

    def _n_params(self):
        m = self.model
        if hasattr(m, "coef_"):
            return int(np.size(m.coef_) + np.size(getattr(m, "intercept_", 0)))
        if hasattr(m, "estimators_") and isinstance(m.estimators_, list):
            return int(sum(e.tree_.node_count for e in m.estimators_ if hasattr(e, "tree_")))
        return None

    def predict(self, X, *, output_kind: str = "auto") -> np.ndarray:
        if self.classification:
            p = np.asarray(self.model.predict_proba(X), np.float64)        # some libraries return float32
            classes = list(getattr(self.model, "classes_", range(p.shape[1])))
            if self.labels is not None:                                   # re-encoded labels -> the original ones
                classes = [self.labels[int(c)] for c in classes]
            width = self.n_classes or (int(max(classes)) + 1 if self.labels is not None else 0)
            if width and (len(classes) != width or self.labels is not None):  # a class absent from the fold's data
                full = np.zeros((len(X), width))
                for j, c in enumerate(classes):
                    full[:, int(c)] = p[:, j]
                p = full
            return p
        if output_kind == "probabilities":
            raise Unsupported("a regressor has no probabilities")
        return np.asarray(self.model.predict(X), np.float64)

    def save(self, path: Path) -> dict:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        f = path / "model.pkl"
        f.write_bytes(pickle.dumps(self.model, protocol=5))
        meta = {"adapter": "classical", "family": self.family, "classification": self.classification,
                "n_classes": self.n_classes, "sha256": file_hash(f),
                "labels": None if self.labels is None else np.asarray(self.labels).tolist()}
        write_meta(path, meta)
        return meta

    def load(self, path: Path):
        meta = read_meta(path)
        f = Path(path) / "model.pkl"
        if file_hash(f) != meta["sha256"]:
            raise RuntimeError(f"checkpoint {f} does not match its recorded hash; refusing to load it")
        self.model = pickle.loads(f.read_bytes())
        lab = meta.get("labels")
        self.labels = None if lab is None else np.asarray(lab)
