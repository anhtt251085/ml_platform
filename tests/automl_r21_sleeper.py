# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""A model whose training never ends (round 21 lifecycle tests: cancel a study while a trial runs)."""

import time


class Sleeper:
    def __init__(self, task, n_classes, classification, causal):
        self.n_classes = n_classes

    def fit(self, train, valid, config, budget, callbacks=None):
        time.sleep(3600)
        return {"params": 0}

    def predict(self, X, *, output_kind="auto"):
        raise RuntimeError("never trained")

    def save(self, path):
        raise RuntimeError("never trained")

    def load(self, path):
        raise RuntimeError("never trained")
