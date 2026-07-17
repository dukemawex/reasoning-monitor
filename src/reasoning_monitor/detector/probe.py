"""Linear probe over captured activations.

Trains a small classifier (genuine vs injected) on per-step activation vectors.
Kept intentionally minimal: numpy + logistic regression. The point is the
interface, not the model -- swap in anything that fits the same signature.
"""
from __future__ import annotations

from typing import Optional


class ActivationProbe:
    def __init__(self):
        self._model = None

    def fit(self, X, y) -> "ActivationProbe":
        from sklearn.linear_model import LogisticRegression  # lazy import

        self._model = LogisticRegression(max_iter=1000).fit(X, y)
        return self

    def score(self, x) -> float:
        if self._model is None:
            raise RuntimeError("probe not fitted")
        # probability that the step is 'injected'
        return float(self._model.predict_proba([x])[0][1])

    @property
    def is_fitted(self) -> bool:
        return self._model is not None
