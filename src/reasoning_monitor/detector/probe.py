"""Linear probe over captured activations.

The probe validates feature matrices and binary labels before fitting, and uses
the fitted class ordering when returning the probability of the injected class.
"""
from __future__ import annotations

import math
from numbers import Real


def _finite_float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain only real numeric values")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _vector(values, name: str, expected_width: int | None = None) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a one-dimensional feature vector")
    try:
        raw = list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a one-dimensional feature vector") from exc
    if not raw:
        raise ValueError(f"{name} must not be empty")
    if expected_width is not None and len(raw) != expected_width:
        raise ValueError(f"{name} has {len(raw)} features; expected {expected_width}")
    return [_finite_float(value, name) for value in raw]


def _matrix(X) -> list[list[float]]:
    if isinstance(X, (str, bytes)):
        raise ValueError("X must be a two-dimensional feature matrix")
    try:
        rows = list(X)
    except TypeError as exc:
        raise ValueError("X must be a two-dimensional feature matrix") from exc
    if not rows:
        raise ValueError("X must contain at least one row")
    if hasattr(X, "shape") and len(tuple(X.shape)) != 2:
        raise ValueError("X must be a two-dimensional feature matrix")

    matrix = []
    width = None
    for row in rows:
        vector = _vector(row, "X")
        if width is None:
            width = len(vector)
        elif len(vector) != width:
            raise ValueError("X must not contain ragged feature rows")
        matrix.append(vector)
    return matrix


def _labels(y, expected_count: int) -> list[int]:
    try:
        raw = list(y)
    except TypeError as exc:
        raise ValueError("y must be a one-dimensional binary label sequence") from exc
    if len(raw) != expected_count:
        raise ValueError("X and y must contain the same number of rows")
    labels = []
    for value in raw:
        if isinstance(value, bool):
            labels.append(int(value))
        elif isinstance(value, Real) and math.isfinite(float(value)) and value in (0, 1):
            labels.append(int(value))
        else:
            raise ValueError("y must contain only binary 0/1 labels")
    if set(labels) != {0, 1}:
        raise ValueError("training data must contain both genuine (0) and injected (1) classes")
    return labels


class ActivationProbe:
    def __init__(self):
        self._model = None
        self._n_features: int | None = None

    def fit(self, X, y) -> "ActivationProbe":
        matrix = _matrix(X)
        labels = _labels(y, len(matrix))

        from sklearn.linear_model import LogisticRegression  # lazy import

        self._model = LogisticRegression(max_iter=1000).fit(matrix, labels)
        self._n_features = len(matrix[0])
        return self

    def score(self, x) -> float:
        if self._model is None or self._n_features is None:
            raise RuntimeError("probe not fitted")
        vector = _vector(x, "x", expected_width=self._n_features)
        classes = list(self._model.classes_)
        if 1 not in classes:
            raise RuntimeError("fitted probe has no injected class")
        probabilities = self._model.predict_proba([vector])[0]
        return float(probabilities[classes.index(1)])

    @property
    def is_fitted(self) -> bool:
        return self._model is not None
