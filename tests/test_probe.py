import sys
import types
from unittest import mock

from reasoning_monitor.detector.probe import ActivationProbe


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def test_invalid_matrices_and_labels_are_rejected_before_fitting():
    bad_matrices = (
        [], [0.1, 0.2], [[0.1], [0.2, 0.3]], [[]],
        [[float("nan")]], [[float("inf")]],
    )
    for X in bad_matrices:
        expected = TypeError if X == [0.1, 0.2] else ValueError
        _raises(expected, lambda X=X: ActivationProbe().fit(X, [0] * len(X)))
    for X in ([["bad"]], [[True]]):
        _raises(TypeError, lambda X=X: ActivationProbe().fit(X, [0] * len(X)))
    for y in ([], [0], [0, 0], [0, 2], [0, "1"], [0, float("nan")]):
        _raises(ValueError, lambda y=y: ActivationProbe().fit([[0.1], [0.2]], y))


class _FakeLogisticRegression:
    def __init__(self, max_iter=1000):
        self.max_iter = max_iter
        self.classes_ = [1, 0]

    def fit(self, X, y):
        self.fit_X = X
        self.fit_y = y
        return self

    def predict_proba(self, X):
        return [[0.75, 0.25] for _ in X]


def _fake_sklearn():
    sklearn = types.ModuleType("sklearn")
    sklearn.__path__ = []
    linear_model = types.ModuleType("sklearn.linear_model")
    linear_model.LogisticRegression = _FakeLogisticRegression
    sklearn.linear_model = linear_model
    return {"sklearn": sklearn, "sklearn.linear_model": linear_model}


def test_fit_validates_and_score_uses_fitted_class_order():
    with mock.patch.dict(sys.modules, _fake_sklearn()):
        probe = ActivationProbe().fit([[0.0, 0.1], [1.0, 0.9]], [0, 1])
        assert probe.is_fitted
        assert probe.score([0.2, 0.3]) == 0.75
        assert probe._model.fit_X == [[0.0, 0.1], [1.0, 0.9]]
        assert probe._model.fit_y == [0, 1]


def test_score_rejects_wrong_shape_and_nonfinite_values():
    with mock.patch.dict(sys.modules, _fake_sklearn()):
        probe = ActivationProbe().fit([[0.0, 0.1], [1.0, 0.9]], [0, 1])
        for value in ([0.1], [0.1, 0.2, 0.3], [], [0.1, float("nan")]):
            _raises(ValueError, lambda value=value: probe.score(value))
        _raises(TypeError, lambda: probe.score([0.1, "bad"]))


def test_score_before_fit_is_an_error():
    _raises(RuntimeError, lambda: ActivationProbe().score([0.1]))
