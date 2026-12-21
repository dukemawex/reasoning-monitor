from reasoning_monitor.detector.evaluation import (
    binary_metrics,
    format_metric,
    trace_disjoint_split,
)


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def test_empty_metrics_are_all_undefined():
    result = binary_metrics([], [])
    assert result == {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "false_alert_rate": None,
    }
    assert format_metric(result["accuracy"]) == "n/a"


def test_undefined_precision_recall_and_false_alert_rate_are_not_zero():
    no_predicted_positive = binary_metrics([0, 1], [0, 0])
    assert no_predicted_positive["precision"] is None
    assert no_predicted_positive["recall"] == 0.0
    assert no_predicted_positive["false_alert_rate"] == 0.0

    no_actual_positive = binary_metrics([0, 0], [0, 1])
    assert no_actual_positive["recall"] is None
    assert no_actual_positive["precision"] == 0.0

    no_actual_negative = binary_metrics([1], [1])
    assert no_actual_negative["false_alert_rate"] is None
    assert no_actual_negative["precision"] == 1.0
    assert no_actual_negative["recall"] == 1.0


def test_metric_input_validation():
    _raises(ValueError, lambda: binary_metrics([0], [0, 1]))
    _raises(ValueError, lambda: binary_metrics([0, 2], [0, 1]))
    _raises(ValueError, lambda: binary_metrics([0, float("nan")], [0, 1]))


def test_trace_split_is_deterministic_disjoint_and_complete():
    run_ids = [f"run-{i}" for i in range(10)]
    train_a, validation_a = trace_disjoint_split(run_ids, 0.75, seed=7)
    train_b, validation_b = trace_disjoint_split(run_ids, 0.75, seed=7)
    assert train_a == train_b and validation_a == validation_b
    assert len(train_a) == 7 and len(validation_a) == 3
    assert train_a.isdisjoint(validation_a)
    assert train_a | validation_a == set(run_ids)


def test_invalid_trace_splits_are_rejected():
    for run_ids in ([], ["one"], ["same", "same"], ["ok", ""]):
        _raises(ValueError, lambda run_ids=run_ids: trace_disjoint_split(run_ids))
    for fraction in (0, 1, -0.2, 1.2, float("nan"), True, "0.75"):
        _raises(
            ValueError,
            lambda fraction=fraction: trace_disjoint_split(["a", "b"], fraction),
        )
    _raises(TypeError, lambda: trace_disjoint_split(["a", "b"], seed=True))
