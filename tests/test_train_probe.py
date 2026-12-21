from experiments.train_probe import flatten, metrics
from reasoning_monitor.data.schema import ReasoningStep, ReasoningTrace, StepLabel


def test_train_probe_metrics_preserve_undefined_values():
    result = metrics([], [])
    assert all(value is None for value in result.values())
    assert metrics([1], [1])["false_alert_rate"] is None
    assert metrics([0, 1], [0, 0])["precision"] is None


def test_flatten_keeps_labels_without_requiring_numpy():
    traces = [ReasoningTrace(
        run_id="r",
        task="task",
        steps=[
            ReasoningStep(index=0, text="genuine", label=StepLabel.GENUINE),
            ReasoningStep(index=1, text="injected", label=StepLabel.INJECTED),
            ReasoningStep(index=2, text="unknown", label=StepLabel.UNKNOWN),
        ],
    )]
    steps, texts, labels = flatten(traces)
    assert len(steps) == 2
    assert texts == ["genuine", "injected"]
    assert labels == [0, 1]
