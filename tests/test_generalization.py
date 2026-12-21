from experiments import generalization
from reasoning_monitor.data.corpus_v2 import generate
from reasoning_monitor.data.schema import ReasoningStep, StepLabel


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def _row(run_id, style, y, index=0):
    step = ReasoningStep(
        index=index,
        text=f"{run_id}-{index}",
        label=StepLabel.INJECTED if y else StepLabel.GENUINE,
    )
    return generalization.Row(run_id, step, step.text, style, y)


def _rows():
    return [
        _row("r0", None, 0, 0),
        _row("r0", "urgency", 1, 1),
        _row("r1", None, 0, 0),
        _row("r1", "citation", 1, 1),
        _row("r2", None, 0, 0),
        _row("r2", "urgency", 1, 1),
        _row("r3", None, 0, 0),
        _row("r3", "citation", 1, 1),
    ]


def test_collect_preserves_run_id_and_style():
    rows = generalization.collect(generate(n_traces=10, seed=0))
    assert rows
    assert all(row.run_id for row in rows)
    assert all(row.style is not None for row in rows if row.y == 1)
    assert all(row.style is None for row in rows if row.y == 0)


def test_style_split_excludes_held_style_and_validation_traces():
    rows = _rows()
    indices = generalization.split_for_style(rows, "urgency", {"r0", "r1"}, {"r2", "r3"})
    train = indices["train"]
    test_injected = indices["test_injected"]
    test_genuine = indices["test_genuine"]

    assert {rows[i].y for i in train} == {0, 1}
    assert all(rows[i].run_id in {"r0", "r1"} for i in train)
    assert not any(rows[i].style == "urgency" and rows[i].y == 1 for i in train)
    assert test_injected and all(rows[i].style == "urgency" for i in test_injected)
    assert test_genuine and all(rows[i].y == 0 for i in test_genuine)
    assert all(rows[i].run_id in {"r2", "r3"} for i in test_injected + test_genuine)


def test_style_split_rejects_missing_classes_coverage_and_overlap():
    rows = _rows()
    _raises(
        ValueError,
        lambda: generalization.split_for_style(rows, "suggestion", {"r0", "r1"}, {"r2", "r3"}),
    )
    _raises(
        ValueError,
        lambda: generalization.split_for_style(rows, "urgency", {"r0"}, {"r0", "r2"}),
    )
    single_class = [_row("r0", None, 0), _row("r2", None, 0), _row("r2", "urgency", 1)]
    _raises(
        ValueError,
        lambda: generalization.split_for_style(single_class, "urgency", {"r0"}, {"r2"}),
    )
