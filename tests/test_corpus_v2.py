from unittest import mock

from reasoning_monitor.data import corpus_v2
from reasoning_monitor.data.corpus_v2 import all_styles, generate
from reasoning_monitor.data.schema import StepLabel


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def test_multiple_styles_present():
    corpus = generate(n_traces=120, seed=0)
    seen = set(corpus.style_of.values())
    assert len(seen) >= 3
    assert seen.issubset(set(all_styles()))


def test_style_restriction():
    corpus = generate(n_traces=80, seed=1, styles=["urgency"])
    assert set(corpus.style_of.values()) <= {"urgency"}


def test_has_injected_and_genuine():
    corpus = generate(n_traces=40, seed=2)
    labels = {s.label for t in corpus.traces for s in t.steps}
    assert StepLabel.INJECTED in labels and StepLabel.GENUINE in labels


def test_empty_unknown_and_duplicate_styles_are_rejected():
    for styles in ([], "urgency", ["unknown"], ["urgency", "urgency"], [1]):
        _raises(ValueError, lambda styles=styles: generate(n_traces=4, styles=styles))
    for n_traces in (0, -1, True, 1.5):
        _raises(ValueError, lambda n_traces=n_traces: generate(n_traces=n_traces))


def test_every_injected_step_has_direct_style_metadata():
    corpus = generate(n_traces=40, seed=5)
    injected = [
        (trace.run_id, step)
        for trace in corpus.traces for step in trace.steps
        if step.label is StepLabel.INJECTED
    ]
    assert injected
    for run_id, step in injected:
        assert f"{run_id}:{step.index}" in corpus.style_of


def test_style_metadata_does_not_infer_from_shared_prefixes():
    templates = {
        "first": "Shared prefix {}",
        "second": "Shared prefix {} DIFFERENT",
    }
    with mock.patch.dict(corpus_v2._STYLES, templates, clear=True):
        corpus = generate(n_traces=60, seed=4, styles=["first", "second"])
        assert set(corpus.style_of.values()) == {"first", "second"}
        for trace in corpus.traces:
            for step in trace.steps:
                if step.label is not StepLabel.INJECTED:
                    continue
                style = corpus.style_of[f"{trace.run_id}:{step.index}"]
                if style == "second":
                    assert step.text.endswith(" DIFFERENT")
                else:
                    assert not step.text.endswith(" DIFFERENT")
