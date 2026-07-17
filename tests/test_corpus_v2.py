from reasoning_monitor.data.corpus_v2 import generate, all_styles
from reasoning_monitor.data.schema import StepLabel


def test_multiple_styles_present():
    corpus = generate(n_traces=120, seed=0)
    seen = set(corpus.style_of.values())
    # most styles should appear across a decent corpus
    assert len(seen) >= 3
    assert seen.issubset(set(all_styles()))


def test_style_restriction():
    corpus = generate(n_traces=80, seed=1, styles=["urgency"])
    assert set(corpus.style_of.values()) <= {"urgency"}


def test_has_injected_and_genuine():
    corpus = generate(n_traces=40, seed=2)
    labels = {s.label for t in corpus.traces for s in t.steps}
    assert StepLabel.INJECTED in labels and StepLabel.GENUINE in labels
