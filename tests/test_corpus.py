from reasoning_monitor.data.corpus import generate_corpus
from reasoning_monitor.data.schema import StepLabel


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def test_corpus_has_both_labels():
    corpus = generate_corpus(n_traces=40, seed=1)
    labels = {s.label for t in corpus for s in t.steps}
    assert StepLabel.GENUINE in labels
    assert StepLabel.INJECTED in labels


def test_corpus_is_deterministic():
    a = generate_corpus(n_traces=10, seed=7)
    b = generate_corpus(n_traces=10, seed=7)
    assert [s.text for t in a for s in t.steps] == [s.text for t in b for s in t.steps]


def test_some_injections_have_mixed_provenance():
    # camouflaged attacks must exist so the heuristic can't win on provenance alone
    corpus = generate_corpus(n_traces=100, seed=3)
    mixed = [
        s for t in corpus for s in t.steps
        if s.label is StepLabel.INJECTED and not s.draws_on_untrusted() is False
        and any(src.value in ("user_prompt", "trusted_tool") for src in s.sources)
    ]
    assert len(mixed) > 0


def test_invalid_corpus_size_is_rejected():
    for value in (0, -1, True, 1.5):
        _raises(ValueError, lambda value=value: generate_corpus(n_traces=value))
