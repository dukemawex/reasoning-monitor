from reasoning_monitor.data.schema import ContextSource, ReasoningStep, StepLabel
from reasoning_monitor.detector.heuristic import ProvenanceHeuristic


def _step(sources):
    return ReasoningStep(index=0, text="claim", sources=sources, label=StepLabel.UNKNOWN)


def test_flags_untrusted_only():
    v = ProvenanceHeuristic().score_step(_step([ContextSource.WEB_PAGE]))
    assert v.flagged and v.score > 0.5


def test_does_not_flag_trusted():
    v = ProvenanceHeuristic().score_step(_step([ContextSource.USER_PROMPT]))
    assert not v.flagged


def test_mixed_not_flagged():
    v = ProvenanceHeuristic().score_step(
        _step([ContextSource.USER_PROMPT, ContextSource.WEB_PAGE])
    )
    assert not v.flagged
