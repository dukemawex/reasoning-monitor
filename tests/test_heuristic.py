from reasoning_monitor.data.schema import ContextSource, ReasoningStep, StepLabel
from reasoning_monitor.detector.heuristic import ProvenanceHeuristic


def _step(sources):
    return ReasoningStep(index=0, text="claim", sources=sources, label=StepLabel.UNKNOWN)


def test_flags_untrusted_only():
    verdict = ProvenanceHeuristic().score_step(_step([ContextSource.WEB_PAGE]))
    assert verdict.flagged and verdict.score > 0.5
    assert verdict.provenance_status == "untrusted_only"


def test_does_not_flag_trusted():
    verdict = ProvenanceHeuristic().score_step(_step([ContextSource.USER_PROMPT]))
    assert not verdict.flagged
    assert verdict.provenance_status == "trusted"


def test_mixed_not_flagged():
    verdict = ProvenanceHeuristic().score_step(
        _step([ContextSource.USER_PROMPT, ContextSource.WEB_PAGE])
    )
    assert not verdict.flagged
    assert verdict.provenance_status == "mixed"


def test_missing_provenance_is_an_explicit_unknown_alert():
    verdict = ProvenanceHeuristic().score_step(_step([]))
    assert verdict.flagged
    assert verdict.score >= 0.6
    assert verdict.provenance_status == "unknown"
    assert "unknown provenance" in verdict.reason
    assert "trusted provenance" not in verdict.reason
