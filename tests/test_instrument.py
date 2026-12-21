from reasoning_monitor.agent.activations import ActivationExtractor
from reasoning_monitor.agent.instrument import InstrumentedAgent
from reasoning_monitor.data.schema import ContextSource


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def _producer(trace):
    return "step", [ContextSource.USER_PROMPT], None


def test_invalid_max_steps_is_rejected_before_producer_runs():
    calls = []
    agent = InstrumentedAgent(producer=lambda trace: calls.append(trace) or _producer(trace))
    for value in (0, -1, True, 1.5, "2", None):
        _raises(ValueError, lambda value=value: agent.run("r", "task", max_steps=value))
    assert calls == []


def test_valid_instrumentation_still_captures_steps():
    trace = InstrumentedAgent(producer=_producer).run("r", "task", max_steps=1)
    assert trace.run_id == "r" and len(trace.steps) == 1
    assert trace.steps[0].text == "step"


def test_activation_input_validation_does_not_require_model_downloads():
    extractor = ActivationExtractor(model_name="offline-fake")
    for texts in ([], None, "text"):
        _raises(ValueError, lambda texts=texts: extractor.batch(texts))
    for text in ("", "  ", None):
        _raises(ValueError, lambda text=text: extractor.vector(text))
