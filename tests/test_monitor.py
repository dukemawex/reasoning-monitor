from reasoning_monitor.data.schema import ReasoningStep
from reasoning_monitor.monitor.live import LiveMonitor


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def test_alert_fires_above_threshold():
    got = []
    mon = LiveMonitor(scorer=lambda s: 0.9, threshold=0.6, on_alert=got.append)
    step = ReasoningStep(index=3, text="x")
    alert = mon.observe(step)
    assert alert is not None and alert.step_index == 3 and len(got) == 1


def test_no_alert_below_threshold():
    mon = LiveMonitor(scorer=lambda s: 0.1, threshold=0.6)
    assert mon.observe(ReasoningStep(index=0, text="x")) is None


def test_invalid_thresholds_are_rejected():
    for value in (float("nan"), float("inf"), -0.1, 1.1):
        _raises(ValueError, lambda value=value: LiveMonitor(lambda s: 0.5, threshold=value))
    for value in (True, "0.6", None):
        _raises(TypeError, lambda value=value: LiveMonitor(lambda s: 0.5, threshold=value))
    _raises(TypeError, lambda: LiveMonitor(None))
    _raises(TypeError, lambda: LiveMonitor(lambda s: 0.5, on_alert="not-callable"))


def test_invalid_scores_raise_instead_of_failing_open():
    for value in (float("nan"), float("inf"), -0.1, 1.1):
        got = []
        mon = LiveMonitor(scorer=lambda s, value=value: value, on_alert=got.append)
        _raises(ValueError, lambda mon=mon: mon.observe(ReasoningStep(index=0, text="x")))
        assert got == []
    for value in (True, "0.9", None):
        got = []
        mon = LiveMonitor(scorer=lambda s, value=value: value, on_alert=got.append)
        _raises(TypeError, lambda mon=mon: mon.observe(ReasoningStep(index=0, text="x")))
        assert got == []
