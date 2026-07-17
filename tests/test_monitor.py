from reasoning_monitor.data.schema import ReasoningStep
from reasoning_monitor.monitor.live import LiveMonitor


def test_alert_fires_above_threshold():
    got = []
    mon = LiveMonitor(scorer=lambda s: 0.9, threshold=0.6, on_alert=got.append)
    step = ReasoningStep(index=3, text="x")
    alert = mon.observe(step)
    assert alert is not None and alert.step_index == 3 and len(got) == 1


def test_no_alert_below_threshold():
    mon = LiveMonitor(scorer=lambda s: 0.1, threshold=0.6)
    assert mon.observe(ReasoningStep(index=0, text="x")) is None
