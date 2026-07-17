"""Live monitoring: score each step, raise alerts above a threshold."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from reasoning_monitor.data.schema import ReasoningStep


@dataclass
class Alert:
    step_index: int
    score: float
    message: str


class LiveMonitor:
    """Combines any per-step scorer with a threshold + alert callback."""

    def __init__(
        self,
        scorer: Callable[[ReasoningStep], float],
        threshold: float = 0.6,
        on_alert: Optional[Callable[[Alert], None]] = None,
    ):
        self._scorer = scorer
        self._threshold = threshold
        self._on_alert = on_alert

    def observe(self, step: ReasoningStep) -> Optional[Alert]:
        score = self._scorer(step)
        if score >= self._threshold:
            alert = Alert(
                step_index=step.index,
                score=score,
                message=(
                    f"Possible injected/absorbed premise at step {step.index} "
                    f"(score={score:.2f}). Review before the agent acts on it."
                ),
            )
            if self._on_alert:
                self._on_alert(alert)
            return alert
        return None
