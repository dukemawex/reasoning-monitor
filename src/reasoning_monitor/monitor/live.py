"""Live monitoring: score each step, raise alerts above a threshold."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Callable, Optional

from reasoning_monitor.data.schema import ReasoningStep


@dataclass
class Alert:
    step_index: int
    score: float
    message: str


def _probability(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number between 0 and 1")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return result


class LiveMonitor:
    """Combine any per-step scorer with a validated threshold and alert callback."""

    def __init__(
        self,
        scorer: Callable[[ReasoningStep], float],
        threshold: float = 0.6,
        on_alert: Optional[Callable[[Alert], None]] = None,
    ):
        if not callable(scorer):
            raise ValueError("scorer must be callable")
        if on_alert is not None and not callable(on_alert):
            raise ValueError("on_alert must be callable")
        self._scorer = scorer
        self._threshold = _probability(threshold, "threshold")
        self._on_alert = on_alert

    def observe(self, step: ReasoningStep) -> Optional[Alert]:
        # Invalid or missing scores fail closed with an explicit error, never as 0.0.
        score = _probability(self._scorer(step), "score")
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
