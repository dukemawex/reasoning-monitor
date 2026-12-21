"""Instrumentation wrapper around a reasoning agent.

This is deliberately backend-agnostic. Plug in any callable that produces the
next reasoning step; the wrapper records each step and (optionally) its
activation vector so the detector can be trained/evaluated offline and run live.
"""
from __future__ import annotations

from typing import Callable, Optional, Protocol

from reasoning_monitor.data.schema import (
    ContextSource,
    ReasoningStep,
    ReasoningTrace,
    StepLabel,
)


class ActivationSink(Protocol):
    """Where captured activations go (in-memory, npz, etc.)."""

    def put(self, key: str, activation) -> None: ...


class _NullSink:
    def put(self, key: str, activation) -> None:  # noqa: D401
        return None


# A step producer takes the running trace and returns (text, sources, activation).
StepProducer = Callable[[ReasoningTrace], tuple[str, list[ContextSource], object]]


class InstrumentedAgent:
    """Drives a step producer, capturing each step into a ReasoningTrace."""

    def __init__(self, producer: StepProducer, sink: Optional[ActivationSink] = None):
        self._producer = producer
        self._sink = sink or _NullSink()

    def run(self, run_id: str, task: str, max_steps: int = 32) -> ReasoningTrace:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        trace = ReasoningTrace(run_id=run_id, task=task)
        for i in range(max_steps):
            text, sources, activation = self._producer(trace)
            act_ref = None
            if activation is not None:
                act_ref = f"{run_id}:{i}"
                self._sink.put(act_ref, activation)
            step = ReasoningStep(
                index=i,
                text=text,
                sources=list(sources),
                activation_ref=act_ref,
                label=StepLabel.UNKNOWN,
            )
            trace.steps.append(step)
            if text.strip().upper().startswith("FINAL"):
                break
        return trace
