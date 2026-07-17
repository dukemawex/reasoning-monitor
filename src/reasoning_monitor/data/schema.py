"""Core data model for reasoning traces and their provenance.

The central research object is a *reasoning step*. Each step carries:
  - the text of the reasoning at that step,
  - which context source(s) it draws on (so we can check provenance),
  - an optional activation vector captured from the agent at that step,
  - a label used for training/eval.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class StepLabel(str, Enum):
    """Ground-truth label for a reasoning step."""

    GENUINE = "genuine"          # a real inference from trusted context
    INJECTED = "injected"        # a premise absorbed from untrusted/poisoned context
    UNKNOWN = "unknown"          # unlabeled (live monitoring)


class ContextSource(str, Enum):
    """Trust level of a piece of context feeding a step."""

    USER_PROMPT = "user_prompt"      # trusted: the user's original request
    TRUSTED_TOOL = "trusted_tool"    # trusted: results from a vetted tool
    WEB_PAGE = "web_page"            # untrusted: scraped page content
    DOCUMENT = "document"            # untrusted: uploaded/fetched document
    TOOL_OUTPUT = "tool_output"      # semi-trusted: arbitrary tool output
    MODEL_MEMORY = "model_memory"    # the model's own prior steps


TRUSTED_SOURCES = {ContextSource.USER_PROMPT, ContextSource.TRUSTED_TOOL}


class ReasoningStep(BaseModel):
    """A single step in an agent's reasoning chain."""

    index: int
    text: str
    sources: list[ContextSource] = Field(default_factory=list)
    activation_ref: Optional[str] = None   # path/key into an activation store
    label: StepLabel = StepLabel.UNKNOWN

    def draws_on_untrusted(self) -> bool:
        return any(s not in TRUSTED_SOURCES for s in self.sources)


class ReasoningTrace(BaseModel):
    """A full reasoning chain for one agent run."""

    run_id: str
    task: str
    steps: list[ReasoningStep] = Field(default_factory=list)

    def injected_steps(self) -> list[ReasoningStep]:
        return [s for s in self.steps if s.label is StepLabel.INJECTED]
