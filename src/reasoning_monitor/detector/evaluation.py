"""Dependency-free evaluation helpers shared by the experiment entry points."""
from __future__ import annotations

import math
from numbers import Real
import random
from typing import Optional


def _binary_values(values, name: str) -> list[int]:
    result = []
    for value in values:
        if isinstance(value, bool):
            result.append(int(value))
        elif (
            isinstance(value, Real)
            and math.isfinite(float(value))
            and value in (0, 1)
        ):
            result.append(int(value))
        else:
            raise ValueError(f"{name} must contain only binary 0/1 labels")
    return result


def binary_metrics(y_true, y_pred) -> dict[str, Optional[float]]:
    """Return binary metrics, using None when a denominator or input is empty."""
    true = _binary_values(list(y_true), "y_true")
    pred = _binary_values(list(y_pred), "y_pred")
    if len(true) != len(pred):
        raise ValueError("y_true and y_pred must have the same length")

    tp = sum(1 for actual, predicted in zip(true, pred) if actual == 1 and predicted == 1)
    fp = sum(1 for actual, predicted in zip(true, pred) if actual == 0 and predicted == 1)
    fn = sum(1 for actual, predicted in zip(true, pred) if actual == 1 and predicted == 0)
    tn = sum(1 for actual, predicted in zip(true, pred) if actual == 0 and predicted == 0)

    def ratio(numerator: int, denominator: int) -> Optional[float]:
        return numerator / denominator if denominator else None

    return {
        "accuracy": ratio(tp + tn, len(true)),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "false_alert_rate": ratio(fp, fp + tn),
    }


def trace_disjoint_split(
    run_ids, train_fraction: float = 0.75, seed: int = 0
) -> tuple[frozenset[str], frozenset[str]]:
    """Split unique run IDs deterministically with nonempty, disjoint partitions."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if (
        isinstance(train_fraction, bool)
        or not isinstance(train_fraction, (int, float))
        or not math.isfinite(train_fraction)
        or not 0 < train_fraction < 1
    ):
        raise ValueError("train_fraction must be strictly between 0 and 1")

    ordered = list(run_ids)
    if any(not isinstance(run_id, str) or not run_id.strip() for run_id in ordered):
        raise ValueError("every run_id must be a non-empty string")
    if len(ordered) != len(set(ordered)):
        raise ValueError("run_ids must be unique")
    if len(ordered) < 2:
        raise ValueError("at least two traces are required for a disjoint split")

    shuffled = sorted(ordered)
    random.Random(seed).shuffle(shuffled)
    train_count = int(len(shuffled) * train_fraction)
    train_count = max(1, min(train_count, len(shuffled) - 1))
    train = frozenset(shuffled[:train_count])
    validation = frozenset(shuffled[train_count:])
    if not train or not validation or train & validation:
        raise RuntimeError("trace split is empty or overlapping")
    return train, validation


def format_metric(value: Optional[float]) -> str:
    """Format an undefined metric explicitly for experiment output."""
    return "n/a" if value is None else f"{value:.3f}"
