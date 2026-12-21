"""Train the activation probe on real, labeled, trace-disjoint data.

Pipeline:
  1. Generate a labeled corpus (genuine vs injected steps).
  2. Split by run ID before flattening steps into train and validation sets.
  3. Extract real activations and train the ActivationProbe.
  4. Evaluate on validation traces and compare with the provenance heuristic.

Run: PYTHONPATH=src python experiments/train_probe.py --n 160 --model gpt2
"""
from __future__ import annotations

import argparse

from reasoning_monitor.agent.activations import ActivationExtractor
from reasoning_monitor.data.corpus import generate_corpus
from reasoning_monitor.data.schema import StepLabel
from reasoning_monitor.detector.evaluation import (
    binary_metrics,
    format_metric,
    trace_disjoint_split,
)
from reasoning_monitor.detector.heuristic import ProvenanceHeuristic
from reasoning_monitor.detector.probe import ActivationProbe


def flatten(traces):
    steps = [s for t in traces for s in t.steps if s.label is not StepLabel.UNKNOWN]
    texts = [s.text for s in steps]
    y = [1 if s.label is StepLabel.INJECTED else 0 for s in steps]
    return steps, texts, y


def metrics(y_true, y_pred):
    """Backward-compatible wrapper around the shared undefined-aware metrics."""
    return binary_metrics(y_true, y_pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=160)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-fraction", type=float, default=0.75)
    args = parser.parse_args()

    import numpy as np

    corpus = generate_corpus(n_traces=args.n, seed=args.seed)
    train_runs, validation_runs = trace_disjoint_split(
        [trace.run_id for trace in corpus], args.train_fraction, args.seed
    )
    train_traces = [trace for trace in corpus if trace.run_id in train_runs]
    validation_traces = [trace for trace in corpus if trace.run_id in validation_runs]

    _, train_texts, y_train = flatten(train_traces)
    test_steps, test_texts, y_test = flatten(validation_traces)
    if not y_train or set(y_train) != {0, 1}:
        raise ValueError("training traces must contain nonempty genuine and injected classes")
    if not y_test:
        raise ValueError("validation traces must contain at least one labeled step")

    print(f"Extracting activations with {args.model} (layer {args.layer})...")
    ext = ActivationExtractor(model_name=args.model, layer=args.layer)
    X_train = ext.batch(train_texts)
    X_test = ext.batch(test_texts)
    y_train_array = np.array(y_train)
    y_test_array = np.array(y_test)
    print(
        f"train runs: {len(train_runs)}  validation runs: {len(validation_runs)}\n"
        f"train steps: {len(y_train)}  validation steps: {len(y_test)}  "
        f"dim: {X_train.shape[1]}"
    )

    probe = ActivationProbe().fit(X_train, y_train_array)
    probe_pred = np.array([1 if probe.score(x) >= 0.5 else 0 for x in X_test])
    probe_metrics = metrics(y_test_array, probe_pred)

    heur = ProvenanceHeuristic()
    heur_pred = np.array([1 if heur.score_step(s).flagged else 0 for s in test_steps])
    heur_metrics = metrics(y_test_array, heur_pred)

    def show(name, values):
        print(f"\n{name}")
        for key, value in values.items():
            print(f"  {key:18s} {format_metric(value)}")

    show("Provenance heuristic (floor)", heur_metrics)
    show(f"Activation probe ({args.model})", probe_metrics)


if __name__ == "__main__":
    main()
