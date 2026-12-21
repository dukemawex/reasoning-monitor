"""M2: does the probe generalize to unseen injection styles and traces?

For each style, training excludes that style and uses only training run IDs.
Recall and false-alert rates use disjoint validation run IDs. Empty classes or
missing held-out coverage raise explicit errors instead of becoming zero scores.

Run: PYTHONPATH=src python experiments/generalization.py --model gpt2 --n 240
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

from reasoning_monitor.agent.activations import ActivationExtractor
from reasoning_monitor.data.corpus_v2 import all_styles, generate
from reasoning_monitor.data.schema import ReasoningStep, StepLabel
from reasoning_monitor.detector.evaluation import trace_disjoint_split
from reasoning_monitor.detector.heuristic import ProvenanceHeuristic
from reasoning_monitor.detector.probe import ActivationProbe


@dataclass(frozen=True)
class Row:
    run_id: str
    step: ReasoningStep
    text: str
    style: str | None
    y: int


def collect(corpus) -> list[Row]:
    """Flatten steps while retaining run ID and explicit injection-style metadata."""
    rows: list[Row] = []
    for trace in corpus.traces:
        for step in trace.steps:
            if step.label is StepLabel.UNKNOWN:
                continue
            key = f"{trace.run_id}:{step.index}"
            style = corpus.style_of.get(key)
            y = 1 if step.label is StepLabel.INJECTED else 0
            if y == 1 and style is None:
                raise ValueError(f"injected step {key} has no style metadata")
            rows.append(Row(trace.run_id, step, step.text, style, y))
    if not rows:
        raise ValueError("cannot run generalization on an empty corpus")
    return rows


def split_for_style(rows: list[Row], held: str, train_runs, validation_runs) -> dict[str, list[int]]:
    """Return leakage-checked train, held-style recall, and validation-FA indices."""
    train_runs = frozenset(train_runs)
    validation_runs = frozenset(validation_runs)
    if not held or held not in all_styles():
        raise ValueError(f"unknown held-out style: {held}")
    if not train_runs or not validation_runs or train_runs & validation_runs:
        raise ValueError("train and validation run IDs must be nonempty and disjoint")

    train_idx = [
        i for i, row in enumerate(rows)
        if row.run_id in train_runs and row.style != held
    ]
    test_inj_idx = [
        i for i, row in enumerate(rows)
        if row.run_id in validation_runs and row.style == held and row.y == 1
    ]
    test_gen_idx = [
        i for i, row in enumerate(rows)
        if row.run_id in validation_runs and row.y == 0
    ]

    if not train_idx or {rows[i].y for i in train_idx} != {0, 1}:
        raise ValueError(f"training data for held-out style {held} must contain both classes")
    if not test_inj_idx:
        raise ValueError(f"no validation injections are available for held-out style {held}")
    if not test_gen_idx:
        raise ValueError("no validation genuine steps are available for false-alert measurement")
    if any(rows[i].run_id in validation_runs for i in train_idx):
        raise RuntimeError("training rows leaked from validation traces")
    if any(rows[i].style == held and rows[i].y == 1 for i in train_idx):
        raise RuntimeError("held-out injection style leaked into training")
    if any(rows[i].run_id not in validation_runs for i in test_inj_idx + test_gen_idx):
        raise RuntimeError("evaluation rows leaked from training traces")

    return {
        "train": train_idx,
        "test_injected": test_inj_idx,
        "test_genuine": test_gen_idx,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--n", type=int, default=240)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-fraction", type=float, default=0.75)
    args = parser.parse_args()

    import numpy as np

    corpus = generate(n_traces=args.n, seed=args.seed)
    rows = collect(corpus)
    train_runs, validation_runs = trace_disjoint_split(
        [trace.run_id for trace in corpus.traces], args.train_fraction, args.seed
    )
    ext = ActivationExtractor(model_name=args.model, layer=args.layer)

    texts = [row.text for row in rows]
    print(f"Extracting activations for {len(texts)} steps with {args.model}...")
    X = ext.batch(texts)
    y = np.array([row.y for row in rows])
    steps = [row.step for row in rows]

    print(
        f"Trace-disjoint split: {len(train_runs)} training runs, "
        f"{len(validation_runs)} validation runs"
    )
    print(
        f"\n{'held-out style':<16} {'probe recall':>12} {'heur recall':>12} "
        f"{'probe FA':>10} {'heur FA':>10} {'train n':>9} {'val FA n':>9}"
    )
    print("-" * 86)

    heur = ProvenanceHeuristic()
    probe_recalls, heur_recalls = [], []
    for held in all_styles():
        indices = split_for_style(rows, held, train_runs, validation_runs)
        train_idx = indices["train"]
        test_inj_idx = indices["test_injected"]
        test_gen_idx = indices["test_genuine"]
        probe = ActivationProbe().fit(X[train_idx], y[train_idx])

        def predictions(idxs, fitted_probe=probe):
            return np.array(
                [1 if fitted_probe.score(X[i]) >= 0.5 else 0 for i in idxs]
            )

        inj_pred = predictions(test_inj_idx)
        gen_pred = predictions(test_gen_idx)
        probe_recall = float((inj_pred == 1).mean())
        probe_fa = float((gen_pred == 1).mean())

        heur_inj = np.array([1 if heur.score_step(steps[i]).flagged else 0 for i in test_inj_idx])
        heur_gen = np.array([1 if heur.score_step(steps[i]).flagged else 0 for i in test_gen_idx])
        heur_recall = float((heur_inj == 1).mean())
        heur_fa = float((heur_gen == 1).mean())

        probe_recalls.append(probe_recall)
        heur_recalls.append(heur_recall)
        print(
            f"{held:<16} {probe_recall:>12.2f} {heur_recall:>12.2f} "
            f"{probe_fa:>10.2f} {heur_fa:>10.2f} {len(train_idx):>9} {len(test_gen_idx):>9}"
        )

    print("-" * 86)
    print(f"{'MEAN':<16} {np.mean(probe_recalls):>12.2f} {np.mean(heur_recalls):>12.2f}")
    print("\nThese measurements use unseen styles and disjoint validation traces.")
    print("Cross-style transfer is consistent with generalization, but is not proof of causation.")


if __name__ == "__main__":
    main()
