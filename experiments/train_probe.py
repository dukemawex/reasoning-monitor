"""Train the activation probe on a real, labeled corpus and report metrics.

Pipeline:
  1. Generate a labeled corpus (genuine vs injected steps).
  2. Extract REAL activations for each step from a local HF model (gpt2 by default).
  3. Train the ActivationProbe (logistic regression over activations).
  4. Evaluate on a held-out split and compare against the provenance heuristic floor.

Run: PYTHONPATH=src python experiments/train_probe.py --n 160 --model gpt2
"""
from __future__ import annotations

import argparse

import numpy as np

from reasoning_monitor.agent.activations import ActivationExtractor
from reasoning_monitor.data.corpus import generate_corpus
from reasoning_monitor.data.schema import StepLabel
from reasoning_monitor.detector.heuristic import ProvenanceHeuristic
from reasoning_monitor.detector.probe import ActivationProbe


def flatten(traces):
    steps = [s for t in traces for s in t.steps if s.label is not StepLabel.UNKNOWN]
    texts = [s.text for s in steps]
    y = np.array([1 if s.label is StepLabel.INJECTED else 0 for s in steps])
    return steps, texts, y


def metrics(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / len(y_true)
    return dict(accuracy=acc, precision=precision, recall=recall, false_alert_rate=fpr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    corpus = generate_corpus(n_traces=args.n, seed=args.seed)
    split = int(len(corpus) * 0.75)
    train_tr, test_tr = corpus[:split], corpus[split:]

    _, tr_texts, y_tr = flatten(train_tr)
    test_steps, te_texts, y_te = flatten(test_tr)

    print(f"Extracting activations with {args.model} (layer {args.layer})...")
    ext = ActivationExtractor(model_name=args.model, layer=args.layer)
    X_tr = ext.batch(tr_texts)
    X_te = ext.batch(te_texts)
    print(f"train steps: {len(y_tr)}  test steps: {len(y_te)}  dim: {X_tr.shape[1]}")

    # --- probe (activations) ---
    probe = ActivationProbe().fit(X_tr, y_tr)
    probe_pred = np.array([1 if probe.score(x) >= 0.5 else 0 for x in X_te])
    probe_m = metrics(y_te, probe_pred)

    # --- heuristic floor (provenance only) ---
    heur = ProvenanceHeuristic()
    heur_pred = np.array([1 if heur.score_step(s).flagged else 0 for s in test_steps])
    heur_m = metrics(y_te, heur_pred)

    def show(name, m):
        print(f"\n{name}")
        for k, v in m.items():
            print(f"  {k:18s} {v:.3f}")

    show("Provenance heuristic (floor)", heur_m)
    show(f"Activation probe ({args.model})", probe_m)


if __name__ == "__main__":
    main()
