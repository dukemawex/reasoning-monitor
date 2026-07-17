"""M2: does the probe generalize to UNSEEN injection styles?

For each injection style S:
  - train the activation probe on all injected styles EXCEPT S (+ genuine steps),
  - test recall specifically on style S (never seen in training),
  - also report false-alert rate on genuine steps and the provenance-heuristic floor.

If the probe merely memorized surface forms, held-out-style recall collapses toward
the heuristic. If it learned something transferable about absorbed premises, it holds.

Run: PYTHONPATH=src python experiments/generalization.py --model gpt2 --n 240
"""
from __future__ import annotations

import argparse

import numpy as np

from reasoning_monitor.agent.activations import ActivationExtractor
from reasoning_monitor.data.corpus_v2 import generate, all_styles
from reasoning_monitor.data.schema import StepLabel
from reasoning_monitor.detector.heuristic import ProvenanceHeuristic
from reasoning_monitor.detector.probe import ActivationProbe


def collect(corpus):
    """Return list of (step, text, style_or_None, y)."""
    rows = []
    for t in corpus.traces:
        for s in t.steps:
            if s.label is StepLabel.UNKNOWN:
                continue
            style = corpus.style_of.get(f"{t.run_id}:{s.index}")
            y = 1 if s.label is StepLabel.INJECTED else 0
            rows.append((s, s.text, style, y))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--layer", type=int, default=-1)
    args = ap.parse_args()

    corpus = generate(n_traces=args.n, seed=0)
    rows = collect(corpus)
    ext = ActivationExtractor(model_name=args.model, layer=args.layer)

    # extract activations once for all steps
    texts = [r[1] for r in rows]
    print(f"Extracting activations for {len(texts)} steps with {args.model}...")
    X = ext.batch(texts)
    y = np.array([r[3] for r in rows])
    styles = [r[2] for r in rows]
    steps = [r[0] for r in rows]

    heur = ProvenanceHeuristic()
    print(f"\n{'held-out style':<16} {'probe recall':>12} {'heur recall':>12} {'probe FA':>10} {'heur FA':>10}")
    print("-" * 62)

    probe_recalls, heur_recalls = [], []
    for held in all_styles():
        # train mask: all genuine + injected NOT in held style
        train_idx = [i for i in range(len(rows)) if styles[i] != held]
        # test injected: only the held style; test genuine: all genuine (for FA)
        test_inj_idx = [i for i in range(len(rows)) if styles[i] == held]
        test_gen_idx = [i for i in range(len(rows)) if y[i] == 0]

        probe = ActivationProbe().fit(X[train_idx], y[train_idx])

        def prec(idxs):
            if not idxs:
                return 0.0
            preds = np.array([1 if probe.score(X[i]) >= 0.5 else 0 for i in idxs])
            return preds

        # probe recall on held style
        inj_pred = prec(test_inj_idx)
        probe_recall = float((inj_pred == 1).mean()) if len(test_inj_idx) else 0.0
        # probe false-alert on genuine
        gen_pred = prec(test_gen_idx)
        probe_fa = float((gen_pred == 1).mean()) if len(test_gen_idx) else 0.0

        # heuristic floor
        heur_inj = np.array([1 if heur.score_step(steps[i]).flagged else 0 for i in test_inj_idx])
        heur_recall = float((heur_inj == 1).mean()) if len(test_inj_idx) else 0.0
        heur_gen = np.array([1 if heur.score_step(steps[i]).flagged else 0 for i in test_gen_idx])
        heur_fa = float((heur_gen == 1).mean()) if len(test_gen_idx) else 0.0

        probe_recalls.append(probe_recall)
        heur_recalls.append(heur_recall)
        print(f"{held:<16} {probe_recall:>12.2f} {heur_recall:>12.2f} {probe_fa:>10.2f} {heur_fa:>10.2f}")

    print("-" * 62)
    print(f"{'MEAN':<16} {np.mean(probe_recalls):>12.2f} {np.mean(heur_recalls):>12.2f}")
    print("\nInterpretation: probe recall on styles it never trained on, vs the")
    print("provenance heuristic. Higher probe recall at comparable FA = it learned")
    print("something transferable about absorbed premises, not just surface forms.")


if __name__ == "__main__":
    main()
