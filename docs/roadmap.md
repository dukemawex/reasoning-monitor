# Roadmap

## M0 - scaffold
- [x] Data model for traces / steps / provenance
- [x] Instrumentation wrapper + activation sink interface
- [x] Provenance heuristic baseline + live monitor + alerts
- [x] End-to-end demo + tests

## M1 - real dataset + trained probe (DONE)
- [x] Labeled corpus generator (genuine vs injected), adversarial against provenance
- [x] Real activation capture from a local HF model (gpt2, CPU, no API key)
- [x] Probe trained on real activations; beats the provenance floor (see experiments/RESULTS.md)

## M2 - harder attacks + generalization (IN PROGRESS)
- [x] Paraphrase injections across 5 styles reusing benign vocabulary (data/corpus_v2.py)
- [x] Cross-style generalization protocol: train on 4 styles, test on the unseen 5th
- [x] Measured: mean unseen-style recall 0.66 at 0% false alerts vs heuristic 0.60 at 20% (experiments/RESULTS.md)
- [ ] Fix the two styles the probe misses when unseen (system_note, citation)
- [ ] Human-authored red-team pages/documents, not only templated text
- [ ] Larger instrument model + layer sweep (which layer carries the signal?)

## M3 - evaluation rigor
- [ ] Calibrated thresholds; report attack-recall vs false-alert-rate curves
- [ ] Ablations: activations vs text-only vs provenance-only vs combined
- [ ] Latency per step (live-monitoring budget)

## M4 - live integration
- [ ] Hook into a real agent loop, alert before tool execution
- [ ] Human-in-the-loop review UI
