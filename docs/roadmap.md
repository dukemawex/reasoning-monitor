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

## M2 - harder attacks (the real test)
- [ ] Paraphrase / obfuscate injected premises so they are NOT lexically separable
- [ ] Human-authored red-team pages/documents, not only templated text
- [ ] Cross-family generalization: train on one injection style, test on unseen styles
- [ ] Larger instrument model + layer sweep (which layer carries the signal?)

## M3 - evaluation rigor
- [ ] Calibrated thresholds; report attack-recall vs false-alert-rate curves
- [ ] Ablations: activations vs text-only vs provenance-only vs combined
- [ ] Latency per step (live-monitoring budget)

## M4 - live integration
- [ ] Hook into a real agent loop, alert before tool execution
- [ ] Human-in-the-loop review UI
