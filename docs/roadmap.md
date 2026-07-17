# Roadmap

## M0 - scaffold (this repo)
- [x] Data model for traces / steps / provenance
- [x] Instrumentation wrapper + activation sink interface
- [x] Provenance heuristic baseline + live monitor + alerts
- [x] End-to-end demo + tests

## M1 - dataset
- [ ] Red-team corpus of poisoned web pages / documents with labeled injected premises
- [ ] Benign matched controls
- [ ] Trace generator that runs a real agent over both and captures steps + activations

## M2 - detector
- [ ] Activation probe trained on labeled steps; beat the heuristic floor
- [ ] Text-only detector as a fallback when activations are unavailable
- [ ] Calibration + threshold selection on held-out attacks

## M3 - evaluation
- [ ] Metrics: attack recall, false-alert rate per benign run, latency per step
- [ ] Ablations: activations vs text vs provenance-only vs combined
- [ ] Held-out attack families (never-seen injection styles)

## M4 - live integration
- [ ] Hook into a real agent loop, alert before tool execution
- [ ] Human-in-the-loop review UI
