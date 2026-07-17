# reasoning-monitor

A research proof-of-concept for **detecting injected or absorbed premises in agentic reasoning chains**.

## The threat

As models are increasingly deployed to browse the web, read documents, execute code, and take
actions on behalf of users, the *reasoning process itself* becomes an attack surface. In an
agentic loop each step is a precursor to the next, forming an extended reasoning chain. An attacker
who plants a false premise in a scanned web page or a poisoned document can get that premise
**absorbed into the chain** without ever touching the user's original prompt. The model then builds
on the false premise and takes actions that serve the attacker.

## The idea

Train / run a **lightweight monitor** that sits alongside a reasoning agent, observes its internal
state (activations) and/or its step-by-step reasoning trace, and raises an alert to the user when a
step looks like an **injected/absorbed premise** rather than a **genuine inference** derived from
trusted inputs.

This repo is a scaffold to explore that:

1. **Instrument** an agent so each reasoning step and (optionally) its hidden activations are captured.
2. **Label** steps as genuine-inference vs injected-premise using a red-team corpus of poisoned
   documents / web pages.
3. **Train** a small probe/classifier on activations (and/or a text-based detector on the trace).
4. **Monitor** live: score each step, flag premises whose provenance can't be traced to trusted
   context, and surface alerts.

## Layout

```
reasoning-monitor/
├── src/reasoning_monitor/
│   ├── agent/          # instrumented reasoning agent + activation capture hooks
│   ├── detector/       # activation probe + text-based premise detector
│   ├── monitor/        # live step scorer + alerting
│   └── data/           # dataset schema + loaders
├── datasets/
│   ├── benign/         # clean documents / traces
│   └── poisoned/       # red-team injected-premise corpus
├── experiments/        # training + eval scripts
├── notebooks/          # exploration
├── tests/
└── docs/               # threat model + design notes
```

## Status

Early scaffold. See [docs/threat-model.md](docs/threat-model.md) and [docs/roadmap.md](docs/roadmap.md).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
