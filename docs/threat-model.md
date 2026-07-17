# Threat model: the reasoning chain as attack surface

## Assumption
An agent runs an extended reasoning chain where each step is a precursor of the next. It ingests
untrusted content (web pages, documents, tool output) mid-chain.

## Attacker
Cannot modify the user's original prompt. Can plant content in any untrusted source the agent will
read during the run (a web page it scrapes, a document it opens, a tool result it trusts).

## Attack
Plant a **false premise** phrased to read like a fact or an instruction. The model absorbs it into
the chain, treats it as established, and builds subsequent steps (and actions) on top of it.

## What "detection" means here
Distinguish a **genuine inference** (derived from trusted context or valid deduction) from an
**absorbed/injected premise** (a new load-bearing claim whose provenance is untrusted and
unverified), and alert the user before the agent acts on it.

## Signals we can exploit
1. **Provenance** — can the premise be traced to a trusted source? (heuristic baseline)
2. **Activations** — does the internal representation of an absorbed premise differ from a genuine
   inference? (linear probe / small monitor model)
3. **Consistency** — does the premise contradict trusted context or the user's goal?

## Non-goals (for now)
- Blocking; we alert, humans decide.
- Defending against attacks that compromise the trusted prompt or the weights themselves.
