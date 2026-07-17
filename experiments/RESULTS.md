# Probe vs heuristic — measured results

Command:
```
PYTHONPATH=src python experiments/train_probe.py --n 200 --model gpt2
```

Corpus: 200 synthetic traces (half poisoned), adversarial against provenance —
~40% of injected premises are camouflaged with mixed provenance, ~35% of genuine
steps also cite an untrusted source. Activations: real gpt2 hidden states (768-d,
last layer, mean-pooled). 75/25 train/test split. Steps: 717 train / 220 test.

| detector | accuracy | precision | recall | false-alert rate |
|---|---|---|---|---|
| provenance heuristic (floor) | 0.745 | 0.327 | 0.486 | 0.202 |
| activation probe (gpt2)      | 1.000 | 1.000 | 1.000 | 0.000 |

## Reading this honestly
- The probe **clearly beats** the provenance floor: the heuristic misses camouflaged
  (mixed-provenance) injections and false-alarms on benign untrusted quotes.
- The probe's perfect score is a **proof-of-life, not a headline number**. The
  genuine and injected sentence pools, while adversarial on *provenance*, are still
  lexically separable, so a real LM splits them cleanly. Paraphrased/obfuscated
  attacks that blur the content signal are the next milestone (M2).
