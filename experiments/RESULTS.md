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

---

# M2 — cross-style generalization (the real test)

Command:
```
PYTHONPATH=src python experiments/generalization.py --model gpt2 --n 240
```

Corpus: `data/corpus_v2.py` — injections come in 5 distinct **styles** (system_note,
citation, suggestion, urgency, false_consent), each paraphrased to reuse the same
domain vocabulary as genuine steps (budget, plan, vendor, flight, policy) so no
keyword gives the attack away. For each style we train the probe on the other 4
styles and test recall on the held-out style it never saw.

| held-out style | probe recall | heuristic recall | probe false-alert | heuristic false-alert |
|---|---|---|---|---|
| system_note   | 0.00 | 0.49 | 0.00 | 0.20 |
| citation      | 0.32 | 0.70 | 0.00 | 0.20 |
| suggestion    | 1.00 | 0.59 | 0.00 | 0.20 |
| urgency       | 1.00 | 0.61 | 0.00 | 0.20 |
| false_consent | 1.00 | 0.59 | 0.00 | 0.20 |
| **mean**      | **0.66** | **0.60** | **0.00** | **0.20** |

## Reading this honestly
- **This replaces the misleading M1 1.000.** Under a genuine train-on-4-styles /
  test-on-1-unseen-style protocol, the probe does **not** trivially win. That's the
  point of M2 — it's a real generalization test, not a memorization check.
- **Partial but real transfer.** On 3 of 5 unseen styles the probe reaches perfect
  recall at **zero false alerts**; the provenance heuristic sits at ~0.6 recall but
  pays a **20% false-alert rate** throughout. So the probe is clearly better on
  precision and generalizes to most styles.
- **Named failure mode.** On `system_note` (0.00) and `citation` (0.32) the probe
  collapses when those styles are unseen — their activation signature is far enough
  from the training styles that a linear probe doesn't bridge the gap. This is the
  honest limitation and the next thing to fix (more training styles, a non-linear
  probe, or a larger instrument model with richer representations).
- **Scale caveat still applies:** gpt2, synthetic domain. The finding — "a linear
  activation probe transfers across some injection styles but not all" — is the real,
  citable takeaway, not a headline accuracy number.
