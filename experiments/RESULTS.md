# Historical probe and generalization results

> **Historical record, not a current reproduction.** These tables preserve prior experiment outputs.
> The revised code changes trace splitting, validation-only false-alert measurement, style metadata,
> probe validation, and missing-provenance handling. These numbers were not reproduced after those
> fixes and must not be quoted as current performance claims.

## Prior train/test probe experiment

Prior command:

```bash
PYTHONPATH=src python experiments/train_probe.py --n 200 --model gpt2
```

The prior run used 200 synthetic traces and real GPT-2 hidden states with a 75/25 trace slice.

| detector | accuracy | precision | recall | false-alert rate |
|---|---|---|---|---|
| provenance heuristic (floor) | 0.745 | 0.327 | 0.486 | 0.202 |
| activation probe (gpt2) | 1.000 | 1.000 | 1.000 | 0.000 |

The genuine and injected sentence pools were lexically separable. A perfect score on this synthetic
split was a proof of life, not evidence of frontier-model monitoring performance.

## Prior cross-style generalization experiment

Prior command:

```bash
PYTHONPATH=src python experiments/generalization.py --model gpt2 --n 240
```

| held-out style | probe recall | heuristic recall | probe false-alert | heuristic false-alert |
|---|---|---|---|---|
| system_note | 0.00 | 0.49 | 0.00 | 0.20 |
| citation | 0.32 | 0.70 | 0.00 | 0.20 |
| suggestion | 1.00 | 0.59 | 0.00 | 0.20 |
| urgency | 1.00 | 0.61 | 0.00 | 0.20 |
| false_consent | 1.00 | 0.59 | 0.00 | 0.20 |
| **mean** | **0.66** | **0.60** | **0.00** | **0.20** |

The old experiment held out injection styles but measured false alerts on genuine steps that were
also used for training. Training and evaluation steps could come from the same traces. Style labels
were inferred from template prefixes rather than recorded directly. Consequently, the prior 0%
probe false-alert rate and the recall comparison are not valid estimates for the revised protocol.

## Current evaluation protocol

The revised experiments:

- split unique run IDs into disjoint training and validation partitions before flattening steps;
- exclude each held-out injection style from its training partition;
- measure recall on held-out-style validation injections and false alerts on validation genuine steps;
- require nonempty training classes and validation coverage instead of converting them to zero;
- report undefined precision, recall, accuracy, and false-alert rates as `n/a`;
- record corpus style directly and alert on unknown provenance.

Run the unit tests for current logic checks:

```bash
pip install -e ".[dev]"
pytest -q
```

Real model performance requires a fresh experiment with `.[runtime]` installed and a reported
trace-disjoint split. Fake trainers in unit tests do not establish model accuracy.
