# Calibration report: 50-item benchmark

Generated from the saved development benchmark run (`benchmark/dataset.jsonl`, run 2026-12-20 16:59 UTC).
Recompute with `python benchmark/calibrate.py --output benchmark/CALIBRATION.md`.

> **Diagnostic only, not the v1.0 gate.** These numbers come from the small
> 50-item development benchmark that also informed earlier feature work. They
> are not an independent accuracy claim and n=50 makes ECE/Brier noisy.
> The independent held-out evaluation is gated by the pre-registered protocol
> in `docs/EVALUATION_GATE.md` and needs the frozen set (#138).

## How to read this

- Only answered items (a Real/Fake/Satire label with a 0-100 confidence) enter
  ECE and Brier; items with no clear answer are counted in coverage instead.
- **Correct** means the stage label equals the item's expected label. This is
  stricter for satire than `benchmark/REPORT.md`'s failure-analysis scoring
  (which counts satire as a hit whenever it is not flagged Fake).
- **ECE** is top-label expected calibration error over 10 equal-width bins:
  the average gap between confidence and accuracy, weighted by bin size.
- **Brier** is the mean squared error between confidence (0-1) and whether the
  top label was correct (1) or wrong (0). Lower is better for both.
- Confidence is the model's raw score, not a fitted probability. Nothing here
  changes the runtime confidence; fitting a calibration curve is separate work.

## Summary (all answered items)

| Stage | Answered / total | Coverage | Accuracy (answered) | Accuracy (all) | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full pipeline | 50 / 50 | 100.0% | 70.0% | 70.0% | 0.236 | 0.278 |
| RoBERTa | 50 / 50 | 100.0% | 54.0% | 54.0% | 0.429 | 0.428 |
| TF-IDF fallback | 50 / 50 | 100.0% | 14.0% | 14.0% | 0.428 | 0.312 |
| Live web check | 13 / 50 | 26.0% | 61.5% | 16.0% | 0.259 | 0.270 |

## By expected category

| Stage | Category | Answered / total | Accuracy (answered) | ECE | Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| Full pipeline | Real items | 20 / 20 | 80.0% | 0.176 | 0.159 |
| Full pipeline | Hoax items | 20 / 20 | 55.0% | 0.459 | 0.396 |
| Full pipeline | Satire items | 10 / 10 | 80.0% | 0.433 | 0.282 |
| RoBERTa | Real items | 20 / 20 | 85.0% | 0.127 | 0.109 |
| RoBERTa | Hoax items | 20 / 20 | 50.0% | 0.448 | 0.466 |
| RoBERTa | Satire items | 10 / 10 | 0.0% | 0.994 | 0.989 |
| TF-IDF fallback | Real items | 20 / 20 | 35.0% | 0.197 | 0.268 |
| TF-IDF fallback | Hoax items | 20 / 20 | 0.0% | 0.594 | 0.355 |
| TF-IDF fallback | Satire items | 10 / 10 | 0.0% | 0.559 | 0.315 |
| Live web check | Real items | 6 / 20 | 100.0% | 0.208 | 0.048 |
| Live web check | Hoax items | 5 / 20 | 40.0% | 0.518 | 0.361 |
| Live web check | Satire items | 2 / 10 | 0.0% | 0.835 | 0.706 |

## Reliability bins (all answered items)

### Full pipeline

| Confidence bin | Count | Mean confidence | Accuracy | Gap |
| --- | ---: | ---: | ---: | ---: |
| 0-10% | 0 | - | - | - |
| 10-20% | 0 | - | - | - |
| 20-30% | 0 | - | - | - |
| 30-40% | 0 | - | - | - |
| 40-50% | 0 | - | - | - |
| 50-60% | 2 | 56.3% | 100.0% | 0.437 |
| 60-70% | 4 | 63.0% | 75.0% | 0.120 |
| 70-80% | 11 | 75.3% | 63.6% | 0.117 |
| 80-90% | 9 | 84.3% | 88.9% | 0.046 |
| 90-100% | 24 | 99.0% | 62.5% | 0.365 |

### RoBERTa

| Confidence bin | Count | Mean confidence | Accuracy | Gap |
| --- | ---: | ---: | ---: | ---: |
| 0-10% | 0 | - | - | - |
| 10-20% | 0 | - | - | - |
| 20-30% | 0 | - | - | - |
| 30-40% | 0 | - | - | - |
| 40-50% | 0 | - | - | - |
| 50-60% | 0 | - | - | - |
| 60-70% | 3 | 64.8% | 33.3% | 0.314 |
| 70-80% | 1 | 75.7% | 100.0% | 0.243 |
| 80-90% | 4 | 84.9% | 50.0% | 0.348 |
| 90-100% | 42 | 99.7% | 54.8% | 0.449 |

### TF-IDF fallback

| Confidence bin | Count | Mean confidence | Accuracy | Gap |
| --- | ---: | ---: | ---: | ---: |
| 0-10% | 0 | - | - | - |
| 10-20% | 0 | - | - | - |
| 20-30% | 0 | - | - | - |
| 30-40% | 0 | - | - | - |
| 40-50% | 0 | - | - | - |
| 50-60% | 39 | 55.1% | 17.9% | 0.371 |
| 60-70% | 11 | 63.1% | 0.0% | 0.631 |
| 70-80% | 0 | - | - | - |
| 80-90% | 0 | - | - | - |
| 90-100% | 0 | - | - | - |

### Live web check

| Confidence bin | Count | Mean confidence | Accuracy | Gap |
| --- | ---: | ---: | ---: | ---: |
| 0-10% | 0 | - | - | - |
| 10-20% | 0 | - | - | - |
| 20-30% | 0 | - | - | - |
| 30-40% | 0 | - | - | - |
| 40-50% | 0 | - | - | - |
| 50-60% | 0 | - | - | - |
| 60-70% | 0 | - | - | - |
| 70-80% | 8 | 75.5% | 50.0% | 0.255 |
| 80-90% | 3 | 84.3% | 100.0% | 0.157 |
| 90-100% | 2 | 93.0% | 50.0% | 0.430 |

## Known limits

- The set has 50 items (20 real, 20 hoaxes, 10 satire), so a single item moves
  a bin by 5-10 points; treat the numbers as a bug-finding tool, not a benchmark.
- The web stage answered only 13 of 50 items; its calibration row is tiny.
- Satire is a routing decision. A future calibration fit should be validated on
  the independent held-out set before any confidence value is presented as a
  calibrated probability.
