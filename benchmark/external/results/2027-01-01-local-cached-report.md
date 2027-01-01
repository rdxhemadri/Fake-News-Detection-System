# Supplementary external benchmark report

> **Not the v1.0 release gate.** This is a supplementary 550-item
> evaluation built from public human-labelled datasets. The pre-registered
> v1.0 gate still needs its independently double-annotated held-out set
> (#138) and its own protocol thresholds. Do not present these numbers as
> the v1.0 gate result.

- Created: 2027-01-01T06:35:34Z
- Protocol: fnd-external-benchmark-v1 (1.0.0)
- Run: 2027-01-01-local-cached
- Items: 550 · predictions: 550 · missing: 0
- Frozen set sha256: `f89709cb7f82539d52142824c33a1ac11718c002295a9295766d8917c52efe78`
- Seed: 42

## Honest limits (from the frozen manifest)

- No satire or satirical_looking_real strata; only binary Real/Fake labels.
- No verified domain quotas (politics/health/science/regional) across strata.
- Not double-annotated with Krippendorff's alpha and an adjudicator; labels come from public dataset curators/fact-checkers.
- The English and Indic strata are claim-level fact-checks, not full articles; there are no Real Hindi/Bengali items in the selected split.
- Portuguese labels are curator/source-level article labels, not per-article independent human review by this project.
- The pre-registered v1.0 protocol remains blocked on its own frozen set (#138).
- English items are short PolitiFact statements (LIAR2, 2011-2019), not full news articles; they test claim-level wording, not article-level detection.
- English and Portuguese datasets are from before 2021; domain and topic shift from today's news is likely.
- Portuguese texts are article bodies without titles; COVID19.BR includes short pieces.
- X-Fact claims are fact-checked statements, not full articles; selecting only true/false labels drops mixed/misleading claims.
- Hindi and Bengali selections contain no Real items; Real precision is undefined for those languages.
- This set cannot substitute for the v1.0 gate set (double annotation, satire strata, domain quotas, article-level Indic items).

## Overall metrics

| Metric | Value | 95% CI |
| --- | ---: | --- |
| Accuracy (abstentions count as misses) | 0.2073 | 0.176 – 0.244 |
| Answered accuracy | 0.4597 | n/a |
| Coverage (answered) | 0.4509 | 0.410 – 0.493 |
| Abstention rate | 0.5491 | 0.507 – 0.590 |
| Binary macro F1 (Real/Fake) | 0.3076 | 0.261 – 0.350 |
| Protocol 3-class macro F1 (includes Satire) | 0.2051 | 0.176 – 0.234 |
| ECE (top-label, answered only) | 0.468 | 0.410 – 0.529 |
| Brier (top-label, answered only) | 0.445 | 0.392 – 0.502 |

## Per-class metrics

| Class | Support | Predicted | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real | 225 | 101 | 0.5545 | 0.2489 | 0.3436 |
| Fake | 325 | 102 | 0.5686 | 0.1785 | 0.2717 |
| Satire | 0 | 45 | 0.0000 | 0.0000 | 0.0000 |

## Confusion matrix

| Expected \ Predicted | Real | Fake | Satire | Abstain |
| --- | ---: | ---: | ---: | ---: |
| Real | 56 | 44 | 24 | 101 |
| Fake | 45 | 58 | 21 | 201 |
| Satire | 0 | 0 | 0 | 0 |
| abstain | 0 | 0 | 0 | 0 |

## Prediction paths

| Value | Count |
| --- | ---: |
| label: Error | 6 |
| label: Fake | 102 |
| label: Real | 101 |
| label: Satire | 45 |
| label: Unknown | 296 |
| method: Input check | 6 |
| method: No verdict | 296 |
| method: RoBERTa deep learning | 203 |
| method: System 1 gatekeeper (satire check) | 45 |

## Subgroups

### Stratum

| Value | N | Fake/Real | Answered | Accuracy | Answered acc. | Binary macro F1 | Real P/R | Fake P/R | ECE | Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| en_claims | 250 | 125/125 | 248/250 | 0.456 | 0.460 | 0.503 | 0.554/0.448 | 0.569/0.464 | 0.468 | 0.445 |
| pt_news | 150 | 75/75 | 0/150 | 0.000 | n/a | 0.000 | 0.000/0.000 | 0.000/0.000 | n/a | n/a |
| xf_bn | 35 | 35/0 | 0/35 | 0.000 | n/a | 0.000 | 0.000/0.000 | 0.000/0.000 | n/a | n/a |
| xf_hi | 60 | 60/0 | 0/60 | 0.000 | n/a | 0.000 | 0.000/0.000 | 0.000/0.000 | n/a | n/a |
| xf_ta | 55 | 30/25 | 0/55 | 0.000 | n/a | 0.000 | 0.000/0.000 | 0.000/0.000 | n/a | n/a |

### Language

| Value | N | Fake/Real | Answered | Accuracy | Answered acc. | Binary macro F1 | Real P/R | Fake P/R | ECE | Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| bn | 35 | 35/0 | 0/35 | 0.000 | n/a | 0.000 | 0.000/0.000 | 0.000/0.000 | n/a | n/a |
| en | 250 | 125/125 | 248/250 | 0.456 | 0.460 | 0.503 | 0.554/0.448 | 0.569/0.464 | 0.468 | 0.445 |
| hi | 60 | 60/0 | 0/60 | 0.000 | n/a | 0.000 | 0.000/0.000 | 0.000/0.000 | n/a | n/a |
| pt | 150 | 75/75 | 0/150 | 0.000 | n/a | 0.000 | 0.000/0.000 | 0.000/0.000 | n/a | n/a |
| ta | 55 | 30/25 | 0/55 | 0.000 | n/a | 0.000 | 0.000/0.000 | 0.000/0.000 | n/a | n/a |

### Source dataset

| Value | N | Fake/Real | Answered | Accuracy | Answered acc. | Binary macro F1 | Real P/R | Fake P/R | ECE | Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| chengxuphd/liar2 | 250 | 125/125 | 248/250 | 0.456 | 0.460 | 0.503 | 0.554/0.448 | 0.569/0.464 | 0.468 | 0.445 |
| ju-resplande/portuguese-fact-checking | 150 | 75/75 | 0/150 | 0.000 | n/a | 0.000 | 0.000/0.000 | 0.000/0.000 | n/a | n/a |
| utahnlp/x-fact | 150 | 125/25 | 0/150 | 0.000 | n/a | 0.000 | 0.000/0.000 | 0.000/0.000 | n/a | n/a |

## Latency and cost

- Latency (ms): mean 9.5962, p50 0.67, p95 4.57, total 5277.9
- Cost (USD): 0.0 for the local pipeline; no paid API is called.

## Run configuration

```json
{
  "mode": "run-detector",
  "web": false,
  "offline": false,
  "limited_to": null,
  "dataset_sha256": "f89709cb7f82539d52142824c33a1ac11718c002295a9295766d8917c52efe78",
  "started_at": "2027-01-01T06:35:26Z",
  "finished_at": "2027-01-01T06:35:31Z",
  "note": "Full external benchmark run.",
  "models": {
    "fnd_version": "0.3.0",
    "python": "3.12.16",
    "platform": "Linux-7.3.11-1-omarchy-x86_64-with-glibc2.44",
    "transformer_model": "hamzab/roberta-fake-news-classification",
    "transformer_enabled": true,
    "nli_enabled": true,
    "nli_model": "cross-encoder/nli-deberta-v3-xsmall",
    "multilingual_enabled": true,
    "multilingual_nli_model": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    "multilingual_transformer_model": "none",
    "web_check": false,
    "offline": false,
    "ai_check": false,
    "legacy_enabled": false,
    "run_started_at": "2027-01-01T06:35:26Z"
  },
  "run_name": "2027-01-01-local-cached"
}
```

## Reliability bins

| Bin | Count | Mean confidence | Accuracy | Gap |
| --- | ---: | ---: | ---: | ---: |
| 0.0–0.1 | 0 | n/a | n/a | n/a |
| 0.1–0.2 | 0 | n/a | n/a | n/a |
| 0.2–0.3 | 0 | n/a | n/a | n/a |
| 0.3–0.4 | 0 | n/a | n/a | n/a |
| 0.4–0.5 | 0 | n/a | n/a | n/a |
| 0.5–0.6 | 14 | 0.557 | 0.2143 | 0.3427 |
| 0.6–0.7 | 11 | 0.6475 | 0.0909 | 0.5566 |
| 0.7–0.8 | 13 | 0.7495 | 0.1538 | 0.5956 |
| 0.8–0.9 | 18 | 0.8511 | 0.2222 | 0.6289 |
| 0.9–1.0 | 192 | 0.9898 | 0.5417 | 0.4481 |

Model scores are uncalibrated and are not probabilities that a claim is true. Abstentions are reported rather than hidden. This set is diagnostic only and is not the pre-registered v1.0 release gate.
