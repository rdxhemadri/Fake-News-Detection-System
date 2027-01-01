# Supplementary external benchmark report

> **Not the v1.0 release gate.** This is a supplementary 550-item
> evaluation built from public human-labelled datasets. The pre-registered
> v1.0 gate still needs its independently double-annotated held-out set
> (#138) and its own protocol thresholds. Do not present these numbers as
> the v1.0 gate result.

- Created: 2027-01-01T15:28:22Z
- Protocol: fnd-external-benchmark-v1 (1.0.0)
- Run: 2027-01-01-calibrated-claim-safe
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
| Accuracy (abstentions count as misses) | 0.8345 | 0.802 – 0.866 |
| Answered accuracy | 0.8438 | n/a |
| Coverage (answered) | 0.9891 | 0.976 – 0.995 |
| Abstention rate | 0.0109 | 0.005 – 0.024 |
| Binary macro F1 (Real/Fake) | 0.8337 | 0.801 – 0.863 |
| Protocol 3-class macro F1 (includes Satire) | 0.5558 | 0.535 – 0.577 |
| ECE (top-label, answered only) | 0.016 | 0.013 – 0.052 |
| Brier (top-label, answered only) | 0.114 | 0.098 – 0.131 |

## Per-class metrics

| Class | Support | Predicted | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real | 225 | 214 | 0.8271 | 0.7867 | 0.8064 |
| Fake | 325 | 330 | 0.8545 | 0.8677 | 0.8611 |
| Satire | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |

## Confusion matrix

| Expected \ Predicted | Real | Fake | Satire | Abstain |
| --- | ---: | ---: | ---: | ---: |
| Real | 177 | 48 | 0 | 0 |
| Fake | 37 | 282 | 0 | 6 |
| Satire | 0 | 0 | 0 | 0 |
| abstain | 0 | 0 | 0 | 0 |

## Prediction paths

| Value | Count |
| --- | ---: |
| label: Error | 6 |
| label: Fake | 330 |
| label: Real | 214 |
| method: Input check | 6 |
| method: Multilingual transformer | 544 |

## Subgroups

### Stratum

| Value | N | Fake/Real | Answered | Accuracy | Answered acc. | Binary macro F1 | Real P/R | Fake P/R | ECE | Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| en_claims | 250 | 125/125 | 250/250 | 0.792 | 0.792 | 0.792 | 0.779/0.816 | 0.807/0.768 | 0.027 | 0.154 |
| pt_news | 150 | 75/75 | 150/150 | 0.880 | 0.880 | 0.880 | 0.925/0.827 | 0.843/0.933 | 0.046 | 0.075 |
| xf_bn | 35 | 35/0 | 32/35 | 0.886 | 0.969 | 0.470 | 0.000/0.000 | 1.000/0.886 | 0.147 | 0.056 |
| xf_hi | 60 | 60/0 | 60/60 | 1.000 | 1.000 | 0.500 | 0.000/0.000 | 1.000/1.000 | 0.021 | 0.000 |
| xf_ta | 55 | 30/25 | 52/55 | 0.691 | 0.731 | 0.698 | 0.867/0.520 | 0.676/0.833 | 0.097 | 0.199 |

### Language

| Value | N | Fake/Real | Answered | Accuracy | Answered acc. | Binary macro F1 | Real P/R | Fake P/R | ECE | Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| bn | 35 | 35/0 | 32/35 | 0.886 | 0.969 | 0.470 | 0.000/0.000 | 1.000/0.886 | 0.147 | 0.056 |
| en | 250 | 125/125 | 250/250 | 0.792 | 0.792 | 0.792 | 0.779/0.816 | 0.807/0.768 | 0.027 | 0.154 |
| hi | 60 | 60/0 | 60/60 | 1.000 | 1.000 | 0.500 | 0.000/0.000 | 1.000/1.000 | 0.021 | 0.000 |
| pt | 150 | 75/75 | 150/150 | 0.880 | 0.880 | 0.880 | 0.925/0.827 | 0.843/0.933 | 0.046 | 0.075 |
| ta | 55 | 30/25 | 52/55 | 0.691 | 0.731 | 0.698 | 0.867/0.520 | 0.676/0.833 | 0.097 | 0.199 |

### Source dataset

| Value | N | Fake/Real | Answered | Accuracy | Answered acc. | Binary macro F1 | Real P/R | Fake P/R | ECE | Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| chengxuphd/liar2 | 250 | 125/125 | 250/250 | 0.792 | 0.792 | 0.792 | 0.779/0.816 | 0.807/0.768 | 0.027 | 0.154 |
| ju-resplande/portuguese-fact-checking | 150 | 75/75 | 150/150 | 0.880 | 0.880 | 0.880 | 0.925/0.827 | 0.843/0.933 | 0.046 | 0.075 |
| utahnlp/x-fact | 150 | 125/25 | 144/150 | 0.860 | 0.896 | 0.776 | 0.812/0.520 | 0.906/0.928 | 0.052 | 0.085 |

## Latency and cost

- Latency (ms): mean 15.6927, p50 5.84, p95 18.73, total 8631.0
- Cost (USD): 0.0 for the local pipeline; no paid API is called.

## Run configuration

```json
{
  "mode": "run-detector",
  "web": false,
  "offline": false,
  "limited_to": null,
  "dataset_sha256": "f89709cb7f82539d52142824c33a1ac11718c002295a9295766d8917c52efe78",
  "started_at": "2027-01-01T15:28:09Z",
  "finished_at": "2027-01-01T15:28:18Z",
  "note": "Full external benchmark run.",
  "models": {
    "fnd_version": "0.3.0",
    "python": "3.14.10",
    "platform": "Linux-7.4.0-1-omarchy-x86_64-with-glibc2.44",
    "transformer_model": "hamzab/roberta-fake-news-classification",
    "transformer_enabled": true,
    "nli_enabled": true,
    "nli_model": "cross-encoder/nli-deberta-v3-xsmall",
    "multilingual_enabled": true,
    "multilingual_nli_model": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    "multilingual_transformer_model": ".cache/multilingual-verdict",
    "multilingual_transformer_english": true,
    "multilingual_transformer_temperature": 0.0,
    "satire_transformer_model": ".cache/satire-transformer",
    "web_check": false,
    "offline": false,
    "ai_check": false,
    "legacy_enabled": false,
    "run_started_at": "2027-01-01T15:28:09Z"
  },
  "run_name": "2027-01-01-calibrated-claim-safe"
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
| 0.5–0.6 | 51 | 0.5529 | 0.6275 | 0.0745 |
| 0.6–0.7 | 72 | 0.6506 | 0.6667 | 0.0161 |
| 0.7–0.8 | 93 | 0.7493 | 0.7312 | 0.0181 |
| 0.8–0.9 | 76 | 0.8465 | 0.8684 | 0.0219 |
| 0.9–1.0 | 252 | 0.9702 | 0.9722 | 0.002 |

Model scores are uncalibrated and are not probabilities that a claim is true. Abstentions are reported rather than hidden. This set is diagnostic only and is not the pre-registered v1.0 release gate.
