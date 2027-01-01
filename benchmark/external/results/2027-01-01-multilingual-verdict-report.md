# Supplementary external benchmark report

> **Not the v1.0 release gate.** This is a supplementary 550-item
> evaluation built from public human-labelled datasets. The pre-registered
> v1.0 gate still needs its independently double-annotated held-out set
> (#138) and its own protocol thresholds. Do not present these numbers as
> the v1.0 gate result.

- Created: 2027-01-01T11:06:40Z
- Protocol: fnd-external-benchmark-v1 (1.0.0)
- Run: 2027-01-01-multilingual-verdict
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
| Accuracy (abstentions count as misses) | 0.6836 | 0.645 – 0.724 |
| Answered accuracy | 0.6912 | n/a |
| Coverage (answered) | 0.9891 | 0.976 – 0.995 |
| Abstention rate | 0.0109 | 0.005 – 0.024 |
| Binary macro F1 (Real/Fake) | 0.7031 | 0.662 – 0.741 |
| Protocol 3-class macro F1 (includes Satire) | 0.4687 | 0.444 – 0.495 |
| ECE (top-label, answered only) | 0.238 | 0.201 – 0.276 |
| Brier (top-label, answered only) | 0.250 | 0.218 – 0.282 |

## Per-class metrics

| Class | Support | Predicted | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real | 225 | 184 | 0.7120 | 0.5822 | 0.6406 |
| Fake | 325 | 315 | 0.7778 | 0.7538 | 0.7656 |
| Satire | 0 | 45 | 0.0000 | 0.0000 | 0.0000 |

## Confusion matrix

| Expected \ Predicted | Real | Fake | Satire | Abstain |
| --- | ---: | ---: | ---: | ---: |
| Real | 131 | 70 | 24 | 0 |
| Fake | 53 | 245 | 21 | 6 |
| Satire | 0 | 0 | 0 | 0 |
| abstain | 0 | 0 | 0 | 0 |

## Prediction paths

| Value | Count |
| --- | ---: |
| label: Error | 6 |
| label: Fake | 315 |
| label: Real | 184 |
| label: Satire | 45 |
| method: Input check | 6 |
| method: Multilingual transformer | 296 |
| method: RoBERTa deep learning | 203 |
| method: System 1 gatekeeper (satire check) | 45 |

## Subgroups

### Stratum

| Value | N | Fake/Real | Answered | Accuracy | Answered acc. | Binary macro F1 | Real P/R | Fake P/R | ECE | Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| en_claims | 250 | 125/125 | 250/250 | 0.460 | 0.460 | 0.505 | 0.554/0.448 | 0.567/0.472 | 0.468 | 0.445 |
| pt_news | 150 | 75/75 | 150/150 | 0.880 | 0.880 | 0.880 | 0.925/0.827 | 0.843/0.933 | 0.077 | 0.084 |
| xf_bn | 35 | 35/0 | 32/35 | 0.886 | 0.969 | 0.470 | 0.000/0.000 | 1.000/0.886 | 0.088 | 0.040 |
| xf_hi | 60 | 60/0 | 60/60 | 1.000 | 1.000 | 0.500 | 0.000/0.000 | 1.000/1.000 | 0.003 | 0.000 |
| xf_ta | 55 | 30/25 | 52/55 | 0.691 | 0.731 | 0.698 | 0.867/0.520 | 0.676/0.833 | 0.148 | 0.207 |

### Language

| Value | N | Fake/Real | Answered | Accuracy | Answered acc. | Binary macro F1 | Real P/R | Fake P/R | ECE | Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| bn | 35 | 35/0 | 32/35 | 0.886 | 0.969 | 0.470 | 0.000/0.000 | 1.000/0.886 | 0.088 | 0.040 |
| en | 250 | 125/125 | 250/250 | 0.460 | 0.460 | 0.505 | 0.554/0.448 | 0.567/0.472 | 0.468 | 0.445 |
| hi | 60 | 60/0 | 60/60 | 1.000 | 1.000 | 0.500 | 0.000/0.000 | 1.000/1.000 | 0.003 | 0.000 |
| pt | 150 | 75/75 | 150/150 | 0.880 | 0.880 | 0.880 | 0.925/0.827 | 0.843/0.933 | 0.077 | 0.084 |
| ta | 55 | 30/25 | 52/55 | 0.691 | 0.731 | 0.698 | 0.867/0.520 | 0.676/0.833 | 0.148 | 0.207 |

### Source dataset

| Value | N | Fake/Real | Answered | Accuracy | Answered acc. | Binary macro F1 | Real P/R | Fake P/R | ECE | Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| chengxuphd/liar2 | 250 | 125/125 | 250/250 | 0.460 | 0.460 | 0.505 | 0.554/0.448 | 0.567/0.472 | 0.468 | 0.445 |
| ju-resplande/portuguese-fact-checking | 150 | 75/75 | 150/150 | 0.880 | 0.880 | 0.880 | 0.925/0.827 | 0.843/0.933 | 0.077 | 0.084 |
| utahnlp/x-fact | 150 | 125/25 | 144/150 | 0.860 | 0.896 | 0.776 | 0.812/0.520 | 0.906/0.928 | 0.054 | 0.084 |

## Latency and cost

- Latency (ms): mean 13.4049, p50 4.68, p95 19.95, total 7372.7
- Cost (USD): 0.0 for the local pipeline; no paid API is called.

## Run configuration

```json
{
  "mode": "run-detector",
  "web": false,
  "offline": false,
  "limited_to": null,
  "dataset_sha256": "f89709cb7f82539d52142824c33a1ac11718c002295a9295766d8917c52efe78",
  "started_at": "2027-01-01T11:06:28Z",
  "finished_at": "2027-01-01T11:06:35Z",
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
    "multilingual_transformer_model": "/tmp/opencode/multilingual-data/final-model",
    "web_check": false,
    "offline": false,
    "ai_check": false,
    "legacy_enabled": false,
    "run_started_at": "2027-01-01T11:06:28Z"
  },
  "run_name": "2027-01-01-multilingual-verdict"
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
| 0.5–0.6 | 21 | 0.5536 | 0.2857 | 0.2679 |
| 0.6–0.7 | 30 | 0.6518 | 0.5 | 0.1518 |
| 0.7–0.8 | 31 | 0.762 | 0.4194 | 0.3427 |
| 0.8–0.9 | 44 | 0.8525 | 0.4773 | 0.3752 |
| 0.9–1.0 | 418 | 0.9882 | 0.7679 | 0.2202 |

Model scores are uncalibrated and are not probabilities that a claim is true. Abstentions are reported rather than hidden. This set is diagnostic only and is not the pre-registered v1.0 release gate.
