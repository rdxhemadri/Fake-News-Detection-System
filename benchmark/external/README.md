# Supplementary external benchmark (550 items)

This is a reproducible, **supplementary** external benchmark built from public
human-labelled datasets. It exists to give the project a real, frozen
out-of-distribution check while the pre-registered v1.0 held-out gate set
([#138](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/138))
is still being collected.

> **It is not the v1.0 release gate and cannot pass or fail it.** The v1.0
> protocol requires satire strata, verified domain quotas, double annotation
> with Krippendorff's alpha and an adjudicator. This set has none of those. The
> frozen manifest records every reason it is not the gate set.
>
> For false-positive and abstention rates on legitimate news, opinion and
> satire (where this set has no such strata), see the supplementary
> [`benchmark/error_rates/`](../error_rates/README.md) probe.

## Frozen files

| File | What it is |
| --- | --- |
| `items.jsonl` | 550 frozen items, sha256 `f89709cb7f82539d52142824c33a1ac11718c002295a9295766d8917c52efe78` |
| `manifest.json` | Sources, licenses, selection rules, counts, sha256 and honest limits |
| `results/2027-01-01-local-cached-*` | Raw predictions, metrics JSON and report for the first run (no multilingual verdict encoder) |
| `results/2027-01-01-multilingual-verdict-*` | Raw predictions, metrics JSON and report for the run with the optional v0.1 multilingual verdict encoder |
| `results/2027-01-01-calibrated-claim-safe-*` | Raw predictions, metrics JSON and report for the calibrated English route and optional claim-safe satire transformer |

### Composition

| Stratum | N | Language | Fake / Real | Source (license) |
| --- | ---: | --- | --- | --- |
| `en_claims` | 250 | en | 125 / 125 | [`chengxuphd/liar2`](https://huggingface.co/datasets/chengxuphd/liar2) test split (Apache-2.0) |
| `pt_news` | 150 | pt | 75 / 75 | [`ju-resplande/portuguese-fact-checking`](https://huggingface.co/datasets/ju-resplande/portuguese-fact-checking): 100 Fake.br + 50 COVID19.BR (MIT) |
| `xf_hi` | 60 | hi | 60 / 0 | [`utahnlp/x-fact`](https://huggingface.co/datasets/utahnlp/x-fact) test split (MIT) |
| `xf_ta` | 55 | ta | 30 / 25 | X-Fact test split (MIT) |
| `xf_bn` | 35 | bn | 35 / 0 | X-Fact zero-shot split (MIT) |
| **Total** | **550** | 5 languages | 325 / 225 | |

Label mapping:

- **English (LIAR2, PolitiFact ratings):** `0` pants-fire and `1` false →
  `Fake`; `4` mostly-true and `5` true → `Real`; borderline `2` barely-true and
  `3` half-true are excluded. Statements under 40 characters are excluded so
  every item can be analysed by the pipeline.
- **Portuguese (Fake.br, COVID19.BR):** source label `fake` → `Fake`,
  `true` → `Real`. Bodies only, no titles.
- **Indic claims (X-Fact):** `false`/`mostly false` → `Fake`,
  `true`/`mostly true` → `Real`; mixed, misleading, partly true, complicated
  and other labels are excluded. The selected Hindi, Tamil and Bengali splits
  have no or almost no `Real` examples.

Why LIAR2 instead of an English article dataset: the default English RoBERTa
model (`hamzab/roberta-fake-news-classification`) was trained on the ISOT
"fake-and-real-news" corpus. Many English "fake news" datasets on Hugging Face
are repackagings of ISOT, so evaluating on them would leak the model's training
data. LIAR2 is human fact-checked by PolitiFact and is independent of that
corpus.

### Selection and freeze

`scripts/build_external_benchmark.py` downloads the four raw files into
`.cache/external-benchmark/` (not committed), normalises whitespace, dedupes by
case-folded SHA-256, excludes any item whose 8-word shingles overlap an
excluded frozen repository file by at least 50% (`benchmark/dataset.jsonl`,
`benchmark/heldout.jsonl`, `data/satire_train_extra.jsonl`), and samples
deterministically with seed `42` and fixed per-source quotas. It writes
`items.jsonl` and `manifest.json` with the sha256. Rebuild with:

```bash
pip install -r requirements-ml.txt   # pandas + pyarrow only needed for parquet sources
python scripts/build_external_benchmark.py
```

## Run an evaluation

```bash
# Cached local models, web check off (deterministic, reproducible):
HF_HUB_OFFLINE=1 python scripts/run_external_benchmark.py --name my-run

# No ML extras at all (NLI off, RoBERTa unavailable, abstains on most items):
python scripts/run_external_benchmark.py --offline --name offline-no-ml

# Include free live web search and multilingual NLI (slow; depends on the day):
python scripts/run_external_benchmark.py --web --name live-web

# Evaluate saved predictions without running the detector:
python scripts/run_external_benchmark.py \
  --predictions benchmark/external/results/2027-01-01-local-cached-predictions.jsonl \
  --name re-evaluated

# Optional local multilingual fake/real encoder (train with
# training/finetune_multilingual_verdict.py; see training/models/multilingual-verdict.md):
python scripts/run_external_benchmark.py \
  --multilingual-model /path/to/local/model --name with-multilingual-model

# Optional calibrated English route and claim-safe satire transformer
# (training/finetune_satire_transformer.py; see training/models/satire-transformer.md):
python scripts/run_external_benchmark.py \
  --multilingual-model .cache/multilingual-verdict \
  --multilingual-english \
  --satire-model .cache/satire-transformer \
  --name calibrated-claim-safe
```

The runner verifies `items.jsonl` against the manifest sha256 before scoring,
uses the repository's `fnd/evaluation.py` metrics (bootstrap 95% CIs, ECE,
Brier, subgroups, latency), and writes `<name>-predictions.jsonl`,
`<name>-metrics.json` and `<name>-report.md` under `benchmark/external/results/`
by default. It never tunes thresholds or prompts.

## Results: 2027-01-01 first run

Configuration: `2027-01-01-local-cached`, cached local models, web check off,
NLI enabled (`cross-encoder/nli-deberta-v3-xsmall` and
`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` configured), no multilingual verdict
model, AI-text/legacy stages off. Raw predictions and full report:
[`results/2027-01-01-local-cached-report.md`](results/2027-01-01-local-cached-report.md),
[`results/2027-01-01-local-cached-metrics.json`](results/2027-01-01-local-cached-metrics.json),
[`results/2027-01-01-local-cached-predictions.jsonl`](results/2027-01-01-local-cached-predictions.jsonl).

| Metric | Value | 95% CI |
| --- | ---: | --- |
| Items | 550 | |
| Accuracy (abstentions count as misses) | 0.2073 | 0.176 – 0.244 |
| Answered accuracy | 0.4597 | n/a |
| Coverage | 0.4509 | 0.410 – 0.493 |
| Abstention rate | 0.5491 | 0.507 – 0.590 |
| Binary macro F1 (Real/Fake) | 0.3076 | 0.261 – 0.350 |
| ECE (top-label, answered only) | 0.4678 | 0.410 – 0.529 |
| Brier (top-label, answered only) | 0.4453 | 0.392 – 0.502 |

By language:

| Language | N | Answered | Accuracy | Answered accuracy | Note |
| --- | ---: | ---: | ---: | ---: | --- |
| en (LIAR2 claims) | 250 | 248 | 0.456 | 0.460 | 45 predicted `Satire`; 2 short English claims misdetected as Czech and abstained (6 Tamil/Bengali items hit the 40-character input check) |
| pt (Fake.br/COVID19.BR) | 150 | 0 | 0.000 | n/a | abstained: no live web evidence and no multilingual verdict model |
| hi (X-Fact) | 60 | 0 | 0.000 | n/a | abstained, same reason |
| ta (X-Fact) | 55 | 0 | 0.000 | n/a | abstained, same reason |
| bn (X-Fact) | 35 | 0 | 0.000 | n/a | abstained, same reason |

What this shows honestly:

- The default isolated RoBERTa model does **not** generalise to short
  fact-checked statements: 45.6% accuracy on 248 answered LIAR2 claims, and its
  confidence is badly calibrated there (ECE 0.468). It also mislabels 45 claims
  as `Satire`.
- The local-only configuration with **no multilingual verdict encoder** has
  **zero coverage** on Portuguese and Indic input because the web stage was off
  — the pipeline abstains instead of guessing. That is the intended safe
  behaviour, and the reason the optional encoder below exists.
- This set is a diagnostic; the 50-item in-repo failure-analysis benchmark and
  the 24-item satire held-out set remain separate and are not mixed with it.

## Results: 2027-01-01 multilingual verdict run

Configuration: `2027-01-01-multilingual-verdict`, same cached local models and
web-off setup as the first run, plus the optional v0.1 multilingual Real/Fake
encoder (`FND_MULTILINGUAL_TRANSFORMER_MODEL`, trained by
`training/finetune_multilingual_verdict.py`; details and training data in
[`training/models/multilingual-verdict.md`](../../training/models/multilingual-verdict.md)).
Raw predictions and full report:
[`results/2027-01-01-multilingual-verdict-report.md`](results/2027-01-01-multilingual-verdict-report.md),
[`results/2027-01-01-multilingual-verdict-metrics.json`](results/2027-01-01-multilingual-verdict-metrics.json),
[`results/2027-01-01-multilingual-verdict-predictions.jsonl`](results/2027-01-01-multilingual-verdict-predictions.jsonl).

| Metric | Value | 95% CI |
| --- | ---: | --- |
| Items | 550 | |
| Accuracy (abstentions count as misses) | 0.6836 | 0.645 – 0.724 |
| Answered accuracy | 0.6912 | n/a |
| Coverage | 0.9891 | 0.976 – 0.995 |
| Abstention rate | 0.0109 | 0.005 – 0.024 |
| Binary macro F1 (Real/Fake) | 0.7031 | 0.662 – 0.741 |
| ECE (top-label, answered only) | 0.238 | 0.201 – 0.276 |
| Brier (top-label, answered only) | 0.250 | 0.218 – 0.282 |

By language:

| Language | N | Answered | Accuracy | Answered accuracy | Binary macro F1 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` (LIAR2 claims) | 250 | 250 | 0.460 | 0.460 | 0.505 | 0.468 |
| `pt` (Fake.br/COVID19.BR) | 150 | 150 | 0.880 | 0.880 | 0.880 | 0.077 |
| `hi` (X-Fact) | 60 | 60 | 1.000 | 1.000 | 0.500 | 0.003 |
| `ta` (X-Fact) | 55 | 52 | 0.691 | 0.731 | 0.698 | 0.148 |
| `bn` (X-Fact, unseen) | 35 | 32 | 0.886 | 0.969 | 0.470 | 0.088 |

What this shows honestly:

- The encoder lifts coverage from 45.1% to 98.9% and binary macro F1 from
  0.308 to 0.703 on this supplementary set, and Portuguese/Tamil scores show
  the non-English route actually returns labels instead of abstaining.
- **Portuguese, Hindi and Tamil are in-distribution by dataset** (same corpora
  as training, different rows with frozen-overlap removal). Bengali is the only
  unseen training language. These numbers are not a claim of generalisation to
  new publishers, topics or languages.
- Hindi and Bengali strata contain only Fake items, so Real precision/recall is
  undefined; their macro F1 (0.500/0.470) counts the undefined Real class as
  zero. Read the per-class numbers in the report.
- Six items (3 Tamil, 3 Bengali) are shorter than 40 characters and return
  `Error`, so they count as unanswered.
- English is still routed to RoBERTa (203 answers, 114 correct) plus 45 wrong
  `Satire` labels. Two short English claims (`EXT-EN-0131`, `EXT-EN-0160`) are
  misdetected as Czech by the Latin-script stopword heuristic and scored by the
  multilingual encoder (1 correct, 1 wrong), moving English from 114/250 to
  115/250. That is a routing false positive, not an English improvement.
- ECE 0.238 is still high and dominated by English RoBERTa (ECE 0.468).
  Multilingual scores are raw softmax and uncalibrated; the lower ECE on
  Portuguese/Hindi/Tamil reflects in-distribution data, not a truth
  probability.

## Results: 2027-01-01 calibrated English + claim-safe satire run

Configuration: `2027-01-01-calibrated-claim-safe`, same cached local models and
web-off setup, plus `calibration.json` next to the v0.1 multilingual encoder
(temperature `T = 1.555`, fitted on validation data only by
`training/calibrate_multilingual_verdict.py`), `--multilingual-english` (English
claims opt into the multilingual encoder instead of English RoBERTa) and the
optional claim-safe satire transformer trained by
`training/finetune_satire_transformer.py` (threshold `0.34`, selected on
validation only; see [`training/models/satire-transformer.md`](../../training/models/satire-transformer.md)).
Raw predictions and full report:
[`results/2027-01-01-calibrated-claim-safe-report.md`](results/2027-01-01-calibrated-claim-safe-report.md),
[`results/2027-01-01-calibrated-claim-safe-metrics.json`](results/2027-01-01-calibrated-claim-safe-metrics.json),
[`results/2027-01-01-calibrated-claim-safe-predictions.jsonl`](results/2027-01-01-calibrated-claim-safe-predictions.jsonl).

| Metric | Value | 95% CI |
| --- | ---: | --- |
| Items | 550 | |
| Accuracy (abstentions count as misses) | 0.8345 | 0.802 – 0.866 |
| Answered accuracy | 0.8438 | n/a |
| Coverage | 0.9891 | 0.976 – 0.995 |
| Abstention rate | 0.0109 | 0.005 – 0.024 |
| Binary macro F1 (Real/Fake) | 0.8337 | 0.801 – 0.863 |
| ECE (top-label, answered only) | 0.0162 | 0.013 – 0.052 |
| Brier (top-label, answered only) | 0.114 | 0.098 – 0.131 |

By language:

| Language | N | Answered | Accuracy | Answered accuracy | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` (LIAR2 claims) | 250 | 250 | 0.792 | 0.792 | 0.027 | 0.154 |
| `pt` (Fake.br/COVID19.BR) | 150 | 150 | 0.880 | 0.880 | 0.046 | 0.075 |
| `hi` (X-Fact) | 60 | 60 | 1.000 | 1.000 | 0.021 | 0.000 |
| `ta` (X-Fact) | 55 | 52 | 0.691 | 0.731 | 0.097 | 0.199 |
| `bn` (X-Fact, unseen) | 35 | 32 | 0.886 | 0.969 | 0.147 | 0.056 |

What this shows honestly:

- The optional English route lifts English accuracy from 0.460 to 0.792 and
  removes the 45 wrong `Satire` labels: all 250 English items now go through
  the multilingual encoder, and the claim-safe satire transformer raises no
  false `Satire` labels on this stratum (the bundled TF-IDF classifier raised
  45). `FND_MULTILINGUAL_TRANSFORMER_ENGLISH` stays off by default because the
  encoder is trained on claim-style text while the default English RoBERTa
  covers article-style text.
- Validation-fitted temperature scaling cuts overall answered-item ECE from
  0.238 to 0.016 and Brier from 0.250 to 0.114. The factor was fitted on
  validation data only, never on this benchmark; one global temperature does
  not calibrate every language equally (the small already-in-distribution
  English and Hindi strata moved slightly up, the small unseen Bengali stratum
  moved from 0.088 to 0.147, n=32 answered). Confidence is a calibrated model
  score, still not a probability that a claim is true.
- **Same caveats as above still apply:** Portuguese, Hindi and Tamil are
  in-distribution with the encoder's training data; Bengali is the only unseen
  training language; Hindi and Bengali contain only Fake items; six short
  Indian-language items still return `Error` and count as unanswered; there is
  still no satire stratum, no domain quotas and no double annotation. This is a
  supplementary diagnostic, not the v1.0 gate.

## Limits and open owner steps

- Not double-annotated by this project; labels come from dataset curators and
  professional fact-checkers. No Krippendorff's alpha, no satire items, no
  domain quotas, no article-level Indic items. The v1.0 gate remains open
  (see [`docs/EVALUATION_GATE.md`](../../docs/EVALUATION_GATE.md)).
- English and Indic items are short claims, not full articles. Portuguese
  bodies are from 2017–2020. Domain and time shift from today's news is likely.
- Hindi and Bengali strata have no `Real` items, so Real precision/recall is
  undefined for them.
- The `local-cached` run had the web stage off. A `--web` run exercises the
  multilingual evidence route but depends on live search results and takes
  minutes per language; run it when needed and archive the output with a date.
- Do not tune prompts, thresholds or query templates on these items if you
  intend to keep reporting them as an external benchmark.
