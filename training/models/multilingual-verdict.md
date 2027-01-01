# Model card: multilingual Real/Fake verdict encoder (v0.1)

This card documents the optional local multilingual verdict encoder loaded
through `FND_MULTILINGUAL_TRANSFORMER_MODEL`. By default it is used only on
the non-English route (`fnd/detector.py`); English input keeps the default
`hamzab/roberta-fake-news-classification` model. Setting
`FND_MULTILINGUAL_TRANSFORMER_ENGLISH=true` opts English verdicts into this
encoder as well (the gatekeeper, web, AI and clickbait stages still run). The
machine-readable license
inventory is [`models/manifest.json`](../../models/manifest.json); the human
summary is [`MODEL_LICENSES.md`](../../MODEL_LICENSES.md).

## Model and author

- **Model name and version:** FND multilingual verdict encoder v0.1, a
  two-class sequence classifier fine-tuned from
  `google-bert/bert-base-multilingual-cased` (about 178M parameters, 679 MiB
  `model.safetensors`). Base revision
  `3f076fdb1ab68d5b2880cb87a0886f315b8146f8` (observed 2027-01-01).
- **Base model and license:** `google-bert/bert-base-multilingual-cased` is
  Apache-2.0 (Hugging Face model card metadata). The saved classifier writes
  explicit `id2label = {0: "REAL", 1: "FAKE"}` so `fnd/transformer.py` maps
  labels without relying on positional defaults.
- **Author and contact:** trained and maintained by the Fake News Detection
  System maintainers (`rdxhemadri`). Open an issue in this repository for model
  card corrections or adapter bugs.
- **Intended use:** an optional wording-and-structure Real/Fake signal for
  non-English text when live evidence and multilingual NLI cannot answer. It is
  one signal in the pipeline, never a truth oracle, and never a replacement for
  evidence, human review or the v1.0 evaluation gate.
- **Out of scope:** Satire detection, claim-level verification, high-stakes
  moderation or legal decisions, and languages or domains not covered by the
  training data. English is optional and off by default because the encoder is
  trained on claim-style text, while the default English RoBERTa covers
  article-style text.

## How the app uses the model

- **Loading:** `fnd/detector.py` constructs
  `TransformerClassifier(settings.multilingual_transformer_model,
  max_chars=settings.max_model_chars)` when the variable is set. The
  `transformers` pipeline loads lazily on the first request that needs it;
  stage errors are logged, recorded in the trail and turn into an abstention
  instead of crashing the request.
- **Routing:** non-English input skips the English-only stages and runs web
  evidence first (when enabled), then this model. Setting
  `FND_MULTILINGUAL_TRANSFORMER_ENGLISH=true` makes English try this encoder
  before the English RoBERTa/TF-IDF models (still after the gatekeeper and web
  stages). The verdict method is `Multilingual transformer` and the trail
  records a `multilingual_model` step.
- **Label and confidence mapping:** the pipeline returns `REAL` or `FAKE` with
  a softmax score. `fnd/transformer.py` maps `REAL` → `Real` and `FAKE` →
  `Fake`. When a `calibration.json` file sits next to a local model folder,
  the top-class probability is rescaled with its fitted temperature factor
  before it is reported × 100 and rounded to one decimal
  (`FND_MULTILINGUAL_TRANSFORMER_TEMPERATURE` overrides it; `0` = auto). The
  factor never changes the predicted label. The reported confidence is a
  calibrated model score, not a probability that the claim is true.
- **Truncation:** text is truncated to `FND_MAX_MODEL_CHARS` characters (1500
  by default) before tokenization and to 512 tokens by the runtime pipeline.
  Training used a 192-token maximum, so long articles see more tokens at
  inference than during training.
- **Not bundled with the core app:** the weights are not committed to git. The
  repository ships the data builder, the fine-tuning script and this card.

## Data and training

The training and validation CSVs are produced by
`training/build_multilingual_verdict_data.py` from three public,
permissively licensed datasets:

| Source (license) | Split | Rows | Notes |
| --- | --- | ---: | --- |
| [`chengxuphd/liar2`](https://huggingface.co/datasets/chengxuphd/liar2) (Apache-2.0) | train + valid | 12,176 / 1,521 | PolitiFact statements; ratings 0/1 → Fake, 4/5 → Real, borderline 2/3 excluded, ≥ 40 characters |
| [`ju-resplande/portuguese-fact-checking`](https://huggingface.co/datasets/ju-resplande/portuguese-fact-checking) Fake.br + COVID19.BR (MIT) | remaining rows, 90/10 split | 7,548 / 839 | Fake.br and COVID19.BR articles after removing every frozen benchmark item; ≥ 200 / ≥ 100 characters |
| [`utahnlp/x-fact`](https://huggingface.co/datasets/utahnlp/x-fact) (MIT) | train + dev | 13,803 / 1,835 | Claims in 13 languages (ar, de, es, hi, id, it, ka, pl, pt, ro, sr, ta, tr); false/mostly false → Fake, true/mostly true → Real, other labels excluded |
| **Total** | train / validation | **33,527 / 4,195** | Labels: 0 = REAL, 1 = FAKE; 13,977 Real / 19,550 Fake in train |

- **Splits:** LIAR2 train→train and valid→validation; X-Fact train→train and
  dev→validation; the frozen LIAR2 test split and X-Fact test/zeroshot splits
  are never read by the builder. Portuguese rows are split 90/10 per source and
  label with seed 42.
- **Leakage guard:** rows whose case-folded SHA-256 fingerprint or 8-word
  shingle overlap (≥ 50% of the shorter text) matches `benchmark/external/items.jsonl`,
  `benchmark/dataset.jsonl`, `benchmark/heldout.jsonl` or
  `data/satire_train_extra.jsonl` are removed (205 rows from the training
  inputs — including 203 Portuguese rows matching frozen benchmark items — plus
  1 X-Fact validation row). Train/validation duplicates are removed (12
  validation overlaps, 39 train duplicates, 1 validation duplicate).
- **Preprocessing:** whitespace normalised; tokenizer truncation to 192 tokens
  with dynamic padding; no text augmentation, lowercasing or URL stripping
  beyond the datasets' own cleaning.
- **Random seed:** 42 (Python, PyTorch, CUDA).
- **Hyperparameters:** base `google-bert/bert-base-multilingual-cased`, 2
  labels (`REAL`/`FAKE`), 3 epochs, batch size 16 (length-bucketed batches),
  eval batch size 32, max length 192, learning rate 2e-5 with 6% linear warmup
  and cosine decay, weight decay 0.01, AdamW, gradient clipping 1.0, balanced
  class-weighted cross-entropy, fp16 autocast, best checkpoint selected by
  validation macro F1. The script is `training/finetune_multilingual_verdict.py`.
- **Hardware and runtime:** one NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM),
  16 CPU cores, 15 GB RAM; PyTorch 2.16.0+cu132, Transformers 5.27.1,
  Python 3.12. Full training took about 17 minutes (about 5.5 minutes per
  epoch including validation). CPU training works but is much slower; do not
  expect identical throughput.

Training command (after `pip install -r requirements-ml.txt pyarrow`):

```bash
python training/build_multilingual_verdict_data.py \
  --output-dir .cache/multilingual-verdict-data
python training/finetune_multilingual_verdict.py \
  --train .cache/multilingual-verdict-data/train.csv \
  --val .cache/multilingual-verdict-data/val.csv \
  --model google-bert/bert-base-multilingual-cased \
  --output .cache/multilingual-verdict \
  --epochs 3 --batch-size 16 --max-length 192 --class-weights
```

## Results

### Validation (in-distribution, used for checkpoint selection)

Validation rows: 4,195 (1,521 English from LIAR2; 1,446 Portuguese = 694
Fake.br + 145 COVID19.BR + 607 X-Fact `pt`; 1,228 X-Fact claims in 12 other
languages). These numbers selected the checkpoint reported here and are not a
held-out evaluation.

| Metric | Epoch 1 | Epoch 2 (selected) | Epoch 3 |
| --- | ---: | ---: | ---: |
| Validation accuracy | 0.7776 | **0.7871** | 0.7845 |
| Validation macro F1 | 0.7723 | **0.7829** | 0.7796 |
| Validation loss (class-weighted) | 0.4696 | **0.4750** | 0.5883 |

Epoch 2 had the best validation macro F1 (0.7829), so its checkpoint is the
selected one. Epoch 3 overfit (loss rose from 0.475 to 0.588 while accuracy
fell). Overall validation ECE on the best checkpoint is 0.0572 (top-label,
in-distribution); this is not a calibrated probability of truth.

By language at the selected epoch 2 checkpoint (192-token validation):

| Language | N | Real / Fake | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Arabic (`ar`) | 89 | 11 / 78 | 0.8764 | 0.4671 |
| German (`de`) | 69 | 7 / 62 | 0.8986 | 0.5839 |
| English (`en`) | 1,521 | 591 / 930 | 0.7567 | 0.7492 |
| Spanish (`es`) | 74 | 56 / 18 | 0.7703 | 0.5625 |
| Hindi (`hi`) | 98 | 0 / 98 | 1.0000 | n/a |
| Indonesian (`id`) | 153 | 16 / 137 | 0.8889 | 0.6762 |
| Italian (`it`) | 95 | 60 / 35 | 0.7263 | 0.6708 |
| Georgian (`ka`) | 153 | 99 / 54 | 0.6732 | 0.5544 |
| Polish (`pl`) | 142 | 107 / 35 | 0.7746 | 0.5530 |
| Portuguese (`pt`) | 1,446 | 687 / 759 | 0.8057 | 0.8042 |
| Romanian (`ro`) | 52 | 19 / 33 | 0.6346 | 0.6102 |
| Serbian (`sr`) | 78 | 7 / 71 | 0.8974 | 0.5726 |
| Tamil (`ta`) | 130 | 38 / 92 | 0.7385 | 0.6735 |
| Turkish (`tr`) | 95 | 61 / 34 | 0.7789 | 0.7465 |
| **All** | **4,195** | **1,759 / 2,436** | **0.7871** | **0.7830** |

Per-source validation accuracy: Fake.br 0.9741 (n=694), COVID19.BR 0.7724
(n=145), LIAR2 English 0.7567 (n=1,521), X-Fact all languages 0.7428
(n=1,835). Hindi has no Real validation rows, so its 1.0000 accuracy mostly
reflects predicting the majority Fake class; macro F1 is `n/a` because the Real
class has no support. Low macro F1 with high accuracy in other imbalanced
languages (Arabic, Serbian) shows the same majority-class effect.

Re-scoring the same validation set at the app's runtime limits (1500
characters, 512 tokens) gives accuracy 0.7869 and macro F1 0.7827 (ECE 0.0578),
practically unchanged from the 192-token validation above.

### Validation temperature calibration

The raw softmax scores are overconfident. `training/calibrate_multilingual_verdict.py`
fits a single temperature factor on the validation split only (never on the
external benchmark or any gate set) by minimising negative log-likelihood, and
writes `calibration.json` next to the local model folder:

```bash
python training/calibrate_multilingual_verdict.py \
  --model .cache/multilingual-verdict \
  --val .cache/multilingual-verdict-data/val.csv
```

| Metric on validation (n=4,195) | Raw softmax | Temperature scaled (T=1.555) |
| --- | ---: | ---: |
| Accuracy (unchanged by design) | 0.7871 | 0.7871 |
| Macro F1 (unchanged by design) | 0.7829 | 0.7829 |
| ECE (10 bins, top-label) | 0.0572 | **0.0072** |
| Brier | 0.1483 | **0.1437** |
| Negative log-likelihood | 0.4599 | **0.4349** |

The fit is in-distribution validation calibration; it does not make the score a
probability of truth and may be less calibrated on new publishers or domains.

### Supplementary external benchmark (frozen, 550 items)

Configuration: `2027-01-01-multilingual-verdict`, cached local models, live web
check off, `--multilingual-model .cache/multilingual-verdict`, same setup as
the first [`2027-01-01-local-cached`](../../benchmark/external/results/2027-01-01-local-cached-report.md)
run except the multilingual encoder is now configured. Raw predictions, metrics
and full report:
[`results/2027-01-01-multilingual-verdict-report.md`](../../benchmark/external/results/2027-01-01-multilingual-verdict-report.md),
[`results/2027-01-01-multilingual-verdict-metrics.json`](../../benchmark/external/results/2027-01-01-multilingual-verdict-metrics.json),
[`results/2027-01-01-multilingual-verdict-predictions.jsonl`](../../benchmark/external/results/2027-01-01-multilingual-verdict-predictions.jsonl).

| Metric | First run (`2027-01-01-local-cached`) | With v0.1 encoder (`2027-01-01-multilingual-verdict`) | 95% CI (this run) |
| --- | ---: | ---: | --- |
| Items | 550 | 550 | |
| Accuracy (abstentions count as misses) | 0.2073 | 0.6836 | 0.645 – 0.724 |
| Answered accuracy | 0.4597 | 0.6912 | n/a |
| Coverage | 0.4509 | 0.9891 | 0.976 – 0.995 |
| Abstention rate | 0.5491 | 0.0109 | 0.005 – 0.024 |
| Binary macro F1 (Real/Fake) | 0.3076 | 0.7031 | 0.662 – 0.741 |
| ECE (top-label, answered only) | 0.4678 | 0.238 | 0.201 – 0.276 |
| Brier (top-label, answered only) | 0.4453 | 0.250 | 0.218 – 0.282 |

By language:

| Language | N | Real / Fake | Answered | Accuracy | Answered accuracy | Binary macro F1 | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` (LIAR2 claims) | 250 | 125 / 125 | 250 | 0.460 | 0.460 | 0.505 | 0.468 | 0.445 |
| `pt` (Fake.br/COVID19.BR) | 150 | 75 / 75 | 150 | 0.880 | 0.880 | 0.880 | 0.077 | 0.084 |
| `hi` (X-Fact) | 60 | 0 / 60 | 60 | 1.000 | 1.000 | 0.500 | 0.003 | 0.000 |
| `ta` (X-Fact) | 55 | 25 / 30 | 52 | 0.691 | 0.731 | 0.698 | 0.148 | 0.207 |
| `bn` (X-Fact, unseen) | 35 | 0 / 35 | 32 | 0.886 | 0.969 | 0.470 | 0.088 | 0.040 |

Per-class real/fake precision and recall are in the raw
[report](../../benchmark/external/results/2027-01-01-multilingual-verdict-report.md).
Prediction paths: 296 multilingual encoder, 203 English RoBERTa, 45 English
satire-guard labels (all wrong; the set has no satire) and 6 input-check errors.

**Honesty caveats for these numbers:**

- This is a **supplementary diagnostic, not the v1.0 release gate** (#138).
  The frozen set has no satire strata, no double annotation and no verified
  domain quotas.
- **Portuguese, Hindi and Tamil are in-distribution by dataset:** the
  Portuguese benchmark items come from the same Fake.br/COVID19.BR corpora and
  the Hindi/Tamil items from the same X-Fact collection as the training data
  (different rows; matching frozen rows were removed from training). The scores
  show the model learns those datasets, not that it generalises to new
  publishers or topics.
- **Bengali is an unseen training language:** it appears in X-Fact
  `zeroshot` only and never in train/dev, so `xf_bn` is the only true
  cross-lingual transfer result here. It contains only Fake items (35), so it
  measures Fake recall (0.886) only.
- **Hindi and Bengali items are all Fake** in the frozen benchmark (60 and 35
  items), so Real precision/recall is undefined for those languages. Their
  binary macro F1 is 0.500 and 0.470 only because the undefined Real class
  counts as zero; read the per-class numbers in the report instead. Tamil has
  both classes (30 Fake / 25 Real) and is the informative Indic result: 0.691
  accuracy (0.731 on the 52 answered), with Real recall 0.520 and Fake recall
  0.833.
- **Six items are too short for the 40-character input check** (3 Tamil, 3
  Bengali), so they return `Error` and count as unanswered. All English,
  Portuguese and Hindi items were answered.
- **English is still the default English route, but not identical:** the 203
  RoBERTa answers (114 correct) and 45 wrong satire-guard labels are unchanged.
  Two short English claims (`EXT-EN-0131`, `EXT-EN-0160`) are misdetected as
  Czech by the stopword language heuristic, so the multilingual encoder now
  scores them (1 correct, 1 wrong). That moves English from 114/250 to 115/250
  (0.456 to 0.460) and answered from 248 to 250; it is a language-routing false
  positive, not an improvement in English detection.
- **Confidence is uncalibrated in this run.** Overall ECE 0.238 is dominated by
  English RoBERTa (ECE 0.468); the multilingual rows have lower ECE here because
  they are in-distribution, but scores are raw softmax, not probabilities of
  truth. (The next run adds validation-fitted temperature scaling.)
- **Serving truncation:** training used 192 tokens; the app allows 512 tokens
  (1500 characters by default). On validation, scoring at 1500 characters /
  512 tokens changed accuracy by -0.0002 (0.7871 → 0.7869), so truncation is
  not driving these numbers.

### Calibrated English route and claim-safe satire gate (`2027-01-01-calibrated-claim-safe`)

Configuration: `2027-01-01-calibrated-claim-safe`, cached local models, live web
check off, the v0.1 multilingual encoder with `calibration.json`
(`T = 1.555`, fitted on `val.csv` only), `--multilingual-english` (opt into the
encoder for English claims) and the optional claim-safe satire transformer
trained by [`training/finetune_satire_transformer.py`](../finetune_satire_transformer.py)
([model card](satire-transformer.md)). Raw predictions, metrics and report:
[`results/2027-01-01-calibrated-claim-safe-report.md`](../../benchmark/external/results/2027-01-01-calibrated-claim-safe-report.md),
[`results/2027-01-01-calibrated-claim-safe-metrics.json`](../../benchmark/external/results/2027-01-01-calibrated-claim-safe-metrics.json),
[`results/2027-01-01-calibrated-claim-safe-predictions.jsonl`](../../benchmark/external/results/2027-01-01-calibrated-claim-safe-predictions.jsonl).

| Metric | First run (`local-cached`) | v0.1 encoder (`multilingual-verdict`) | Calibrated English + claim-safe satire (`calibrated-claim-safe`) | 95% CI (new run) |
| --- | ---: | ---: | ---: | --- |
| Items | 550 | 550 | 550 | |
| Accuracy (abstentions count as misses) | 0.2073 | 0.6836 | **0.8345** | 0.802 – 0.866 |
| Answered accuracy | 0.4597 | 0.6912 | **0.8438** | n/a |
| Coverage | 0.4509 | 0.9891 | 0.9891 | 0.976 – 0.995 |
| Abstention rate | 0.5491 | 0.0109 | 0.0109 | 0.005 – 0.024 |
| Binary macro F1 (Real/Fake) | 0.3076 | 0.7031 | **0.8337** | 0.801 – 0.863 |
| ECE (top-label, answered only) | 0.4678 | 0.238 | **0.0162** | 0.013 – 0.052 |
| Brier (top-label, answered only) | 0.4453 | 0.250 | **0.114** | 0.098 – 0.131 |

By language in the new run:

| Language | N | Answered | Accuracy | Answered accuracy | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` (LIAR2 claims) | 250 | 250 | 0.792 | 0.792 | 0.027 | 0.154 |
| `pt` (Fake.br/COVID19.BR) | 150 | 150 | 0.880 | 0.880 | 0.046 | 0.075 |
| `hi` (X-Fact) | 60 | 60 | 1.000 | 1.000 | 0.021 | 0.000 |
| `ta` (X-Fact) | 55 | 52 | 0.691 | 0.731 | 0.097 | 0.199 |
| `bn` (X-Fact, unseen) | 35 | 32 | 0.886 | 0.969 | 0.147 | 0.056 |

What changed and what it means:

- **English claims:** all 250 English items now go through the optional
  multilingual encoder (`--multilingual-english`) instead of English RoBERTa,
  lifting English accuracy from 0.460 to 0.792 and removing the 45 wrong
  `Satire` labels. `FND_MULTILINGUAL_TRANSFORMER_ENGLISH` stays off by default
  because the encoder is trained on claim-style text while RoBERTa covers
  article-style English text.
- **Satire gate:** the claim-safe transformer satire classifier raises no false
  `Satire` labels on this 250-item English claim stratum; the bundled TF-IDF
  classifier produced 45. See [`satire-transformer.md`](satire-transformer.md)
  for the held-out satire tradeoff (recall 1.000 with 1 false positive).
- **Calibration:** validation-fitted temperature scaling cuts overall ECE from
  0.238 to 0.0162 and Brier from 0.250 to 0.114 on the answered items. English
  ECE drops 0.468 → 0.027, Portuguese 0.077 → 0.046, Tamil 0.148 → 0.097; Hindi
  rises slightly 0.003 → 0.021 and the small unseen Bengali stratum rises
  0.088 → 0.147 (n=32 answered). The factor was fitted on validation data, not
  on this benchmark, and a single global temperature does not calibrate every
  language equally.
- **Prediction paths:** 544 multilingual encoder answers, 0 satire-guard
  labels, 6 input-check errors (3 Tamil, 3 Bengali items under 40 characters).
- **Same honesty caveats apply:** this is a supplementary diagnostic, not the
  v1.0 gate; Portuguese/Hindi/Tamil remain in-distribution by dataset; Bengali
  has only Fake items; Hindi has only Fake items; the 6 short items still count
  as unanswered; and the calibration and satire thresholds were selected on
  validation data, not on this external set.


## Known failures and limitations

- **Dataset and domain shift:** training mixes short political statements
  (LIAR2, X-Fact) with long news articles (Fake.br/COVID19.BR). Expect weaker
  results on new languages, new publishers, satire, and claims relying on
  recent events or evidence rather than wording.
- **Language imbalance:** training labels are skewed by source and language
  (for example Hindi has only Fake training rows, Arabic and Serbian have very
  few Real rows, Bengali is unseen). Predictions for under-represented
  languages can collapse toward the majority class.
- **Label granularity:** X-Fact's partly-true/misleading/complicated labels and
  LIAR2's barely-true/half-true ratings were excluded, so the model never learns
  those boundaries; it is a binary Real/Fake signal only.
- **Training vs serving truncation:** training used 192 tokens while the app's
  pipeline allows up to 512 tokens, so long articles are scored with a
  different effective context length than during training. The validation
  re-score at 1500 characters / 512 tokens was nearly identical (0.7869 vs
  0.7871 accuracy).
- **Language-routing false positives:** the Latin-script stopword heuristic can
  classify very short English claims containing abbreviations (for example
  `U.S.` and `v.`) as Czech and send them to this encoder instead of the
  English route (2 of 250 English benchmark items).
- **Calibration is validation-fitted, not a guarantee:** temperature scaling
  improves ECE/Brier on validation (0.057 → 0.007) and on the supplementary
  external run, but a single global factor does not calibrate every language
  equally (the small unseen Bengali stratum got worse). It is still not a
  probability of truth on new domains or publishers.
- **English opt-in and satire:** English stays on RoBERTa by default; the
  opt-in `FND_MULTILINGUAL_TRANSFORMER_ENGLISH` route is tuned for claim-style
  text. This encoder does not detect satire; the optional claim-safe
  transformer satire gate is documented separately in
  [`satire-transformer.md`](satire-transformer.md), and non-English satire has
  no dedicated classifier in this route.
- **Licensing:** model weights follow the base model's Apache-2.0 license;
  training data licenses are Apache-2.0 (LIAR2) and MIT (Portuguese
  fact-checking, X-Fact). Preserve attribution and license notices listed in
  `MODEL_LICENSES.md`.

## Reproduction

```bash
pip install -r requirements-ml.txt pyarrow
python training/build_multilingual_verdict_data.py \
  --output-dir .cache/multilingual-verdict-data
python training/finetune_multilingual_verdict.py \
  --train .cache/multilingual-verdict-data/train.csv \
  --val .cache/multilingual-verdict-data/val.csv \
  --model google-bert/bert-base-multilingual-cased \
  --output .cache/multilingual-verdict \
  --epochs 3 --batch-size 16 --max-length 192 --class-weights
python training/calibrate_multilingual_verdict.py \
  --model .cache/multilingual-verdict \
  --val .cache/multilingual-verdict-data/val.csv
export FND_MULTILINGUAL_TRANSFORMER_MODEL=$PWD/.cache/multilingual-verdict
HF_HUB_OFFLINE=1 python scripts/run_external_benchmark.py \
  --multilingual-model "$FND_MULTILINGUAL_TRANSFORMER_MODEL" \
  --multilingual-english \
  --satire-model "$PWD/.cache/satire-transformer" \
  --name calibrated-claim-safe
```

Build the optional claim-safe satire transformer with
`training/finetune_satire_transformer.py` (see
[`satire-transformer.md`](satire-transformer.md)); without `--satire-model`
the bundled TF-IDF satire classifier runs instead. `calibration.json` is read
automatically from a local model folder; set
`FND_MULTILINGUAL_TRANSFORMER_TEMPERATURE` to override the factor or `0` for
auto. The calibration step is fitted on validation data only and never on the
external benchmark or any gate set.

Offline tests (`tests/test_multilingual_training.py`) do not download models,
data or require PyTorch; they check the scripts' label mapping, metric helpers,
overlap guard and that frozen test splits are never read by the data builder.
