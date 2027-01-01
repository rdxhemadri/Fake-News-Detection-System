# Model card: claim-safe satire transformer (v0.1)

This card documents the optional transformer satire classifier loaded through
`FND_SATIRE_TRANSFORMER_MODEL`. It is a drop-in alternative to the bundled
pure-Python TF-IDF satire classifier (`models/satire_model.json.gz`). It adds
claim statements as hard negatives so that short fact-checked claims are not
misrouted to `Satire`; the satire signal is still kept separate from Real/Fake
truth verdicts. The machine-readable license inventory is
[`models/manifest.json`](../../models/manifest.json); the human summary is
[`MODEL_LICENSES.md`](../../MODEL_LICENSES.md). The original TF-IDF classifier
is documented in [`satire-classifier.md`](satire-classifier.md).

## Model and author

- **Model name and version:** FND claim-safe satire transformer v0.1, a
  two-class sequence classifier fine-tuned from
  `distilbert/distilbert-base-uncased` (about 66M parameters, ~255 MiB
  `model.safetensors`). Base revision
  `12040accade4e8a0f71eabdb258fecc2e7e948be` (observed 2027-01-01). The script
  default uses the short alias `distilbert-base-uncased`, which resolves to the
  same checkpoint.
- **Base model and license:** `distilbert/distilbert-base-uncased` is
  Apache-2.0 (Hugging Face model card metadata). The saved classifier writes
  explicit `id2label = {0: "NOT_SATIRE", 1: "SATIRE"}` and
  `label2id = {"NOT_SATIRE": 0, "SATIRE": 1}` so the pipeline labels are
  unambiguous.
- **Author and contact:** trained and maintained by the Fake News Detection
  System maintainers (`rdxhemadri`). Open an issue in this repository for model
  card corrections or adapter bugs.
- **Intended use:** an optional English claim-safe satire gate for the
  System 1 gatekeeper (the gatekeeper already skips non-English input). It is a
  style signal, never a Real/Fake verdict and never proof that a claim is
  satire.
- **Out of scope:** non-English text, Real/Fake truth adjudication, individual
  claim verification, high-stakes moderation or legal decisions, and detecting
  every hoax or rumor as satire. The runtime truncates to 256 tokens
  (`TransformerSatireClassifier`), while training used 128 tokens.

## How the app uses the model

- **Loading:** `SystemOneGatekeeper` chooses `TransformerSatireClassifier` when
  `FND_SATIRE_TRANSFORMER_MODEL` points at a local model folder (or a Hugging
  Face model id); otherwise it keeps the bundled `SatireClassifier`. The
  transformer loads lazily on the first English request that reaches the
  gatekeeper, needs the `[ml]` extras (`torch` and `transformers`), and any
  load or inference failure returns no probability so the run falls back to
  generic cues instead of crashing.
- **Threshold:** `TransformerSatireClassifier` reads the validation-selected
  threshold from `metrics.json` (or `satire_metrics.json`) in the local model
  folder. The saved value is **0.34**; it is a tuned decision threshold, not a
  calibrated probability of satire.
- **Routing:** the gatekeeper returns `Satire` only when the classifier
  probability reaches the threshold **and** the text is not a viral-forward or
  health-hoax wording (unless a generic satire cue or explicit parody word is
  present). All other content continues to the normal Real/Fake stages.
- **Runtime:** scoring is one forward pass through DistilBERT; on the model
  used for development (NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM), the external
  benchmark's 550 items in the full pipeline completed in about 8.6 seconds
  total (mean 15.7 ms per item, p95 18.7 ms, including the multilingual encoder
  and all stages).
- **Not bundled with the core app:** the weights are not committed to git. The
  repository ships the training script, this card and the metrics; train a
  checkpoint locally or attach one to your deployment.

## Data and training

The trainer is `training/finetune_satire_transformer.py`. It uses three public,
permissively licensed sources:

| Source (license) | Rows used | Role |
| --- | ---: | --- |
| [News Headlines Dataset for Sarcasm Detection](https://github.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection) (The Onion vs HuffPost), **CC BY 4.0** | 28,619 total; 22,895 train / 2,862 validation / 2,862 test | Headline satire vs real-headline examples; attribution: Misra, R. and Arora, P., "Sarcasm Detection using News Headlines Dataset", *AI Open* 4 (2023): 13-18, doi:10.1016/j.aiopen.2023.01.001. Changes: whitespace-normalised and split by seed 42. |
| [`data/satire_train_extra.jsonl`](../../data/satire_train_extra.jsonl), **MIT** | 285 total (149 satire, 136 non-satire); 228 train rows repeated 8× = 1,824 / 57 validation | Curated Indian-context satire and non-satire examples authored for this project; a stratified 20% slice is validation only. |
| [`chengxuphd/liar2`](https://huggingface.co/datasets/chengxuphd/liar2), **Apache-2.0** | 12,176 English train rows / 1,521 English validation rows | Fact-checked claim statements used **only as non-satire hard negatives**; Liar2 labels are ignored for this task. The frozen test split and the frozen external benchmark are never read for training by the builder, and the multilingual builder's frozen-overlap guard removes overlaps with all frozen repository sets. |

- **Splits:** headline 80/10/10 stratified split (`random_state=42`); curated
  set stratified 80/20 (`random_state=42`); claim CSV rows come from
  `training/build_multilingual_verdict_data.py` (LIAR2 train→train,
  valid→validation). The repository held-out set
  (`benchmark/heldout.jsonl`, 24 items) and failure-analysis benchmark
  (`benchmark/dataset.jsonl`, 50 items) were **never used in training or
  threshold selection**; they are evaluated once after training.
- **Preprocessing:** whitespace normalised; tokenizer truncation to 128 tokens
  with dynamic padding; no augmentation or URL stripping.
- **Random seed:** 42 (Python, PyTorch, CUDA); tokenizer/model
  `num_labels=2`, labels as above.
- **Hyperparameters:** `distilbert-base-uncased`, 3 epochs, batch size 64,
  learning rate 5e-5 with OneCycleLR (`pct_start=0.1`), AdamW weight decay
  0.01, unweighted cross-entropy, max length 128, curated upsample 8. Device
  selected automatically (`cuda` when available).
- **Validation-selected threshold:** on each epoch, choose a threshold in
  `[0.30, 0.95]` maximising `0.6 × headline_F1 + 0.4 × curated_F1` subject to
  headline precision ≥ 0.90, curated precision ≥ 0.90, curated recall ≥ 0.85
  and claim-validation false-positive rate ≤ 1%. Choose the epoch with the
  best validation selection score. Threshold 0.34 at epoch 3.
- **Hardware and runtime:** one NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM),
  15 GB RAM; PyTorch 2.16.0+cu132, Transformers 5.27.1, Python 3.14. Training
  took about 6.3 minutes for 3 epochs (120–138 s per epoch), plus a one-time
  final evaluation and model save. CPU training works but is much slower.

Training command (after `pip install -r requirements-ml.txt pyarrow`):

```bash
python training/build_multilingual_verdict_data.py \
  --output-dir .cache/multilingual-verdict-data
python training/finetune_satire_transformer.py \
  --claims-train .cache/multilingual-verdict-data/train.csv \
  --claims-val .cache/multilingual-verdict-data/val.csv \
  --output .cache/satire-transformer
export FND_SATIRE_TRANSFORMER_MODEL=$PWD/.cache/satire-transformer
```

The trainer downloads the CC BY 4.0 headlines JSON into
`.cache/satire-transformer/` (not committed) and can reuse a local copy with
`--headline-cache`. Then set `FND_SATIRE_TRANSFORMER_MODEL` to the saved
folder. Leave it empty to keep the bundled TF-IDF classifier.

## Results

Threshold 0.34, selected on validation data only. The SATIRE class is the
positive class; held-out and benchmark sets were evaluated once after
training.

| Dataset | N | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Headline validation (in-distribution) | 2,862 | 0.9301 | 0.9369 | 0.9149 | 0.9258 | — |
| Curated validation (57) | 57 | 0.9474 | 1.0000 | 0.9000 | 0.9474 | — |
| Claim validation negatives (FPR) | 1,521 | 0.9974 (4 FP) | — | — | — | — |
| Headline test (in-distribution) | 2,862 | 0.9280 | 0.9302 | 0.9179 | 0.9240 | 0.9799 |
| Held-out domain test (`benchmark/heldout.jsonl`) | 24 | 0.9583 | 0.9231 | 1.0000 | 0.9600 | 0.9931 |
| Failure-analysis benchmark (`benchmark/dataset.jsonl`) | 50 | 0.9800 | 1.0000 | 0.9000 | 0.9474 | 0.9950 |
| External benchmark English claims (`en_claims`) | 250 | — | — | 0.000 flagged | — | — |

- **Held-out domain test:** caught all 12 satire items with 1 false positive
  (`HN07`, "The government will give free smartphones to every citizen who
  shares this message", p=0.982). The bundled TF-IDF classifier caught 11/12
  with 0 false positives (accuracy 0.958, precision 1.000, recall 0.917,
  F1 0.9565). The transformer trades one extra held-out false positive for one
  extra true positive; the combined gate accuracy is 0.958 for both and F1
  0.960 vs 0.9565. The held-out set has only 24 items, so one item moves
  precision/recall by ~4–8 points. Report both, do not cherry-pick.
- **Headline test:** accuracy improved from 0.8491 (bundled TF-IDF) to 0.9280
  (F1 0.8405 → 0.9240), with ROC AUC 0.9799.
- **Claim false positives:** on the 1,521 English LIAR2 validation claims,
  4/1,521 (0.26%) cross the threshold. On the frozen 250-item external English
  claim stratum, 0/250 are labelled `Satire` by the full gate (the bundled
  TF-IDF produced 45/250 wrong `Satire` labels in the
  `2027-01-01-multilingual-verdict` run). This is why the transformer exists.
- **Failure-analysis benchmark:** 9/10 satire items flagged, 0/40 non-satire
  items flagged; the one miss is an acceptable false negative.
- **External benchmark caveat:** `en_claims` has no satire labels; the 0
  flags are a false-positive check only and not a recall measurement. See the
  [`2027-01-01-calibrated-claim-safe` report](../../benchmark/external/results/2027-01-01-calibrated-claim-safe-report.md)
  and [`multilingual-verdict.md`](multilingual-verdict.md) for full-pipeline
  numbers and honesty caveats (the external set is supplementary, not the v1.0
  gate).

## Known failures and limitations

- **Small held-out set:** 24 items; one mistake shifts precision or recall by
  several points. The headline test is larger but in-distribution (US satire vs
  US news headlines).
- **English-only:** trained on English headlines, English curated examples and
  English LIAR2 claims; non-English satire is unmeasured. The gatekeeper skips
  non-English input anyway.
- **One held-out false positive:** a viral "free smartphones" hoax is labelled
  satire by the model (p=0.982) and is not caught by the gatekeeper's
  rumor-forward suppression. The bundled TF-IDF model did not flag it.
- **Threshold, not calibrated probability:** 0.34 is selected on validation
  data under precision/FPR floors; the raw sigmoid score is not a calibrated
  probability of satire. Calibration on a larger independent set is future work.
- **Shortcut and style risk:** models can learn headline quirks and topics
  (The Onion/HuffPost style, Indian-English phrasing, political names). Expect
  drift on new publishers, languages, formats and current slang.
- **Runtime mismatch:** training used 128 tokens while the runtime truncates at
  256 tokens; long text may include cues beyond training lengths.
- **Not truth:** satire is not a factual claim. Never use this signal to label
  a statement Real or Fake, and never use it as the sole basis for moderation,
  publication or legal decisions.

## Reproduction and tests

```bash
pip install -r requirements-ml.txt pyarrow
python training/build_multilingual_verdict_data.py \
  --output-dir .cache/multilingual-verdict-data
python training/finetune_satire_transformer.py \
  --claims-train .cache/multilingual-verdict-data/train.csv \
  --claims-val .cache/multilingual-verdict-data/val.csv \
  --output .cache/satire-transformer
python scripts/run_external_benchmark.py \
  --multilingual-model .cache/multilingual-verdict \
  --multilingual-english \
  --satire-model .cache/satire-transformer \
  --name calibrated-claim-safe
```

Offline tests (`tests/test_claim_safe_satire_and_calibration.py`) do not
download models or require PyTorch: they cover threshold parsing, the lazy
classifier wrapper and error fallback, and the trainer's metric/threshold and
claim-loader helpers. The model card and manifest entry are covered by
`tests/test_multilingual_training.py` and `tests/test_repo_metadata.py`.
