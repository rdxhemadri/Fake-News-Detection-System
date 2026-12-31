# Model card: bundled satire classifier (`satire-headlines-tfidf-lr-v1`)

## Model and author

- **Model name and version:** `satire-headlines-tfidf-lr-v1`, bundled at
  `models/satire_model.json.gz` (148 KB gzipped, sha256
  `b95cc0184862a4b904100f5b2da63647df8d29caa7912dd9b3987d353d9f754f`).
- **Base model, revision, and license:** No base neural model. A scikit-learn
  TF-IDF (unigram + bigram) + logistic regression classifier exported to a
  pure-Python JSON format. Project code and weights are MIT; training data
  includes CC BY 4.0 material with attribution below.
- **Author and contact:** Fake News Detection System maintainers
  (`rdxhemadri`). Use GitHub issues for questions or corrections.
- **Intended use:** A secondary satire/parody style signal shown separately in
  the UI and API. It must never be presented as a truth verdict or used alone
  to label an article Real or Fake.
- **Out of scope:** Non-English text, long-form articles, political truth
  adjudication, and calibrated probabilities of truth. The scorer truncates
  input to 800 characters and only sees word/bigram style features.

## Data and training

- **Training data and licenses:**
  - [News Headlines Dataset for Sarcasm Detection](https://github.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection)
    (The Onion vs HuffPost), 28,619 English headlines, **CC BY 4.0**.
    Hugging Face mirror:
    <https://huggingface.co/datasets/rishabhmisra/news-headlines-dataset-for-sarcasm-detection>
    (observed commit `025a79642af4645309250ac9d384cbb09737c6af` on 2026-12-31).
    Attribution: Misra, Rishabh and Prahal Arora. "Sarcasm Detection using News
    Headlines Dataset." *AI Open* 4 (2023): 13-18.
    doi:10.1016/j.aiopen.2023.01.001. Changes: filtered to non-empty headlines,
    split into train/validation/test, and used to train a TF-IDF logistic
    regression model.
  - [data/satire_train_extra.jsonl](../../data/satire_train_extra.jsonl):
    285 curated Indian-context satire/non-satire examples (149 satire, 136
    non-satire) authored for this project under the MIT license. A stratified
    20% slice (57 examples) is held out for validation; the rest is repeated
    15x in training so it is not drowned out by the headline dataset.
- **Split procedure:** stratified 80/10/10 train/validation/test split of the
  headline dataset (`random_state=42`); the held-out set
  `benchmark/heldout.jsonl` was never used in training or threshold selection
  and is used only for the final separate evaluation. The curated set is split
  80/20 with the same seed; only its validation slice is used for threshold
  selection.
- **Preprocessing:** lowercase, token regex `\b\w\w+\b`, TF-IDF with
  `ngram_range=(1, 2)`, `min_df=3`, `max_features=15000`, `sublinear_tf=True`;
  at runtime text is truncated to 800 characters and L2-normalized.
- **Random seed:** `42`.
- **Hyperparameters:** L2 logistic regression with `alpha=0.1` (equivalent to
  `C=10`), `max_iter=1000`, `class_weight="balanced"`. Decision threshold
  selected on validation (`0.51`) under a precision floor (headline precision
  >= 0.82, curated precision >= 0.90).
- **Training command:**

  ```bash
  pip install -r requirements-ml.txt
  python training/train_satire.py \
    --extra data/satire_train_extra.jsonl \
    --heldout benchmark/heldout.jsonl
  ```

- **Runtime and hardware:** CPU only, a few seconds to train and a few
  milliseconds per score at runtime; `scikit-learn` is needed only for
  training, not inference. The exported model uses plain Python.

## Results

Metrics from `models/satire_metrics.json` at threshold `0.51`:

| Metric | Validation (headlines, n=2,862) | Curated validation (n=57) | Headline test (n=2,862) | Held-out domain test (n=24) |
| --- | --- | --- | --- | --- |
| Accuracy | 0.8428 | 0.7895 | 0.8491 | 0.9583 |
| Precision | 0.8258 | 0.9091 | 0.8467 | 1.0000 |
| Recall | 0.8489 | 0.6667 | 0.8343 | 0.9167 |
| F1 | 0.8372 | 0.7692 | 0.8405 | 0.9565 |
| ROC-AUC | — | — | 0.9286 | 1.0000 |

The held-out domain test has only 24 items, so its intervals are wide; it is
reported for transparency, not as a general accuracy claim.

## Known failures and limitations

- Trained on one English headline corpus (US satire vs US news) plus a small
  Indian-context set. Performance on other languages, regions and long-form
  articles is unmeasured.
- The held-out domain test has 24 rows; one false negative changes recall by
  about 8 percentage points.
- Headline style differs from article body; runtime truncation to 800
  characters may discard the cues the model learned.
- Word/bigram features cannot reliably separate satire from opinion,
  sensationalism or unusual real news. False positives on satirical-looking
  real reporting are expected.
- The score is a model probability, not a calibrated probability of truth;
  calibration (ECE/Brier) has not been measured.
- Do not use this model as the sole basis for moderation, publication or legal
  decisions. Keep the satire signal separate from Real/Fake verdicts.
