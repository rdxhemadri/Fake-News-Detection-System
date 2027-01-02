# Benchmark

A small, honest failure-analysis test of the detector on 50 items: 20 real news
items, 20 viral hoaxes (many in Indian English / WhatsApp-forward style) and 10
satire pieces. The latest run used the current pipeline including the System 1
satire gate, claim-level checks, RoBERTa, TF-IDF fallback and live web search.

- `dataset.jsonl`: the 50 items. Each line has `id`, `category`, `expected`,
  `origin`, `source_url` and `text`.
- `run_benchmark.py`: runs every item through each stage separately and then
  through the full pipeline. Writes `results.json` and `REPORT.md` with
  dynamic counts.
- `REPORT.md`: the latest result table, including the places where RoBERTa was
  100% confident and wrong. Live web results depend on the day of the run.
- `calibrate.py` / `CALIBRATION.md`: ECE, Brier score and reliability bins for
  the saved run (a diagnostic on this small set, not the v1.0 held-out gate).
  Recompute with `python benchmark/calibrate.py --output benchmark/CALIBRATION.md`.
- `heldout.jsonl`: 24 fresh items (12 satire, 6 news-style, 6 hoax-style) used
  only to evaluate the satire classifier. They are never used in training.
- `annotation/GUIDELINES.md` and `annotation/TEMPLATE.csv`: how to collect and
  double-annotate the independent v1.0 held-out set (#138), with
  `scripts/annotation_agreement.py` for pre-adjudication Krippendorff's alpha.
- `eval_satire.py`: writes `SATIRE.md`, comparing generic cues only, the
  trained classifier and the combined gate.
- `../training/train_satire.py`: trains the small pure-Python scorer shipped
  in `../models/satire_model.json.gz` from the open CC BY 4.0 News Headlines
  Dataset for Sarcasm Detection plus `../data/satire_train_extra.jsonl`.
- `../models/satire_metrics.json`: validation, headline test and held-out
  metrics for the satire model.
- `error_rates/`: frozen 180-item RSS probe measuring false-positive and
  abstention rates on news, opinion and satire, with published per-item
  predictions and independent replication steps. A supplementary diagnostic,
  not the v1.0 gate.

## Run it

```bash
pip install -r requirements-ml.txt

# The TF-IDF fallback needs model.pkl and vector.pkl (both are gitignored).
# Download the sample training data and create them:
curl -sL https://huggingface.co/datasets/GonzaloA/fake_news/resolve/main/train.csv -o data/gonzalo_train.csv
python - <<'PY'
import pandas as pd
df = pd.read_csv("data/gonzalo_train.csv", sep=";")[["title", "text", "label"]]
df["text"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).str.strip()
sample = df.groupby("label", group_keys=False).sample(n=3000, random_state=42)[["text", "label"]]
sample.to_csv("data/news.csv", index=False)
PY
python train.py --data data/news.csv

# Run the 50-item benchmark (needs internet for the live web check)
python benchmark/run_benchmark.py

# Or skip the live web check
python benchmark/run_benchmark.py --skip-web

# Evaluate the satire gate on the frozen held-out set
python benchmark/eval_satire.py
```

The RoBERTa model (~500 MB) and the optional AI-text model are cached by
Hugging Face after the first download.

## Satire classifier

```bash
# Dataset: News Headlines Dataset for Sarcasm Detection (CC BY 4.0)
curl -sL https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset.json \
  -o data/sarcasm_headlines.jsonl
python training/train_satire.py \
  --dataset data/sarcasm_headlines.jsonl \
  --extra data/satire_train_extra.jsonl \
  --heldout benchmark/heldout.jsonl
python benchmark/eval_satire.py
```

Training uses scikit-learn (`TfidfVectorizer` 1–2 grams + logistic regression);
runtime scoring in `fnd/satire.py` is pure Python and needs no ML package. The
285 curated examples in `../data/satire_train_extra.jsonl` (149 satire, 136 not
satire) are split into train and validation with a stratified 80/20 split and
repeated 15 times in training. The threshold is chosen on validation data only
(the Onion/HuffPost validation split plus the curated validation slice), never
on `heldout.jsonl`. Regularization was selected on validation (`alpha=0.1`).
Current metrics are in `SATIRE.md` and `../models/satire_metrics.json`.

## How the dataset was built

- **Real (20)**: RSS titles and summaries collected on 2026-12-18 from BBC
  News, NPR, The Guardian, Al Jazeera, The Hindu and NDTV. The source URL of
  each item is in `dataset.jsonl`.
- **Hoax (20)**: text written for this benchmark from recurring, publicly
  debunked WhatsApp forwards and viral claims. Many are in Indian English
  style. They are not private messages copied from anyone's phone.
- **Satire (10)**: original text written in the style of The Onion, Faking
  News and The Beaverton.
- **Held-out satire (24)**: original items written for this repository after
  the initial benchmark; not used in training or threshold selection.

## Scoring

- Real: hit when the stage says `Real`.
- Hoax: hit when the stage says `Fake`.
- Satire: hit when the stage does **not** say `Fake`. Satire is not a factual
  claim; this rule measures false "misinformation" flags. The full pipeline
  can also return `Satire`.
- No answer (`None`) is a miss for Real and Hoax.

## Honest limits

Fifty items is a small sample. The live web stage depends on search results
on the day of the run. The TF-IDF model was trained on only 6,000 rows of a
public dataset. Use this benchmark to find failure modes, not to claim a
general accuracy number.
