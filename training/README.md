# Training and fine-tuning with no subscription and no GPU

This folder contains small open-source recipes to fine-tune and plug in the
models this project uses. Everything here is optional: the app works with
pretrained Hugging Face models, a local Ollama model or the offline fallbacks.

Read [`docs/FREE_MODELS.md`](../docs/FREE_MODELS.md) for the full list of free
APIs, free GPU notebooks, datasets and licenses, [`docs/MODELS.md`](../docs/MODELS.md)
for the complete default/ideal model list, pairings and phased training plan,
and [`MODEL_LICENSES.md`](../MODEL_LICENSES.md) for the verified inventory and
permissive defaults. This page is the short path.

## What can be fine-tuned, and where it plugs in

| Model role | Shipped default | Recommended base / best free option | Ideal when you have GPU / resources | Plug-in |
| --- | --- | --- | --- | --- |
| Real/Fake text classifier | `hamzab/roberta-fake-news-classification` | `answerdotai/ModernBERT-base`, `microsoft/deberta-v3-base`, `distilroberta-base` | ModernBERT/DeBERTa ensemble; test `Daxlia/Verite` or `roe-ai/difraud-deception-ensemble` | `FND_TRANSFORMER_MODEL=/path/to/saved-model` |
| AI-text classifier | `Hello-SimpleAI/chatgpt-detector-roberta` (license unverified) | `fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0), `yaful/MAGE` | Apollo + MAGE + local perplexity detector; evaluate on M4/RAID/EditLens | `FND_AI_MODEL=/path/to/saved-model` |
| Clickbait / style classifier | Heuristic | `ENTUM-AI/distilbert-clickbait-classifier` | Fine-tuned `distilbert-base-uncased` or `mDeBERTa-v3-base` | `FND_CLICKBAIT_MODEL=/path/to/saved-model` |
| Evidence stance (NLI) | Heuristic rules | `cross-encoder/nli-deberta-v3-xsmall` | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (English), `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (multilingual); test `dleemiller/finecat-nli-ultra-l` or `Horizon-Labs/hallucination-guard-base` | `FND_NLI_MODEL=...` and `FND_ENABLE_NLI=true` |
| Satire gate | Trained TF-IDF logistic regression + generic cues | Optional claim-safe DistilBERT transformer with claim hard negatives (`training/models/satire-transformer.md`) | Multilingual satire encoder + CRED-1 satire domains | `FND_SATIRE_MODEL_PATH`, `FND_SATIRE_TRANSFORMER_MODEL` / `fnd/satire.py` |
| System 1 decision server | Local heuristic | Zero-shot NLI via `training/systemone_server.py` | `pplx-decider-v1.3` Flash (4B), `elephant-1` (9B), `mammoth-1` / `Decision Hard` (27–31B) | `FND_DECISION_ENDPOINT=http://127.0.0.1:8010/v1/systemone` |
| System 2 LLM | Off; local Ollama `qwen3` when on | `qwen3:8b` or small local model | `Qwen/Qwen3.8-27B` (1 GPU), `gpt-oss-120b` or `DeepSeek-V4.1-Flash` (multi-GPU); judge from a different family | `FND_BRAIN_PROVIDER=...` and `FND_BRAIN_MODEL=...` |
| Image AI detector | None (hashes/metadata/C2PA) | `umm-maybe/AI-image-detector` (CC BY 4.0, permissive), `Organika/sdxl-detector` (CC BY-NC 3.0, evaluation only) (HF image-classification pipelines) | `DefakerOne2` behind the media detector contract; `OwensLab/commfor-model-384` with its own loader | `FND_MEDIA_IMAGE_MODEL=...` |
| Audio deepfake detector | None | `Sadanie/pellav2-audio-deepfake-detector` (custom Pella Community License: free under $5M revenue, commercial license above) | `AASIST4` or `pellav2` behind the media detector contract | `FND_MEDIA_DETECTOR_ENDPOINT=...` |
| Video deepfake detector | None | Keyframe sampler + image detector | `DefakerOne2` or open keyframe model behind the media contract | `FND_MEDIA_DETECTOR_ENDPOINT=...` |

### Which to pair with which

- **Satire + generic cues + CRED-1 satire domains** feed the System 1 gate. Never send
  satire to a Real/Fake classifier first.
- **Retriever + NLI reranker + debunk rules** produce evidence, then RoBERTa or a fine-tuned
  encoder only supports the wording signal. Do not let one model decide alone.
- **System 1 (typed choices) + System 2 (JSON verdict with citations) + a judge from a
  different model family.** The answerer and judge must not be the same model.
- **AI-text, clickbait, provenance and media** stay separate signals. They never change
  the Real/Fake verdict.
- **Calibration** pairs with every verdict model: fit temperature/isotonic on validation
  and report ECE/Brier on held-out data.
- **Base-model pairings for fine-tuning:** ModernBERT/DeBERTa for verdict and NLI;
  RoBERTa-large/ModernBERT for AI-text; DistilBERT/mDeBERTa for clickbait; Qwen3.8/Gemma 4
  for System 2 LoRA; a small typed-decision model for System 1.

## Path 1: run an LLM for testing with no own hardware

Use a free API key (see `docs/FREE_MODELS.md` for limits and caveats):

- **Google AI Studio / Gemini free tier**:
  `export FND_BRAIN_PROVIDER=gemini`, `export GEMINI_API_KEY=...`
- **Groq free tier**: `export FND_BRAIN_PROVIDER=groq`, `export GROQ_API_KEY=...`
- **OpenRouter `:free` models**: `export FND_BRAIN_PROVIDER=openrouter`,
  `export OPENROUTER_API_KEY=...`, set a `:free` model id with `FND_BRAIN_MODEL`.
- **Cloudflare Workers AI free daily allowance**: use the OpenAI-compatible
  endpoint with `FND_BRAIN_PROVIDER=custom` and `FND_BRAIN_BASE_URL`.
- **CPU only, offline**: `ollama pull qwen3:0.6b` or `gemma3:270m` and run
  with `OLLAMA_NUM_PARALLEL=1`.

Check the connection with `python -m fnd.brain test`. Free tiers can train on
your prompts, so do not send private newsroom text to free hosted APIs.

## Path 2: train a small encoder on a free GPU (Kaggle or Colab)

1. Open a free **Kaggle Notebook** (about 30 GPU hours per week, T4 x2) or
   **Google Colab** (free T4 when available).
2. In the notebook:

```bash
%cd /kaggle/working
!git clone https://github.com/rdxhemadri/Fake-News-Detection-System.git
%cd Fake-News-Detection-System
!pip install -q -r requirements-ml.txt
```

3. Prepare a CSV with `text,label` columns. The script maps `fake/real`,
   `ai/human`, `clickbait/not_clickbait` and `0/1`.
4. Fine-tune:

```bash
!python training/finetune_encoder.py \
  --data /kaggle/input/your-dataset/train.csv \
  --text-column text --label-column label \
  --model distilroberta-base \
  --output /kaggle/working/out/fake-news \
  --epochs 2 --batch-size 8
```

5. The saved model writes explicit `id2label`/`label2id` names inferred from
   your raw labels (for example `REAL`/`FAKE`, `HUMAN`/`AI`,
   `not_clickbait`/`clickbait`) instead of `LABEL_0`/`LABEL_1`. Override with
   `--label-names NEGATIVE,POSITIVE` when needed.
6. Download the output folder, or keep it on the notebook and set
   `FND_TRANSFORMER_MODEL=/kaggle/working/out/fake-news` (fake/real),
   `FND_AI_MODEL` (AI-text) or `FND_CLICKBAIT_MODEL` (clickbait) in a demo run.

`training/colab_quickstart.ipynb` has these cells ready to open in Colab.

For a tiny CPU-only experiment, use SetFit (few-shot, 8 labels per class can
work) or the built-in TF-IDF trainer (`make train DATA=path/to/data.csv`).

## Path 3: serve a local System 1 decision model

`training/systemone_server.py` wraps any Hugging Face zero-shot classifier in
the JSON contract used by `fnd/decision.py`:

```bash
pip install -r requirements-ml.txt
python training/systemone_server.py --model cross-encoder/nli-deberta-v3-xsmall
```

Then:

```bash
export FND_DECISION_PROVIDER=custom
export FND_DECISION_ENDPOINT=http://127.0.0.1:8010/v1/systemone
export FND_DECISION_MODEL=local-zero-shot
```

For local Laya or Kev weights, follow their own repositories. The app only
needs the HTTP contract (see `docs/PLATFORM.md`).

## Path 4: train a System 2 model (LoRA on free Kaggle/Colab)

Use [Unsloth](https://github.com/unslothai/unsloth) or
[TRL](https://github.com/huggingface/trl) + PEFT on a small model (0.6B-4B):

1. Build a JSONL dataset of verification dialogues with `system`, `user`,
   `assistant` turns. The assistant output must be a JSON verdict with
   citations, like the prompt in `fnd/brain/prompts.py`.
2. Fine-tune with QLoRA on Kaggle T4x2 or Colab T4.
3. Export GGUF with Unsloth/llama.cpp and load it in Ollama, or serve the
   adapter with vLLM.
4. Point `FND_BRAIN_PROVIDER=ollama` and `FND_BRAIN_MODEL=<your model>`.

Do not train on the 50-item benchmark. Keep a held-out set and report both
accuracy and calibration; a model that memorises the test items is not useful.

## Path 5: train the multilingual Real/Fake verdict encoder (v0.1)

The optional multilingual encoder for the non-English route
(`FND_MULTILINGUAL_TRANSFORMER_MODEL`) is reproducible from public data:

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

- `build_multilingual_verdict_data.py` downloads LIAR2 train/valid (Apache-2.0),
  Portuguese Fake.br/COVID19.BR (MIT) and X-Fact train/dev (MIT), maps labels to
  0 = REAL / 1 = FAKE, removes rows overlapping the frozen external benchmark or
  frozen repository sets (fingerprint + 8-word shingle guard), and writes
  33,527 train / 4,195 validation rows. Frozen LIAR2 test and X-Fact
  test/zeroshot splits are never read.
- `finetune_multilingual_verdict.py` uses length-bucketed batches, fp16 autocast,
  class-weighted loss and validation macro F1 for checkpoint selection, and
  saves explicit `REAL`/`FAKE` `id2label` names. On an RTX 4050 Laptop (6 GB)
  the full run takes about 17 minutes.
- `calibrate_multilingual_verdict.py` fits a single temperature factor on the
  validation split only (never the external benchmark or any gate set) by
  minimising NLL and writes `calibration.json` next to the model folder
  (`T = 1.555`: validation ECE 0.057 → 0.007, accuracy unchanged).
- The [model card](models/multilingual-verdict.md) records the data counts,
  validation scores, calibration, the supplementary external-benchmark runs
  and their honesty caveats (Portuguese/Hindi/Tamil are in-distribution with
  training; Bengali is the only unseen training language; calibrated scores
  are still not probabilities of truth).

## Path 6: train the claim-safe satire transformer

The bundled TF-IDF satire classifier stays the zero-dependency default, but it
misroutes 45 of 250 English claims in the frozen external set as `Satire`. The
optional DistilBERT model
adds English LIAR2 claims as non-satire hard negatives and selects its
threshold on validation data only:

```bash
python training/finetune_satire_transformer.py \
  --claims-train .cache/multilingual-verdict-data/train.csv \
  --claims-val .cache/multilingual-verdict-data/val.csv \
  --output .cache/satire-transformer
export FND_SATIRE_TRANSFORMER_MODEL=$PWD/.cache/satire-transformer
```

The script downloads the CC BY 4.0 News Headlines Dataset for Sarcasm
Detection (cache with `--headline-cache`), upsamples
`data/satire_train_extra.jsonl`, filters LIAR2 to English rows, selects a
threshold under precision/FPR floors and evaluates `benchmark/heldout.jsonl`
and `benchmark/dataset.jsonl` once after training. Details, metrics and limits:
[`models/satire-transformer.md`](models/satire-transformer.md).

## Open datasets (check each license)

| Task | Dataset | Notes |
| --- | --- | --- |
| Fake news / fact verification | [FEVER](https://fever.ai/dataset/fever.html) | Wikipedia claims with SUPPORTS/REFUTES/NEI |
| Fake news statements | [LIAR](https://huggingface.co/datasets/ucsbai/liar), [LIAR2](https://huggingface.co/datasets/chengxuphd/liar2) (Apache-2.0) | Short political statements, 6 labels; LIAR2 used by the multilingual encoder |
| Multilingual claims | [X-FACT](https://huggingface.co/datasets/utahnlp/x-fact) (MIT) | 25 languages, fact-checked claims; train/dev used, test/zeroshot kept for evaluation |
| Portuguese news | [Portuguese fact-checking](https://huggingface.co/datasets/ju-resplande/portuguese-fact-checking) (MIT) | Fake.br + COVID19.BR articles |
| Fake news articles | ISOT `Fake.csv` / `True.csv` | Common baseline; deduplicate near-duplicates |
| AI-text detection | [M4](https://github.com/mbzuai-nlp/M4) | Multi-generator, multi-domain, multilingual |
| AI-text robustness | [RAID](https://github.com/liamdugan/raid) | Large benchmark with attacks; use for eval |
| AI-image detection | [CommunityForensics](https://huggingface.co/datasets/OwensLab/CommunityForensics) | 2.7M generated images, inspect license terms |
| Clickbait | [clickbait_detection_dataset](https://huggingface.co/datasets/christinacdl/clickbait_detection_dataset) | About 38K headlines with binary labels |
| Satire / parody | Onion/HuffPost Sarcasm Headlines (CC BY 4.0) + `data/satire_train_extra.jsonl` | Add your own labelled set from known satire sites with source URLs |
| Stance / NLI | SNLI, MNLI, ANLI, FEVER NLI pairs | Check licences; useful for NLI fine-tuning |
| Evidence ranking | Claim–passage pairs from FEVER and fact-check pages | Build from your own audit logs too |

Some datasets are non-commercial (for example AVeriTeC, DeepfakeBench and
some model weights). Record the license of every dataset and checkpoint you
use. Do not claim benchmark accuracy from a model trained on benchmark items.

## Phased training plan

The full plan with model names, hardware, eval metrics and env vars is in
[`docs/MODELS.md`](../docs/MODELS.md). Short version:

1. **No GPU:** expand curated satire and multilingual rows; enable the small NLI
   model; add calibration on the benchmark.
2. **Free Kaggle/Colab T4:** fine-tune NLI stance, clickbait and a ModernBERT verdict
   model; publish a model card under `training/models/`.
3. **Single 24 GB GPU:** serve a 4B System 1 decision model and a 27B 4-bit System 2
   verifier, with a judge from a different family; test the full pipeline.
4. **Multi-GPU / newsroom data:** deception ensemble, multilingual models, video/audio
   detectors and LoRA on audit trajectories.

## Checklist before you publish a model

- [ ] Held-out split with no near-duplicates from train
- [ ] Report precision, recall and calibration, not only accuracy
- [ ] Test on non-English and Indian-context examples
- [ ] Record base model, data, license and training settings
- [ ] Never let the model decide alone: keep the human review and audit trail
