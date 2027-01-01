# Model choices, ideal combinations and training roadmap

This guide answers three questions for every layer of the detector:

1. **What runs by default** with no key, no GPU and no paid service?
2. **What is the best free/open-weight model** for that layer when you have more RAM, a GPU or a contributor's help?
3. **How do we train, fine-tune and pair models** to reach the best result without adding silent failure modes?

Model names and licences change. The names below were checked on **2026-12-20**;
license metadata for defaults and documented options was re-checked on
**2026-12-31** (local audio model on **2027-01-01**) in [`MODEL_LICENSES.md`](../MODEL_LICENSES.md) and
[`models/manifest.json`](../models/manifest.json). Always read the model card
and licence before you deploy or fine-tune a checkpoint. A model that was not
evaluated on this repository's sets is marked as an **option to test**, not as
a verified result.

**License watch-outs:** the default AI-text model
`Hello-SimpleAI/chatgpt-detector-roberta` declares no license, so use
`fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0) as the verified
permissive option; `Organika/sdxl-detector` is CC BY-NC 3.0 (evaluation only,
use `umm-maybe/AI-image-detector` CC BY 4.0 for production); and
`Sadanie/pellav2-audio-deepfake-detector` is a custom Pella Community License
(free only under $5M revenue, commercial license above), not MIT. The local
image/video-keyframe adapter, its smoke observations and limits are documented
in the [media detector model card](../training/models/local-media-detector.md).
The optional local audio adapter uses `MelodyMachine/Deepfake-audio-detection-V2`
(Apache-2.0, verified 2027-01-01; see the
[audio detector model card](../training/models/local-audio-detector.md)).

> **Rules for every model choice**
> - Local and open-weight models are the default. Hosted APIs are optional and BYOK.
> - A model score is a signal, not truth. Keep the stage trail, evidence links,
>   method name and audit record for every verdict.
> - Satire, AI-text and clickbait stay separate labels. They never force Real/Fake.
> - Never train or tune on `benchmark/heldout.jsonl` or the 50-item benchmark.
> - Report precision, recall, calibration and the set name. Do not quote one
>   accuracy number as a general claim.

## 1. At a glance: default vs ideal

| Layer | Shipped default (free, CPU) | Best free CPU upgrade | Ideal with GPU / resources | Config |
| --- | --- | --- | --- | --- |
| Real/Fake text verdict | `hamzab/roberta-fake-news-classification` | Enable local NLI stance + claim search; keep RoBERTa | Fine-tuned `answerdotai/ModernBERT-base` or `microsoft/deberta-v3-base`, or ensemble with `Daxlia/Verite` / `roe-ai/difraud-deception-ensemble` | `FND_TRANSFORMER_MODEL` |
| TF-IDF fallback | Local TF-IDF trained on 6k rows | Retrain on more deduplicated data | Replace with the encoder once it is available | `train.py`, model files |
| Evidence stance (NLI) | `cross-encoder/nli-deberta-v3-xsmall` when `[ml]` is installed (lazy load), heuristic rules otherwise | Same model; enable `[ml]` and keep `FND_ENABLE_NLI=true` (default) | English: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`; multilingual: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`; test `dleemiller/finecat-nli-ultra-l` or `Horizon-Labs/hallucination-guard-base` | `FND_ENABLE_NLI`, `FND_NLI_MODEL`, `FND_MULTILINGUAL_NLI_MODEL` |
| Claim evidence retrieval | Keyless `ddgs` search + local ClaimReview index | Add local ClaimReview index | Add multilingual embeddings (`BAAI/bge-m3` or `ibm-granite/granite-embedding-278m-multilingual`) and a cross-encoder reranker (`BAAI/bge-reranker-v2-m3`) | retrieval modules (roadmap) |
| Satire / parody gate | Trained TF-IDF logistic regression (`models/satire_model.json.gz`) + generic cues | Optional claim-safe DistilBERT satire transformer (`training/models/satire-transformer.md`, `FND_SATIRE_TRANSFORMER_MODEL`; claim hard negatives, weights not bundled) | Fine-tune `microsoft/mdeberta-v3-base` or `FacebookAI/xlm-roberta-base` on multilingual satire; pair with CRED-1 satire domains | `FND_SATIRE_MODEL_PATH`, `FND_SATIRE_TRANSFORMER_MODEL`, `FND_ENABLE_SATIRE_CLASSIFIER` |
| Clickbait style signal | Offline heuristic | `ENTUM-AI/distilbert-clickbait-classifier` (Apache-2.0) | Fine-tune `distilbert-base-uncased` or `mDeBERTa-v3-base` on clickbait data | `FND_CLICKBAIT_MODEL` |
| AI-text check | `Hello-SimpleAI/chatgpt-detector-roberta` (license unverified) + heuristic | `fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0) + span coverage | Ensemble `fakespot-ai` (Apache-2.0), `yaful/MAGE`, and a local perplexity detector (Binoculars/GLTR on the System 2 model); evaluate on M4/RAID/EditLens | `FND_AI_MODEL` |
| System 1 typed decisions | Local heuristic + satire model | `cross-encoder/nli-deberta-v3-xsmall` zero-shot via `training/systemone_server.py` | `perplexity-ai/pplx-decider-v1.3` (27B, Apache-2.0), `baselabs/mammoth-1` (27B, MIT base), or `minimodels-ai/decision-hard-candy-gold` (31B Gemma 4, Apache-2.0, self-host) | `FND_DECISION_PROVIDER`, `FND_DECISION_ENDPOINT`, `FND_DECISION_MODEL` |
| System 1 small GPU / edge | Heuristic | `perplexity-ai/pplx-decider-v1.3` Flash (4B, Apache-2.0), `baselabs/elephant-1` (9B), Laya (421M, Apache-2.0) | `mammoth-1` / `Decider v1.3` / `Decision Hard` if accuracy matters more than latency | same HTTP contract |
| System 2 verifier LLM | Local Ollama `qwen3` (off by default) | `qwen3:8b` or a smaller local model when GPU/RAM is limited | `Qwen/Qwen3.8-27B` (Apache-2.0, 1 GPU), `openai/gpt-oss-120b` (Apache-2.0, 80 GB), or `deepseek-ai/DeepSeek-V4.1-Flash` (MIT) / `moonshotai/Kimi-K3.1-Pro` (own licence) | `FND_BRAIN_PROVIDER`, `FND_BRAIN_MODEL`, `FND_ENABLE_AGENT=true` |
| Auxiliary / judge model | Reuses main target | Second small local model | A **different model family** from the main answerer (for example Qwen answers, DeepSeek or Gemma judges) | `FND_AUX_PROVIDER`, `FND_AUX_MODEL` |
| Image AI detector | None (hashes, metadata, C2PA only) | `Organika/sdxl-detector` (CC BY-NC 3.0, evaluation only) or `umm-maybe/AI-image-detector` (CC BY 4.0, permissive), both HF image-classification pipelines | `OwensLab/commfor-model-384` (MIT, custom loader), `inclusionAI/DefakerOne2` (2B, image + video + tamper/localisation, self-hosted behind the media contract) | `FND_MEDIA_IMAGE_MODEL` or `FND_MEDIA_DETECTOR_ENDPOINT` |
| Video deepfake | None | Keyframe sampler + image detector | `DefakerOne2` or an open keyframe model behind the detector contract | `FND_MEDIA_DETECTOR_ENDPOINT` |
| Audio deepfake | None | Local `MelodyMachine/Deepfake-audio-detection-V2` (Wav2Vec2, Apache-2.0, ~95M params / 378 MB, needs FFmpeg + `requirements-ml.txt`; 4 s windows, first 120 s max), or `Sadanie/pellav2-audio-deepfake-detector` (custom Pella Community License: free under $5M revenue, otherwise commercial license; strongest open-weights result in the Dec 2026 Podonos benchmark) | `AASIST4` (W2V-BERT 2.0 back-end, check licence) or `pellav2`, behind the detector contract | `FND_MEDIA_AUDIO_MODEL` or `FND_MEDIA_DETECTOR_ENDPOINT` |

Notes on the table:

- System 1 names such as Jev (1.16), Gemini Decision 2, Bison 1, Span-02 and
  Liquid d1.3-ultra are hosted or closed. Use them only as optional BYOK via
  the HTTP contract. The repo does not ship their weights.
- `DefakerOne2`, `diffraud-deception-ensemble` and `Decision Hard` need a GPU
  and more setup. They are roadmap targets, not bundled defaults.
- The names in this table are current at the date above; verify the exact model
  id, licence and input format on Hugging Face before switching.
- **Local audio adapter limits and hardware:** CPU inference is usable for
  occasional short clips and a GPU speeds up long clips; loading PyTorch and the
  378 MB model needs roughly 0.5–2 GB of process memory (measure on your host).
  FFmpeg decodes at most the first 120 s to 16 kHz mono PCM; up to 30 windows of
  4 s with a 2 s hop are scored and the peak window score is reported. There is
  no project accuracy, calibration or robustness benchmark, and the score is an
  uncalibrated screen, not proof. Details: [audio detector model card](../training/models/local-audio-detector.md).
- **NLI stance and reranking (default when `[ml]` is installed):** the gatekeeper
  scores each evidence passage as the NLI premise and the claim as the hypothesis
  (`cross-encoder/nli-deberta-v3-xsmall` for English). Label names are read from
  `config.id2label`, so models with different label orders (for example
  `mDeBERTa-v3-base-mnli-xnli`) work. Evidence is sorted by stance confidence before
  the top-5 cap. With `torch`/`transformers` missing or the model unavailable, the
  gatekeeper status reports `heuristic` and the rule-based stance is used.
- **Language routing:** `fnd/language.py` uses a dependency-free Unicode script
  heuristic plus compact stopword profiles for 16 Latin-script languages. The
  result is stored in the trail and `decision.language` (`script`, `language`,
  `route`, `confidence`, `method`). Non-English input skips English-only stages
  (RoBERTa/TF-IDF, satire, AI-text, clickbait, English claim extractor) and takes
  the multilingual route when `FND_ENABLE_MULTILINGUAL=true` (the default):
  multilingual NLI stance (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, MIT),
  original-language claim search and an optional local multilingual verdict
  encoder (`FND_MULTILINGUAL_TRANSFORMER_MODEL`). When the route finds neither
  evidence nor a configured verdict encoder, the pipeline abstains with
  `Unknown` and an explicit reason. The stopword profile is a routing heuristic,
  not a statistical language ID; very short Latin text keeps the default English
  path with `language="und"` and low confidence.
- **Multilingual verdict encoder (optional, v0.1):** `google-bert/bert-base-multilingual-cased`
  fine-tuned for binary `REAL`/`FAKE` on LIAR2 plus Portuguese Fake.br/COVID19.BR
  and X-Fact train/dev rows (33,527 train / 4,195 validation rows; frozen test
  splits and benchmark-overlapping rows removed). Weights are not bundled in git:
  the repository ships the data builder (`training/build_multilingual_verdict_data.py`),
  the fine-tune script (`training/finetune_multilingual_verdict.py`), the
  [model card](../training/models/multilingual-verdict.md) and the evaluation run
  in `benchmark/external/results/`. Point
  `FND_MULTILINGUAL_TRANSFORMER_MODEL` at the downloaded/local model folder.
  The external benchmark numbers are in
  [`benchmark/external/README.md`](../benchmark/external/README.md); Portuguese,
  Hindi and Tamil are in-distribution with training and Bengali is the only
  unseen training language, so read the caveats before quoting them. A
  temperature factor fitted on validation data (`training/calibrate_multilingual_verdict.py`,
  `calibration.json`, `T = 1.555`) is applied automatically for local model
  folders, and `FND_MULTILINGUAL_TRANSFORMER_ENGLISH=true` opts English into the
  encoder (off by default; tuned for claim-style text). Translated search
  queries and broader language coverage remain open in #40.
- **Claim-safe satire transformer (optional, v0.1):** a two-class DistilBERT
  model (`training/models/satire-transformer.md`) trained with English LIAR2
  claims as non-satire hard negatives so short claims are not misrouted to
  `Satire`. Validation-selected threshold 0.34; held-out domain test catches
  12/12 satire with 1 false positive (bundled TF-IDF: 11/12, 0 false positives);
  on 250 frozen English claims the full gate raises 0 false `Satire` labels vs
  45 for TF-IDF. English only, weights not bundled, never a Real/Fake truth
  verdict.

## 2. Recommended complete combinations

Pick one row. Start with the first row, then move down only when you have the
hardware and a held-out evaluation to prove the change helps.

### A. Free, CPU-only, offline-safe (shipped default)

| Role | Model / setting |
| --- | --- |
| Gatekeeper | Heuristic System 1 + trained satire classifier |
| Claims | `fnd/claims.py` |
| Evidence | Local ClaimReview index (`FND_FACTCHECK_INDEX`) + optional keyless search |
| Stance | Heuristic (or small NLI if RAM allows) |
| Verdict | `hamzab/roberta-fake-news-classification` |
| Fallback | TF-IDF (`model.pkl` + `vector.pkl`) |
| Separate signals | `Hello-SimpleAI/chatgpt-detector-roberta`, clickbait heuristic, CRED-1, C2PA |
| System 2 | Off (enable local Ollama only when needed) |

Memory guide: about 1.5–2 GB RAM for both RoBERTa models, more during the
first load. One Gunicorn worker. No key. No outbound call when
`FND_OFFLINE=true` and the model cache is present.

### B. Free, CPU, stronger evidence (still no key)

Add to A:

- `FND_ENABLE_NLI=true` and `FND_NLI_MODEL=cross-encoder/nli-deberta-v3-xsmall`
- `FND_FACTCHECK_INDEX=./data/factcheck.db`
- `FND_CLICKBAIT_MODEL=ENTUM-AI/distilbert-clickbait-classifier`
- `FND_BRAIN_PROVIDER=ollama`, `FND_BRAIN_MODEL=qwen3:8b` (or a smaller local
  model on 8–16 GB RAM), `FND_ENABLE_AGENT=true`

Pairing: NLI handles evidence stance; the LLM is only a second opinion for
uncertain or conflicting results. Keep `FND_AUX_MODEL` on a different small
model if you use side tasks.

### C. One consumer GPU (12–24 GB), best open-weight quality per cost

| Role | Model |
| --- | --- |
| Verdict | Fine-tuned `answerdotai/ModernBERT-base` or strong public option such as `Daxlia/Verite` (test on your held-out set) |
| Stance | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` |
| Satire | Current TF-IDF model until a fine-tuned mDeBERTa satire model beats it on held-out F1 with zero new false positives |
| System 1 | `perplexity-ai/pplx-decider-v1.3` Flash (4B) served with vLLM/Ollama-style endpoint (or elephant-1 9B if VRAM allows) |
| System 2 | `Qwen/Qwen3.8-27B` in 4-bit (or `qwen3:8b` if 12 GB) |
| Judge / auxiliary | A different family, for example `google/gemma-4-31b` 4-bit or `deepseek-ai/DeepSeek-V4.1-Flash` via BYOK |
| AI-text | Keep `Hello-SimpleAI/chatgpt-detector-roberta`; add `fakespot-ai/roberta-base-ai-text-detection-v1` as a second vote |
| Media | `Organika/sdxl-detector` for evaluation images/video keyframes (non-commercial; `umm-maybe/AI-image-detector` is CC BY 4.0 for production), `MelodyMachine/Deepfake-audio-detection-V2` (Apache-2.0) for local audio, `Sadanie/pellav2-audio-deepfake-detector` (Pella Community License, check revenue terms) as a stronger audio option |

Pairing: System 1 returns typed choices with probabilities; System 2 receives
those choices, the evidence and the claim list, and must return JSON with
citations. Do not let System 2 overwrite a clear debunk from a trusted source.

### D. Newsroom / multi-GPU, highest quality

| Role | Model |
| --- | --- |
| Verdict | Fine-tuned ModernBERT/DeBERTa ensemble or `roe-ai/difraud-deception-ensemble`; always combine with evidence and NLI |
| Stance | `dleemiller/finecat-nli-ultra-l` or `AbsoluteZero-nli-2b` for English; `mDeBERTa-v3-base-mnli-xnli` for Indian languages |
| System 1 | `baselabs/mammoth-1` (27B) or `minimodels-ai/decision-hard-candy-gold` (31B) or `pplx-decider-v1.3` (27B) |
| System 2 | `openai/gpt-oss-120b` (Apache-2.0) or `DeepSeek-V4.1-Flash` (MIT) or `Kimi-K3.1-Pro`; use one family for answer and another for judge |
| AI-text | `fakespot-ai` Apollo detector + `yaful/MAGE` + perplexity check from the local LLM |
| Media | `DefakerOne2` (image/video/tamper), `AASIST4` or `pellav2` (audio), plus C2PA and hashes |
| Retrieval | `BAAI/bge-m3` or `granite-embedding-278m-multilingual` + `BAI/bge-reranker-v2-m3` or NLI reranker |

Pairing: add a calibrated judge from a second family. Use temperature scaling
on a validation set. Keep a frozen held-out set across all changes.

### E. Optional hosted BYOK (never required)

Use only if you have a key and accept data leaving your server:

- System 2: Gemini Flash, Claude Sonnet, OpenAI mini, DeepSeek, Groq Llama
  (all through the brain provider profiles in `docs/BRAIN.md`).
- System 1: hosted Jev or any typed-choice endpoint through the HTTP contract.
- Do not send private newsroom text to free tiers that train on prompts.

## 3. How models are paired (and how not to pair them)

| Stage | Good pairing | Bad pairing / failure to avoid |
| --- | --- | --- |
| Retrieval + stance | Search top claims → rerank with NLI → debunk rules from fact-checkers | Sending raw search snippets straight to an LLM and trusting its "real" answer |
| System 1 + satire | Generic cues + trained classifier + CRED-1 satire domains | Using a Real/Fake classifier first; it will label parody as Fake |
| RoBERTa + evidence | Evidence debunk or trusted confirmation first; RoBERTa only for the wording signal | RoBERTa alone; it is 100% confident on many hoaxes in the benchmark |
| System 1 + System 2 | Typed choices from System 1 become context for System 2; System 2 must cite | Same model for System 1 and System 2; errors correlate |
| Generator + judge | Answer model A, judge model B from another family | Reusing the same model and prompt; it agrees with itself |
| AI-text + verdict | Report AI-text and clickbait beside the verdict | Letting AI-text change Real/Fake; polished human text and edited AI text both fool it |
| Verdict + calibration | Fit temperature/isotonic on validation, report ECE on held-out | Showing raw sigmoid or fixed 100% confidence as a probability |
| Media + provenance | Hashes/C2PA/metadata + detector contract with regions/timestamps | Treating "no C2PA manifest" as proof of manipulation |
| Multilingual | Detect script/Latin-script language → skip English-only stages → multilingual NLI + original-language claim search + optional v0.1 multilingual verdict encoder (`training/models/multilingual-verdict.md`); abstain when no route answers | English regex cues on Hindi/Tamil/Bengali text; translated search queries; uncalibrated encoder confidence |

## 4. Training and fine-tuning roadmap

The goal is not "train a bigger model". It is to improve one measured failure
mode at a time, keep the free default working, and publish a model card with
the data, licence, seed and held-out score.

### Phase 0 — shipped now (no GPU, no key)

- [x] Satire TF-IDF logistic regression, pure-Python runtime
  (`models/satire_model.json.gz`). Data: Onion/HuffPost headlines (CC BY 4.0) +
  285 curated Indian-English examples (`data/satire_train_extra.jsonl`).
  Held-out: 0.958 accuracy, 1.000 precision, 0.917 recall, 0.957 F1, 0 false
  positives.
- [x] TF-IDF fallback trained on 6,000 public rows (`train.py`).
- [x] Heuristic System 1, NLI hook, brain runtime with local providers and
  fallback chain.
- [x] Encoder fine-tuning script (`training/finetune_encoder.py`), System 1
  reference server (`training/systemone_server.py`), free GPU/dataset guide
  (`docs/FREE_MODELS.md`) and Colab/Kaggle notebook.

### Phase 1 — CPU / free Kaggle T4 (any contributor can do this)

| Task | Base model | Data | Eval | Plug-in | Effort |
| --- | --- | --- | --- | --- | --- |
| Expand satire set | TF-IDF first, then `mDeberta-v3-base` | Collect satirical and serious Indian-language/news headlines with source URLs; keep a frozen held-out set | Precision floor ≥0.90, recall, F1, false positives on real news | `FND_SATIRE_MODEL_PATH` / `fnd/satire.py` | Days |
| NLI stance default | `cross-encoder/nli-deberta-v3-xsmall` or `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | FEVER, ANLI, SNLI/MNLI, fact-check claim-evidence pairs | Macro F1; debunk recall; latency on CPU | `FND_NLI_MODEL`, `FND_ENABLE_NLI=true` | Days |
| Claim extraction | Small token classifier or SetFit | ClaimBuster/CheckThat!/claim-evidence pairs | Claim precision/recall, check-worthiness AUC | `fnd/claims.py` | Days–1 week |
| Clickbait classifier | `distilbert-base-uncased` / `mDeBERTa-v3-base` | Clickbait headline dataset + your own labelled set | F1 on held-out headlines, multilingual check | `FND_CLICKBAIT_MODEL` | 1–2 days |
| Reranker | `BAAI/bge-reranker-base` or small cross-encoder | Query–passage pairs from benchmark logs | Recall@k, MRR, stance accuracy | new retrieval step | 1 week |
| Calibration | Temperature scaling / isotonic | Validation predictions from the benchmark | ECE, reliability diagram, Brier | verdict layer | Days |

### Phase 2 — single GPU (Colab/Kaggle T4, 1×A100 rental or local 24 GB)

| Task | Base model | Data | Eval | Plug-in | Effort |
| --- | --- | --- | --- | --- | --- |
| Real/Fake encoder | `answerdotai/ModernBERT-base`, `microsoft/deberta-v3-base`, `distilroberta-base` | FEVER + LIAR + ISOT + Indian news + your labelled data; deduplicate near-duplicates | Fresh held-out news, style-shift test, calibration, per-class precision | `FND_TRANSFORMER_MODEL=/path/to/model` | 4–12 GPU hours |
| Multilingual verdict/stance | v0.1 shipped: `google-bert/bert-base-multilingual-cased` (`training/models/multilingual-verdict.md`); next: `microsoft/mdeberta-v3-base`, `xlm-roberta-base` | LIAR2 + Portuguese Fake.br/COVID19.BR + X-Fact train/dev (see model card); add new languages and independent publishers | Per-language F1 and false-positive rate on unseen datasets | `FND_MULTILINGUAL_TRANSFORMER_MODEL`, `FND_NLI_MODEL` | Days |
| AI-text detector | `roberta-large` / `fakespot-ai/roberta-base-ai-text-detection-v1` fine-tune | M4, RAID, EditLens; keep OOD models out of train | F1 on unseen generators, calibration, false positives on human news | `FND_AI_MODEL=/path/to/model` | 8–24 GPU hours |
| System 1 decision model | Fine-tune a small LLM/encoder with typed output, or serve GTE/DeBERTa zero-shot | Content-type, stance, check-worthiness labels | Macro F1, invalid-output rate, latency | HTTP contract + `FND_DECISION_ENDPOINT` | 1–2 weeks |
| Image detector | `Organika/sdxl-detector` fine-tune, or a CommunityForensics-trained model exported as an image-classification pipeline | CommunityForensics + your news images | AUC on unseen generators, false positives on real photos | `FND_MEDIA_IMAGE_MODEL` | 1–2 weeks |
| Audio detector | `MelodyMachine/Deepfake-audio-detection-V2` fine-tune, or `Sadanie/pellav2-audio-deepfake-detector` / AASIST4 wrapper | ASVspoof-style data; evaluate on your recordings | EER, false positives | `FND_MEDIA_AUDIO_MODEL` or detector contract | 1 week |
| System 2 LoRA | Qwen3.8-27B / Qwen3-8B / Gemma 4 31B with Unsloth or TRL | Verified claim → evidence → JSON verdict with citations | Citation faithfulness, JSON validity, calibration, cost | `FND_BRAIN_PROVIDER=ollama` / vLLM | 1–3 weeks |

### Phase 3 — multi-GPU / production research

| Task | Model | Data / method | Eval | Pairing |
| --- | --- | --- | --- | --- |
| Deception ensemble | ModernBERT + RoBERTa-large + Qwen3.5-9B + decision model | DIFrauD, FEVER, LIAR, multilingual news, real-world newsroom labels | Cross-domain F1, calibration, abstention rate | Combine with NLI and evidence; never alone |
| Judge model | Model from a different family than the answerer | Preference and citation-correctness pairs from audit records | Agreement, calibration, cost | `FND_AUX_MODEL` |
| Video deepfake | `DefakerOne2` or keyframe ensemble | GenVidBench/CommunityForensics video, time segments | Video AUC, timestamp localisation | Media contract |
| Retrieval stack | `bge-m3` embeddings + `bge-reranker-v2-m3` or NLI reranker | Claim–evidence pairs; ClaimReview feed | Recall@k, evidence sufficiency | Web check + NLI |
| Multilingual suite | mDeBERTa + Qwen3.8 / DeepSeek V4.1 | Hindi, Marathi, Tamil, Bengali,Telugu, Spanish | Per-language metrics | Language detection routing |

### Pairing recipes for training

1. **Data first, then model size.** Add 500 clean labelled rows before raising
   parameters. Remove near-duplicates across train/validation/test.
2. **Freeze the test set.** `benchmark/heldout.jsonl` and the 50-item
   benchmark are checks only. Use a separate dev/validation split for every
   threshold or hyperparameter choice (the satire trainer already does this).
3. **Join layers, not labels.** A fine-tuned verdict encoder is paired with
   NLI evidence and factor-check lookups. An LLM is paired with tools and a
   second-family judge. A satire model is paired with generic cues and domain
   reputation.
4. **Keep a fallback.** Every new model must fail closed to the heuristic or
   next stage. Tests run with fakes; no test may call a model or the network.
5. **Calibrate before showing a percentage.** Fit calibration on validation
   and report ECE/Brier on held-out data. The app labels confidence as a
   score, not tested accuracy.
6. **Model card for each checkpoint.** Store under `training/models/`: base
   model, data, licence, seed, hyperparameters, validation and held-out
   scores, known failure cases and author.

### Suggested execution order for this project (including ourselves)

1. **Now (no GPU):** keep the shipped defaults, add more curated satire and
   multilingual training rows, run NLI on CPU for validation, and publish
   calibration on the benchmark.
2. **When a free T4 is available:** fine-tune NLI stance and a ModernBERT
   verdict model; measure on a fresh held-out set; publish model cards.
3. **When a 24 GB GPU is available:** serve a 4B System 1 decision model and
   a 27B 4-bit System 2 verifier; pair them with a different-family judge;
   evaluate the full pipeline, not just the model.
4. **When multi-GPU / newsroom data is available:** train the deception
   ensemble, multilingual models, video/audio detectors and a LoRA verifier on
   real audit trajectories.
5. **Never:** train on the benchmark or held-out items, remove the free
   fallback, or let a single model decide without evidence and a trail.

## 5. Minimum checks before you switch a model

- [ ] Same held-out set, same threshold policy; no leakage.
- [ ] Precision and recall reported separately; a false "Fake" on real news
      and a false "Satire" on real news are both counted.
- [ ] Calibration (ECE / reliability) reported if the UI shows confidence.
- [ ] Latency and RAM measured on the target CPU/GPU.
- [ ] Licence checked for commercial use.
- [ ] Fallback works when the model file is missing or the endpoint is down.
- [ ] `pytest` and `ruff check .` pass; no key or network is used in tests.
- [ ] README, `docs/MODELS.md`, `.env.example` and model card updated.

## 6. Related documents

- [Model card template](../training/models/TEMPLATE.md) for documenting a trained model and its evaluation.

- [`FREE_MODELS.md`](FREE_MODELS.md): free APIs, GPU notebooks, datasets.
- [`../training/README.md`](../training/README.md): runnable training recipes.
- [`PLATFORM.md`](PLATFORM.md): providers, NLI, media and System 1 contracts.
- [`BRAIN.md`](BRAIN.md): local and hosted System 2 providers.
- [`REVIEW.md`](REVIEW.md): gaps, priorities and newsroom readiness.
- [`../benchmark/REPORT.md`](../benchmark/REPORT.md) and
  [`../benchmark/SATIRE.md`](../benchmark/SATIRE.md): measured results.
