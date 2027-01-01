# Free and open-source models, GPUs and datasets for this project

This page lists ways to test, fine-tune and run models with **no paid
subscription and no own GPU**. Limits change often. The details below were
checked in December 2026; confirm them on the vendor page before you depend
on them.

**Rule of the project:** local open-weight models are the default. Hosted
services are optional bring-your-own-key paths. Free hosted tiers are useful
for testing the brain, but they can train on your prompts and change limits
without notice.

For the full role-by-role list of default, free upgrade and ideal models, plus
pairings and the training roadmap, see [`MODELS.md`](MODELS.md). For the
verified license status, commercial-use notes and permissive alternatives to
the defaults, see [`MODEL_LICENSES.md`](../MODEL_LICENSES.md) and
[`models/manifest.json`](../models/manifest.json).

## 1. Run an LLM for testing (no card, no GPU)

| Service | Free allowance | How to use it here | Caveats |
| --- | --- | --- | --- |
| **Google AI Studio / Gemini API** | Recurring free tier for several Flash, Lite and Gemma models; limits are shown in AI Studio | `FND_BRAIN_PROVIDER=gemini`, `GEMINI_API_KEY=...` | Free-tier prompts are used to improve Google products; paid-only models exist |
| **Groq** | Free plan with daily request/token limits on open-weight models; no card | `FND_BRAIN_PROVIDER=groq`, `GROQ_API_KEY=...` | Limits per organisation; some trackers reported a cut in Dec 2026, so check the console |
| **OpenRouter `:free` models** | 20 requests/min; 50 requests/day below $10 lifetime credit, 1,000/day after | `FND_BRAIN_PROVIDER=openrouter`, `OPENROUTER_API_KEY=...`, `FND_BRAIN_MODEL=<model>:free` | Free model list changes; free routes may train on data |
| **Cloudflare Workers AI** | 10,000 neurons/day free, resets daily | `FND_BRAIN_PROVIDER=custom`, `FND_BRAIN_BASE_URL=<your OpenAI-compatible URL>`, `FND_BRAIN_API_KEY=<token>` | Needs a Cloudflare account; some models need the paid plan |
| **Ollama on CPU** | Unlimited, offline | `ollama pull qwen3:0.6b` or `gemma3:270m`, then `FND_BRAIN_PROVIDER=ollama` | Small models are slow and weak on long context; keep prompts short |
| **Laya / Kev local weights** | Apache-2.0, free | Run their server and set `FND_DECISION_ENDPOINT` | Large downloads; check RAM/VRAM; they are System 1 decision models |

**No longer free (checked Dec 2026):**

- **GitHub Models** was retired on 30 July 2026.
- **Mistral free API keys** now need pay-as-you-go billing enabled.
- **Together AI** has no free tier; you must buy credits.
- **Hugging Face Inference Providers** give free accounts no monthly credits.
- **Cerebras** free trial needs a card and lasts 30 days.
- **SageMaker Studio Lab** is closed to new customers.

Always prefer a local model for private text. Free hosted tiers are fine for
checking that the brain, tools and fallback chain work.

## 2. Free GPU compute for fine-tuning

| Platform | Free allowance (Dec 2026) | Good for | Caveats |
| --- | --- | --- | --- |
| **Kaggle Notebooks** | About 30 GPU hours/week, T4 x2 (16 GB each), 12 h sessions | Best recurring free option: encoder fine-tuning, small LoRA | Phone verification required; P100 was retired in Sept 2026 |
| **Google Colab (free)** | T4 16 GB when a GPU is available, up to about 12 h | Quick experiments and demos | Limits are unpublished and change; do not plan a deadline around it |
| **HF ZeroGPU Spaces** | 5 GPU minutes/day for free accounts | Short demos | Not for training runs |
| **Modal Starter** | $30 compute credit each month | Burst training | Card required |
| **Lightning AI Free** | 1 CPU Studio, 24/7 with 4 h restart | Editing code and small CPU jobs | No free GPU credits on the Free plan |
| **GitHub Actions** | CPU only, free on public repos | Tests, lint and small CPU jobs | No GPU runner |

## 3. Open-source training tools

- **[Unsloth](https://github.com/unslothai/unsloth)** (Apache-2.0): faster
  LoRA/QLoRA with less VRAM; free Colab and Kaggle notebooks.
- **[PEFT](https://github.com/huggingface/peft)** and
  **[TRL](https://github.com/huggingface/trl)**: LoRA/QLoRA, SFT, DPO, GRPO.
- **[Axolotl](https://docs.axolotl.ai/)**: one YAML for the whole pipeline;
  good when you get more GPUs.
- **[LLaMA-Factory](https://github.com/hiyouga/LlamaFactory)**: zero-code CLI
  and web UI for LoRA/QLoRA fine-tuning.
- **[SetFit](https://github.com/huggingface/setfit)** (Apache-2.0): few-shot
  sentence-transformer training; works on CPU with a small labelled set.
- **`transformers` + `torch`**: fine-tune a small encoder with
  `training/finetune_encoder.py` in this repo.

## 4. Datasets and model checkpoints

| Need | Free open resource | License note |
| --- | --- | --- |
| Fact verification | [FEVER](https://fever.ai/dataset/fever.html) | CC BY-SA 3.0 |
| Political claims | [LIAR](https://huggingface.co/datasets/ucsbai/liar) | Research use; check terms |
| Fake/real news articles | ISOT `Fake.csv` / `True.csv` | Widely used; deduplicate near-duplicates |
| AI-generated text | [M4](https://github.com/mbzuai-nlp/M4), [RAID](https://github.com/liamdugan/raid) | Use RAID for robustness evaluation |
| AI-generated images | [CommunityForensics](https://huggingface.co/datasets/OwensLab/CommunityForensics) | Check dataset card before commercial use |
| Audio deepfake | `MelodyMachine/Deepfake-audio-detection-V2` (Apache-2.0, Wav2Vec2, ~95M params / 378 MB, local pipeline via `FND_MEDIA_AUDIO_MODEL`); `Sadanie/pellav2-audio-deepfake-detector` (custom Pella Community License: free under $5M/year company revenue, commercial license above, gated access) — top open-weights result in the Dec 2026 Podonos benchmark; `AASIST4` (check licence); old `AASIST` (MIT) weights trained on ASVspoof2019 | A weak signal, not proof; the local model has no project benchmark |
| Video / image forensics | `inclusionAI/DefakerOne2` (2B, image + video + tamper localisation; check licence) | Needs GPU; use behind the media detector contract |
| AI text classifier | `Hello-SimpleAI/chatgpt-detector-roberta` (license unverified), `fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0, verified permissive option), `yaful/MAGE`, `sloptotal/multilingual-fast-ai-detector` (MIT) | Check model card; verify terms before commercial use |
| Image AI detector | `Organika/sdxl-detector` (CC BY-NC 3.0, evaluation only), `umm-maybe/AI-image-detector` (CC BY 4.0, permissive), `wiltodelta/ai-image-detector` (Apache-2.0); `OwensLab/commfor-model-384` (MIT) needs its own loader | Check each model card; `Organika` is non-commercial |
| Clickbait | `ENTUM-AI/distilbert-clickbait-classifier` (Apache-2.0) plus datasets | Headline-only signal |
| Evidence stance (NLI) | `cross-encoder/nli-deberta-v3-xsmall` (Apache-2.0), `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT), `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (MIT) | Test newer options such as `dleemiller/finecat-nli-ultra-l` and `Horizon-Labs/hallucination-guard-base` on your data |
| System 1 decisions | Laya (421M, Apache-2.0), Kev (Apache-2.0), `pplx-decider-v1.3` Flash (4B, Apache-2.0), `baselabs/elephant-1` (9B), `baselabs/mammoth-1` (27B), `minimodels-ai/decision-hard-candy-gold` (31B Gemma 4, Apache-2.0) | Use the HTTP contract in `docs/PLATFORM.md`; check RAM/VRAM |
| System 2 LLM | `Qwen/Qwen3.8-27B` (Apache-2.0), `openai/gpt-oss-120b` (Apache-2.0), `deepseek-ai/DeepSeek-V4.1-Flash` (MIT), `google/gemma-4-31b` (Apache-2.0), `zai-org/GLM-5.3-Flash` (MIT) | Newer listings checked Dec 2026; verify exact id/licence before use |
| Domain reputation | [CRED-1](https://github.com/aloth/cred-1) (CC BY 4.0), [Iffy.news Index](https://iffy.news/index) | Negative-signal list; not listed means unknown |
| ClaimReview fact-checks | [Data Commons feed](https://datacommons.org/factcheck/download) (license unverified; third-party publisher terms) | Large (~200 MB); build a local index with `scripts/build_factcheck_db.py`; review terms before redistribution |

Avoid non-commercial checkpoints and datasets unless your use is research.
AVeriTeC, DeepfakeBench and some Bespoke weights are non-commercial.

## 5. Plug a free model into this app

| Goal | Environment variables |
| --- | --- |
| Test the System 2 brain | `FND_BRAIN_PROVIDER=gemini` + `GEMINI_API_KEY` (or groq/openrouter) |
| Use local CPU LLM | `ollama pull qwen3:0.6b` + `FND_BRAIN_PROVIDER=ollama` + `FND_BRAIN_MODEL=qwen3:0.6b` |
| Use local GPU System 2 | `ollama pull qwen3:8b` or serve `Qwen/Qwen3.8-27B` with vLLM; set `FND_BRAIN_PROVIDER=vllm`/`ollama` + `FND_BRAIN_MODEL` |
| Turn on System 2 in the app | `FND_ENABLE_AGENT=true` |
| Fine-tuned real/fake encoder | `FND_TRANSFORMER_MODEL=/path/to/saved-model` |
| Fine-tuned AI-text classifier | `FND_AI_MODEL=/path/to/saved-model` |
| Clickbait classifier | `FND_CLICKBAIT_MODEL=ENTUM-AI/distilbert-clickbait-classifier` |
| Local NLI stance | `FND_ENABLE_NLI=true`, `FND_NLI_MODEL=MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` |
| Local System 1 server | `python training/systemone_server.py` then `FND_DECISION_PROVIDER=custom`, `FND_DECISION_ENDPOINT=http://127.0.0.1:8010/v1/systemone`; for a larger model use the HTTP contract |
| Local image AI detector | `FND_MEDIA_IMAGE_MODEL=umm-maybe/AI-image-detector` (CC BY 4.0; `Organika/sdxl-detector` is CC BY-NC 3.0 evaluation-only) |
| Local audio deepfake detector | `FND_MEDIA_AUDIO_MODEL=MelodyMachine/Deepfake-audio-detection-V2` (Apache-2.0; needs FFmpeg and `requirements-ml.txt`) |
| Reverse-image lookup | Self-host a hash index (for example SQLite + dHash) and set `FND_MEDIA_REVERSE_LOOKUP_ENDPOINT`; see [`REVERSE_IMAGE.md`](REVERSE_IMAGE.md) |
| Local ClaimReview index | `python scripts/build_factcheck_db.py --download --db data/factcheck.db`, then `FND_FACTCHECK_INDEX=./data/factcheck.db` |

Recommended combinations (free CPU, one consumer GPU, multi-GPU) and the
pairing rules are in [`MODELS.md`](MODELS.md#2-recommended-complete-combinations).

## 6. Keep tests free

The test suite never calls a real model or API. It uses fake HTTP responses and
injected classifiers, so `make test` works on any laptop with no keys. When you
add a provider, add a fake-response test like the ones in `tests/test_brain.py`.
