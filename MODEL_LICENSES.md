# Model and dataset licenses

The project code is MIT licensed (see [LICENSE](LICENSE)). Models and datasets
have their own terms. This page summarizes the inventory checked on
**2026-12-31** (local audio model re-checked **2027-01-01**); the machine-readable source of truth is
[`models/manifest.json`](models/manifest.json), and a test checks that default
model IDs have an entry there.

Always re-check the upstream model card and license before commercial
deployment. This is an inventory, not legal advice.

| Component | Where it is used | License | Status / commercial note |
| --- | --- | --- | --- |
| `hamzab/roberta-fake-news-classification` | Default Real/Fake wording model (`FND_TRANSFORMER_MODEL`) | MIT | Verified. Downloaded on first use (~500 MB); not bundled. |
| `Hello-SimpleAI/chatgpt-detector-roberta` | Default AI-text model (`FND_AI_MODEL`) | **Unverified** | No license declared on the Hugging Face card or project repository. Treat as unverified for commercial use; see the permissive option below. Downloaded on first use. |
| `fakespot-ai/roberta-base-ai-text-detection-v1` | Documented permissive AI-text option (`FND_AI_MODEL`) | Apache-2.0 | Verified. Safest permissive AI-text option found; evaluate on your own data. |
| `cross-encoder/nli-deberta-v3-xsmall` | Optional local NLI stance model (`FND_ENABLE_NLI=true`) | Apache-2.0 | Verified. Off by default; downloaded on first use when enabled. |
| Bundled satire classifier (`models/satire_model.json.gz`) | Satire signal (`fnd/satire.py`) | MIT (project weights) | Bundled. Trained on CC BY 4.0 data plus project-curated examples; attribution is in the [model card](training/models/satire-classifier.md). |
| News Headlines Dataset for Sarcasm Detection | Training data for the bundled satire classifier | CC BY 4.0 | Verified. Raw headlines are not bundled; cite Misra & Arora (2023) and indicate changes. |
| `data/satire_train_extra.jsonl` | Curated training/validation examples for the satire classifier | MIT | Bundled in this repository. |
| `Organika/sdxl-detector` | Optional local media detector; `scripts/media_smoke.py` evaluation default | CC BY-NC 3.0 | Verified, **non-commercial**. Treated strictly as evaluation-only; for production use a permissive model such as the next row. |
| `umm-maybe/AI-image-detector` | Optional permissive local media detector (`FND_MEDIA_IMAGE_MODEL`) | CC BY 4.0 | Verified. Commercial-friendly alternative to the smoke-test default. |
| `OwensLab/commfor-model-384` | Optional image detector served behind `FND_MEDIA_DETECTOR_ENDPOINT` | MIT | Verified. Needs its own loader; not a direct transformers pipeline. |
| `MelodyMachine/Deepfake-audio-detection-V2` | Optional local audio detector (`FND_MEDIA_AUDIO_MODEL`) | Apache-2.0 | Verified 2027-01-01. Wav2Vec2 audio-classification pipeline (~95M params, 378 MB download); no project benchmark. Documented in the [audio detector model card](training/models/local-audio-detector.md). |
| `ENTUM-AI/distilbert-clickbait-classifier` | Optional clickbait classifier (`FND_CLICKBAIT_MODEL`) | Apache-2.0 | Verified. Off by default (heuristic fallback runs locally). |
| `Sadanie/pellav2-audio-deepfake-detector` | Optional audio detector served behind the media endpoint | Pella Community License (custom) | **Not MIT.** Hugging Face card reports a custom license: free under $5M/year company revenue, commercial license above that, gated access. Verify terms before use. |
| CRED-1 (`aloth/cred-1`) | Default domain-reputation negative-signal list | CC BY 4.0 | Verified. Fetched at runtime from the compact JSON URL. |
| Data Commons ClaimReview feed | Optional local ClaimReview index (`scripts/build_factcheck_db.py`) | **Unverified** | The feed contains no license field and aggregates third-party fact-checkers. Check Data Commons/Google and publisher terms before redistribution. |
| `clmentbisaillon/fake-and-real-news-dataset` (ISOT) | Manual training input for the optional TF-IDF fallback (`train.py`) | **Unverified** | No license declared on the mirrors; check the original Kaggle terms. Artifacts are not bundled. |

The local image and video-keyframe detector is documented in
[`training/models/local-media-detector.md`](training/models/local-media-detector.md)
(usage, label mapping, keyframe behavior, licence terms, smoke observations and
known limits). The local audio detector is documented in
[`training/models/local-audio-detector.md`](training/models/local-audio-detector.md)
(windowing, label mapping, hardware, limitations and Apache-2.0 terms).

## Safe defaults

- **AI-text:** set `FND_AI_MODEL=fakespot-ai/roberta-base-ai-text-detection-v1`
  (Apache-2.0) if you need a verified permissive model. The offline heuristic
  remains available without a model.
- **Media:** set `FND_MEDIA_IMAGE_MODEL=umm-maybe/AI-image-detector` (CC BY 4.0)
  for a permissive local pipeline. `scripts/media_smoke.py` defaults to
  `Organika/sdxl-detector` only to reproduce the published evaluation numbers and
  prints an evaluation-only warning. For local audio set
  `FND_MEDIA_AUDIO_MODEL=MelodyMachine/Deepfake-audio-detection-V2` (Apache-2.0).
- **Fact-check data:** the bundled satire classifier and local heuristics need no
  extra data download. If you build the ClaimReview index, review the feed and
  publisher terms first.
- **Bundled data:** `data/satire_train_extra.jsonl` and
  `models/satire_model.json.gz` ship under the project MIT license; the satire
  model card records CC BY 4.0 attribution for the training data.

## Reporting a licensing mistake

Open an issue with the model/dataset ID and the license evidence. Corrections
to the manifest and this page are welcome.
