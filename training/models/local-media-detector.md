# Model card: local image and video-keyframe detector

This card documents the optional local media detector wired into
`fnd/media.py` through `FND_MEDIA_IMAGE_MODEL`. It is not a bundled model: the
weights download from Hugging Face on first use. The machine-readable license
inventory is [`models/manifest.json`](../../models/manifest.json); the human
summary is [`MODEL_LICENSES.md`](../../MODEL_LICENSES.md).

## Model and author

- **Model name and version:** two tested Hugging Face `image-classification`
  pipelines:
  - `Organika/sdxl-detector` — evaluation-only default of
    `scripts/media_smoke.py`; observed revision
    `b37fede8562cb72b89ec201c0987f96ba21b518a` on 2026-12-31.
  - `umm-maybe/AI-image-detector` — permissive production option; observed
    revision `c7e223baf11bc40528af364ba7bdea030ef42f9e` on 2026-12-31.
- **Base model, revision, and license:** upstream checkpoints, not trained by
  this project. License metadata on the Hugging Face cards (checked
  2026-12-31):
  - [`Organika/sdxl-detector`](https://huggingface.co/Organika/sdxl-detector):
    **CC BY-NC 3.0**, non-commercial evaluation only. Attribution is required.
  - [`umm-maybe/AI-image-detector`](https://huggingface.co/umm-maybe/AI-image-detector):
    **CC BY 4.0**, commercial use allowed with attribution and a link to the
    license.
  - `OwensLab/commfor-model-384` (MIT) needs its own loader and is served
    behind `FND_MEDIA_DETECTOR_ENDPOINT` instead of this pipeline adapter.
- **Author and contact:** the models are authored by their Hugging Face
  publishers; this integration is maintained by the Fake News Detection System
  maintainers (`rdxhemadri`). Open an issue for integration bugs or model-card
  corrections.
- **Intended use:** an optional AI-likelihood signal for uploaded images and
  sampled video keyframes, shown beside deterministic hashes, metadata and C2PA
  checks. It never changes a Real/Fake text verdict and must not be presented
  as forensic proof.
- **Out of scope:** proving that an image is fake or misleading, authenticating
  a camera or person, detecting audio deepfakes, full-video temporal models,
  localizing edited regions, and high-stakes moderation or legal decisions.

## How the adapter uses the model

- **Image path:** `fnd/media.py` lazily imports
  `transformers.pipeline("image-classification")`, caches the pipeline per
  model name behind a lock, opens uploads through
  `provenance.open_bounded_image` (40,000,000-pixel and 16,384-px bounds), and
  passes an RGB image with `top_k=5`. No network call happens during tests.
- **Label mapping:** labels are tokenized into lowercase ASCII words. Tokens
  such as `ai`, `aigc`, `artificial`, `deepfake`, `diffusion`, `fake`,
  `generated` and `synthetic` map to the AI score; `authentic`, `human`,
  `natural`, `photo` and `real` mark human classes. A binary real-class winner
  is inverted (`1 - score`). Scores become a 0–100 `ai_probability` with
  labels `AI-generated` at >= 70, `Human-created` at <= 35 and `Uncertain`
  otherwise.
- **Video path:** when FFmpeg is installed, up to six lossless PNG keyframes
  are sampled at evenly spaced timestamps (or every 5 seconds when duration is
  unknown), downscaled only when wider than 1280 px. The PNG choice is
  deliberate: JPEG recompression alone pushed a real-photo video to 86.8% AI
  with `Organika/sdxl-detector`, versus 21.6% (Human) with PNG frames. The
  report keeps the peak frame score and adds `manipulation.timestamps` for
  frames at or above 0.7. Per-frame extraction is capped at 10 seconds with a
  20-second total budget; failed frames are skipped. Without FFmpeg the
  deterministic checks still run and the report explains why no detector score
  is present.
- **Failure behavior:** missing `transformers`/Pillow, decode errors, model
  load failures and frame-extraction failures return an error field and never
  raise out of media analysis. Remote detectors can be used instead through
  `FND_MEDIA_DETECTOR_ENDPOINT` and the same result contract (`ai_probability`,
  `label`, `method`, `segments`, `timestamps`).

## Data and training

This project does **not** train or fine-tune either checkpoint, so there is no
project training split, random seed, hyperparameter set or preprocessing
pipeline to publish here. The upstream model cards are the source for training
data and procedure; their datasets were not independently audited by this
project, and their licenses and provenance may change. Pin a revision or
self-host a model if you need reproducibility.

## Results

There is **no accuracy, precision, recall, calibration or deepfake benchmark**
for this adapter in the repository. Fifty-item benchmark numbers elsewhere in
the project are for text, not media.

The only published observations are one-file smoke checks from
`scripts/media_smoke.py` / `docs/FLAGSHIP.md` using
`Organika/sdxl-detector` (evaluation-only license):

| Observation (single file, not a benchmark) | Score | Displayed label |
| --- | --- | --- |
| Real Wikimedia photo | 0.1% AI | Human-created |
| AI-generated Wikimedia image | 100.0% AI | AI-generated |
| Six-frame video built from the real photo | 6.5% AI (peak, current script run) | Human-created |
| Six-frame video built from the AI image | 100.0% AI (peak), timestamps returned | AI-generated |
| Real-photo video with JPEG vs lossless PNG frames (earlier run) | 86.8% vs 21.6% AI | AI-generated vs Human-created |

The permissive production option `umm-maybe/AI-image-detector` was also checked
with the same script on 2027-01-02:

| Observation (single file, not a benchmark) | Score | Displayed label |
| --- | --- | --- |
| Real Wikimedia photo | 1.3% AI | Human-created |
| AI-generated Wikimedia image | 44.5% AI | Uncertain |
| Six-frame video built from the real photo | 2.5% AI (peak) | Human-created |
| Six-frame video built from the AI image | 42.3% AI (peak), no timestamps | Uncertain |

`umm-maybe/AI-image-detector` is conservative: its AI scores stay between the
35% human and 70% AI display thresholds, so both AI smoke files display
`Uncertain` and no frame crosses the 70% timestamp threshold. For non-strict
models the smoke script therefore requires real files not to be classified AI,
AI scores to stay above the matching real scores, and labels to agree with the
70/35 thresholds instead of demanding an `AI-generated` label;
`python scripts/media_smoke.py --model umm-maybe/AI-image-detector` passes with
these outcomes.

These are synthetic-file smoke checks with `n = 1` per case, not validation,
held-out or field evaluation. Do not quote them as general accuracy.

## Known failures and limitations

- **Compression and resizing:** social platforms recompress and resize media;
  lossless-source performance does not transfer automatically to reposted
  files. The adapter mitigates keyframe JPEG artifacts, not platform edits.
- **Mixed and non-AI edits:** crops, filters, text overlays, watermarks,
  screenshots, composite images and conventionally edited photos can shift the
  score in either direction.
- **Generators and domains:** the upstream models were not evaluated here
  across generators, languages, news photography, illustrations or regional
  imagery. Expect false positives on art, renders and unusual real photos, and
  false negatives on new generators or adversarial perturbations.
- **Video coverage:** up to six keyframes can miss brief manipulated segments
  or an edit between sampled timestamps; flagged timestamps are coarse frame
  windows, not region-level localization.
- **No audio detection:** audio files only get deterministic provenance and the
  remote detector endpoint unless you deploy a separate audio model.
- **License of the default smoke model:** `Organika/sdxl-detector` is
  CC BY-NC 3.0 and evaluation-only. Use
  `umm-maybe/AI-image-detector` (CC BY 4.0) or another verified permissive
  checkpoint for commercial deployments, and re-check upstream terms.
- **Uncalibrated signal:** the 0–100 score is a model output fed through display
  thresholds, not a calibrated probability. Always show it with method,
  hashes, metadata and C2PA status.
- **Model availability:** the first run downloads roughly 330 MB; missing
  dependencies, offline mode or an unavailable model leave the deterministic
  checks in place and surface a detector error.

## Reproduction

```bash
pip install -r requirements-ml.txt
# FFmpeg/FFprobe are required for video keyframes.
python scripts/media_smoke.py
python scripts/media_smoke.py --model umm-maybe/AI-image-detector
```

The offline test suite (`tests/test_media_paths.py`,
`tests/test_media_detector.py`) injects fake pipelines and frame bytes; it does
not download models or require network access.
