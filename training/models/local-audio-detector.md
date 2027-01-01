# Model card: local audio deepfake detector

This card documents the optional local audio detector wired into
`fnd/media.py` through `FND_MEDIA_AUDIO_MODEL`. It is not a bundled model: the
weights download from Hugging Face on first use. The machine-readable license
inventory is [`models/manifest.json`](../../models/manifest.json); the human
summary is [`MODEL_LICENSES.md`](../../MODEL_LICENSES.md).

## Model and author

- **Model name and version:** `MelodyMachine/Deepfake-audio-detection-V2`,
  a Hugging Face `audio-classification` pipeline (Wav2Vec2 sequence
  classification, about 95M parameters, 378 MB safetensors). Observed revision
  `de3cde5a29c449bb5268814e421b46bf6ebdcd72` on 2027-01-01.
- **Base model, revision, and license:** fine-tuned from
  `mo-thecreator/Deepfake-audio-detection` (Apache-2.0, observed revision
  `e4d9874b493362149cec96ced85f00b00b1a04c0`). Both model cards declare
  **Apache-2.0**; attribution and license/NOTICE preservation apply.
- **Author and contact:** published by MelodyMachine on Hugging Face; this
  adapter is maintained by the Fake News Detection System maintainers
  (`rdxhemadri`). Open an issue for adapter bugs or model-card corrections,
  not for upstream model support.
- **Intended use:** an optional AI-likelihood signal for uploaded audio clips,
  shown beside deterministic hashes, ffprobe metadata and C2PA checks. It never
  changes a Real/Fake text verdict and must not be presented as forensic proof.
- **Out of scope:** proving a claim false, identifying a speaker, detecting
  voice cloning in music or noisy field recordings, word-level localization,
  and high-stakes moderation or legal decisions.

## How the adapter uses the model

- **Lazy loading:** `fnd/media.py` imports `transformers.pipeline` only when an
  audio file is analyzed, caches `pipeline("audio-classification", model=...)`
  per model behind a lock, and passes `top_k=5`. Tests inject fake pipelines.
- **Decoding bounds:** FFmpeg decodes at most the first 120 seconds to 16 kHz
  mono signed 16-bit PCM (`-vn -ac 1 -ar 16000 -f s16le`) through a temporary
  file, with a 20-second decode timeout and cleanup. Numpy converts the PCM to
  a float32 waveform in `[-1, 1)`. Without FFmpeg, numpy, or the model, the
  deterministic checks still run and a detector error is reported.
- **Windowing:** audio is split into 4-second windows with a 2-second hop,
  including the tail, and capped at 30 evenly spaced windows (relevant for
  clips longer than about 60–120 seconds). Each window is passed as
  `{"raw": chunk, "sampling_rate": 16000}`. Failed windows are skipped.
- **Label mapping:** labels are tokenized (`_score_from_classification`); tokens
  such as `ai`, `fake`, `deepfake`, `spoof`, `spoofed`, `synthetic` and
  `generated` map to the AI score, while `real`, `human`, `bonafide`,
  `genuine`, `authentic` and `natural` identify human classes. A binary
  real-class winner is inverted (`1 - score`). The peak window score becomes a
  0–100 `ai_probability`: `AI-generated` at ≥ 70, `Human-created` at ≤ 35,
  otherwise `Uncertain`.
- **Output contract:** `method`, `ai_probability`, `label`,
  `segments` (`start`, `end`, `start_seconds`, `end_seconds`, `score`),
  `timestamps` (windows scoring ≥ 0.7), `segments_analyzed` and `raw`. The
  peak score is reported, not the fraction of audio flagged.
- **Failure behavior:** decode/model errors return an `error` field; when all
  windows fail, the result is `"model could not score the sampled audio
  segments"`. Nothing raises out of media analysis.

## Data and training

This project does **not** train or fine-tune the checkpoint. The auto-generated
upstream model card reports fine-tuning of the base checkpoint on an
`audiofolder` dataset for 5 epochs with learning rate 3e-5, batch size 32
(effective 128 with gradient accumulation), seed 42, cosine schedule,
Transformers 4.41.2 and PyTorch 2.1.2. The dataset composition, speaker and
language coverage, splits, overlap and licensing were not independently
audited here; the upstream card says "More information needed" for data and
limitations.

## Results

There is **no accuracy, precision, recall, calibration, EER or benchmark**
measured for this adapter in this repository. The upstream model card reports
`0.9973` accuracy on its own `audiofolder` evaluation split; that is an
unverified upstream number on an undisclosed split, not a held-out field
result.

No single-file smoke score is published here yet. Offline tests in
`tests/test_media_adapters.py` use fake PCM and fake pipelines to exercise
window selection, label mapping, timestamps and error paths without
downloading weights. Do not quote upstream accuracy as evidence for your use
case; measure on your own clips before relying on the score.

## Hardware

The model has roughly 95M parameters and a 378 MB download. CPU inference is
usable for occasional short clips (a handful of windows per request); a GPU
makes long clips faster. Loading Transformers and PyTorch takes memory beyond
the weights alone (plan for roughly 0.5–2 GB of process memory and measure on
your host). The adapter caches one pipeline per model name per process and
processes at most 30 windows per request.

## Known failures and limitations

- **Codec and platform noise:** phone recordings, heavy compression, clipping,
  background music or low bitrate can shift scores; there is no published
  robustness evaluation.
- **Generator and language shift:** newer TTS/voice-conversion systems,
  languages, accents and non-speech audio are not covered by a project
  evaluation. Expect false positives on music, synthetic instruments and
  unusual recordings, and false negatives on new or voice-converted fakes.
- **Truncation and sampling:** only the first 120 seconds are decoded, and the
  30-window cap can miss short manipulated spans or spans between 2-second
  hops. `timestamps` are coarse 4-second windows, not word or syllable
  localization.
- **Peak-score aggregation:** one high-scoring window drives the result, so a
  mostly clean clip with one false-positive window can look bad; there is no
  minimum-duration rule.
- **No audio detection without dependencies:** without FFmpeg, numpy,
  Transformers/PyTorch or the weights, audio files get only deterministic
  provenance and any configured remote detector endpoint. Results are
  uncalibrated and must be presented with their method and limitations.
- **Upstream terms:** Apache-2.0 allows commercial use with attribution and
  license notice. Re-check the upstream card and revision before deployment;
  other models such as `Sadanie/pellav2-audio-deepfake-detector` have different
  licenses and can be served through `FND_MEDIA_DETECTOR_ENDPOINT`.

## Reproduction

```bash
pip install -r requirements-ml.txt   # includes torch, transformers, numpy, Pillow
# FFmpeg/FFprobe are required for decoding.
export FND_MEDIA_AUDIO_MODEL=MelodyMachine/Deepfake-audio-detection-V2
python -m fnd media sample.wav --json
```

The model is fetched on first use. The offline test suite
(`tests/test_media_adapters.py`) does not download models or require FFmpeg.
