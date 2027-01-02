# Evaluation gate for v1.0

Status: **pre-registered, blocked pending the frozen held-out set.**
The 50-item benchmark in [`benchmark/`](../benchmark/) is a failure analysis, not
a general accuracy claim. The 24-item satire held-out set
(`benchmark/heldout.jsonl`) is a small model check, not the v1.0 gate set.

This page describes the gate implemented for issue
[#119](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/119).
Until a 500+ item independent held-out set is frozen and reviewed, the gate is
**blocked** and no accuracy claim should be made from a small or tuned set.

## Supplementary error-rate probe (not the gate)

[`benchmark/error_rates/`](../benchmark/error_rates/README.md) is a frozen
180-item RSS probe (news 80, opinion 60, satire 40; collected 2027-01-02) that
publishes false-positive and abstention rates for legitimate news, opinion and
satire while the held-out gate set is still pending. On the default cached
offline pipeline it measured a 36.4% Fake false-positive rate on news+opinion
(51/140, Wilson 95% CI 28.9–44.7%), 8.6% Satire false positives (12/140) and
47.5% of satire labelled Fake (19/40); enabling the live web check lowered the
Fake false-positive rate to 26.4% (37/140). Per-item predictions, reports and
exact commands are committed there, along with an independent replication
procedure (verify the frozen sha256, rerun the cached pipeline, or collect a
fresh RSS snapshot and report the numbers in
[#179](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/179)).
It **cannot pass or fail the v1.0 gate**:
labels are publisher sections rather than double-annotated ground truth, there
is no fake-news stratum, items are short RSS title+summary text from a single
snapshot, and there are no verified domain quotas. The gate remains blocked
until the dataset requirements below are met.
Related issues: [#39](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/39)
(evaluation and calibration), [#4](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/4)
(community benchmark runs), [#76](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/76)
(call for real-model testers and external reviewers). This gate is a v1.0 release
blocker.

## Pre-registered protocol

[`benchmark/evaluation/protocol.json`](../benchmark/evaluation/protocol.json)
fixes the dataset strata, metrics, thresholds and caveats **before** labels or
model outputs are inspected. Registered on 2026-12-31 with
`status: pre_registered_dataset_pending`. Do not change thresholds, strata or
metrics after looking at results; publish an amendment and re-run if a rule is
wrong.

Dataset requirements (enforced by `scripts/freeze_eval_set.py`):

- at least 500 items: at least 100 each of `real`, `hoax`, `satire` and
  `satirical_looking_real` (satire that looks like a real news report and must
  stay in the Real label for the synthetic-real item type);
- at least 75 items each in `politics`, `health`, `science` and `regional`, and
  at least 4 domains;
- English plus at least one other language, with at least 100 items in Indic
  languages (`as`, `bn`, `gu`, `hi`, `kn`, `ml`, `mr`, `ne`, `or`, `pa`, `si`,
  `ta`, `te`, `ur`);
- at least 100 annotated claims, each with a `Real`/`Fake`/`Satire` expected
  label;
- every item records `source_url`, `license`, `label_provenance`, `language`,
  `domain`, `category`, `expected_label` and `split: heldout`;
- labels come from at least two independent annotators who do not see model
  outputs or prompts; disagreements are adjudicated by a third reviewer and the
  reason is recorded. The manifest records annotator agreement (Krippendorff's
  alpha, minimum 0.67 in the protocol);
- every item records its license and source URL. Redistribute only when the
  license allows it; otherwise keep text in an access-controlled evaluator
  bundle and record its SHA-256 in the manifest;
- no item text may overlap the tuning/benchmark sets in
  `forbidden_overlap_sets` (`benchmark/dataset.jsonl`,
  `benchmark/heldout.jsonl`, `data/satire_train_extra.jsonl`). Do not tune
  prompts, thresholds, search queries, model versions or UI copy on this set.

Item shape:
[`benchmark/evaluation/items.schema.json`](../benchmark/evaluation/items.schema.json).

## Freezing the set

Once an independent dataset and its metadata are ready:

```bash
python scripts/freeze_eval_set.py \
  --items /secure/path/v1-heldout.jsonl \
  --meta /secure/path/v1-heldout-meta.json \
  --output benchmark/evaluation/frozen/v1-heldout.jsonl \
  --manifest benchmark/evaluation/frozen/v1-heldout.manifest.json \
  --protocol benchmark/evaluation/protocol.json
```

The script refuses to overwrite an existing frozen set, validates all protocol
rules including overlap, updates and hashes the canonical JSONL (items sorted
by `id`, deterministic JSON), and writes a manifest with SHA-256, counts,
strata, licenses, annotator agreement and external evaluators. The manifest
metadata fields are `name`, `frozen_by`, `annotator_agreement`,
`annotation_guidelines` and `label_provenance`. The `frozen/` folder currently
contains only a README; no v1.0 dataset has been collected or frozen.

If the licenses do not allow redistribution, commit only the manifest and keep
the frozen JSONL in an access-controlled evaluator bundle. The manifest hash
is still the canonical identity of the set.

## Running the evaluation

Evaluate saved raw per-item predictions (offline, no model downloads):

```bash
python scripts/run_evaluation.py \
  --dataset benchmark/evaluation/frozen/v1-heldout.jsonl \
  --manifest benchmark/evaluation/frozen/v1-heldout.manifest.json \
  --predictions /secure/path/raw-predictions.jsonl \
  --output-dir benchmark/evaluation/runs/v1
```

Or run the current detector on every item:

```bash
python scripts/run_evaluation.py \
  --dataset benchmark/evaluation/frozen/v1-heldout.jsonl \
  --manifest benchmark/evaluation/frozen/v1-heldout.manifest.json \
  --run-detector --output-dir benchmark/evaluation/runs/v1
```

`--run-detector` records the pipeline version, Python/platform, model IDs,
whether web check/NLI/offline mode were on, and the UTC start time. It enables
bounded evidence snapshot fetching and Wayback archive links for live-web
verdicts so live web evidence is reproducible. Use `--offline` or `--skip-web`
only when evaluating those modes explicitly; record which mode was used.

Each run writes three files under the output directory:

- `predictions-<name>.jsonl`: raw per-item label, score, reason, method,
  evidence with snapshot IDs/hashes, trail, AI/clickbait/claim signals, latency
  and model versions;
- `evaluation-<name>.json`: metrics, subgroups, CIs, gate checks and metadata;
- `report-<name>.md`: a human-readable report, including the release-gate table.

Never publish only an aggregate accuracy number. Publish the raw outputs (or
access-controlled equivalents when text cannot be redistributed), the dataset
hash, the protocol version, all subgroups and CIs, and the exact model/provider
versions and dates.

## Metrics reported

- **Article level:** accuracy where abstentions count as misses, answered
  accuracy, coverage, abstention rate, per-class precision/recall/F1/support,
  macro and weighted F1, confusion matrix with an explicit `abstain` column.
- **Abstention:** any label other than `Real`, `Fake` or `Satire` (`Unknown`,
  `Error`, empty or missing) is an abstention and counts as a miss. Abstention
  rate is always reported; the system does not force a choice.
- **Calibration:** top-label ECE (10 equal-width bins), Brier score and the full
  reliability-bin table (count, mean uncalibrated score, accuracy, gap). These
  are measured on this frozen set only.
- **Confidence intervals:** bootstrap 95% intervals (seed 42, 1000 resamples)
  for accuracy, macro F1, ECE and Brier, plus Wilson 95% intervals for
  accuracy, coverage and abstention rate.
- **Claim level:** the same accuracy, per-class, macro F1, abstention, ECE,
  Brier and CI metrics on annotated claims, plus counts of total and missing
  claim predictions.
- **Subgroups:** the same core metrics broken down by `category`, `language`
  and `domain`.
- **Latency and cost:** mean, p50, p95, max and total in milliseconds/usd
  when reported by the runner or prediction file.
- **Reproducibility:** distinct model/provider version records; every
  evidence item in a prediction must carry a `snapshot_id` and
  `snapshot_sha256` (bounded evidence snapshots from `fnd/evidence.py`).

## Release gate

`scripts/run_evaluation.py` exits non-zero and marks the report **BLOCKED**
unless every check passes:

- the frozen dataset satisfies the protocol, has a valid manifest, is marked
  frozen and its manifest hash matches the items;
- every item has a prediction (no missing predictions);
- model/provider versions are reported;
- annotated claims have predictions;
- every evidence item has a snapshot ID and hash;
- the pre-registered thresholds in `protocol.json` are met:

| Metric | Gate |
| --- | --- |
| `per_class.Fake.precision` | >= 0.80 |
| `per_class.Real.precision` | >= 0.80 |
| `per_class.Satire.recall` | >= 0.60 |
| `abstention_rate` | <= 0.25 |
| `ece` | <= 0.10 |
| `brier` (note: in `release_thresholds` as `brier` max 0.25) | <= 0.25 |

The UI/API contract check also requires the uncalibrated-score disclaimer and
an explicit abstention label. Passing the gate describes error rates on the
frozen held-out set; it does not make individual verdicts true and does not
replace a human fact-checker.

## UI and API contract

Model scores are **uncalibrated**. They are not probabilities that a claim is
true. The HTML result page labels the meter "Model score (uncalibrated)", shows
the disclaimer "Model scores are uncalibrated and are not probabilities that
the claim is true.", and shows "No clear verdict" when the system abstains.
The JSON API returns `confidence_note` with the same sentence and
`abstained: true` for `Unknown`/`Error` results. Confidence calibration must be
trained and measured on validation/held-out data before it can be called a
probability; current ECE/Brier numbers are only meaningful on whatever set they
were measured on.

## Current status and limits

- **Blocked:** no 500+ item independent held-out set exists yet. Collection,
  licensing review, annotation and external review are required; the gate is a
  v1.0 release blocker.
- The 50-item benchmark is a failure analysis (see
  [`benchmark/REPORT.md`](../benchmark/REPORT.md)) and is excluded from the v1.0
  gate by hash.
- The 24-item satire held-out set is small and single-domain; it is also
  excluded by hash.
- Reported thresholds are pre-registered defaults; if external reviewers
  agree to different thresholds before seeing results, record the amendment
  and re-freeze the protocol.
- The runner does not invent labels, download a dataset or guarantee that the
  pipeline's web evidence is available forever. Snapshots and archive links
  preserve what was retrieved.
