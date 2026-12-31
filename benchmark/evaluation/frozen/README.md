# Frozen v1.0 evaluation sets

This directory holds the canonical JSONL file and freeze manifest for the
pre-registered v1.0 evaluation set once independent labels, sources, licenses
and annotator agreement are collected and reviewed.

No v1.0 evaluation set is frozen yet. The gate remains **blocked** until a
500+ item independent held-out set passes `scripts/freeze_eval_set.py` and the
protocol in [`../protocol.json`](../protocol.json). Do not place the 50-item
failure-analysis benchmark or `benchmark/heldout.jsonl` here; they are excluded
from the v1.0 gate and their hashes are in `forbidden_overlap_sets`.

Freeze command (run only after the dataset is validated by external reviewers):

```bash
python scripts/freeze_eval_set.py \
  --items /secure/path/v1-heldout.jsonl \
  --meta /secure/path/v1-heldout-meta.json \
  --output benchmark/evaluation/frozen/v1-heldout.jsonl \
  --manifest benchmark/evaluation/frozen/v1-heldout.manifest.json \
  --protocol benchmark/evaluation/protocol.json
```

The script refuses to overwrite an existing frozen set, requires all strata,
license and provenance fields, checks for text overlap with tuning/benchmark
sets, and writes a SHA-256 manifest. Commit the manifest and, when licenses
allow redistribution, the frozen JSONL; otherwise keep the text in an
access-controlled evaluator bundle and record its hash here.
