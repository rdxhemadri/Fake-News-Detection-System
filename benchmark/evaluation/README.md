# v1.0 evaluation gate

The 50-item benchmark in `benchmark/` is a failure analysis, not a general
accuracy claim. The v1.0 evaluation gate is defined in
[`docs/EVALUATION_GATE.md`](../../docs/EVALUATION_GATE.md) and
[`protocol.json`](protocol.json).

- `protocol.json`: pre-registered strata, metrics, thresholds and caveats.
- `items.schema.json`: required fields for each independent held-out item.
- `frozen/`: place for the canonical frozen dataset and manifest (currently
  pending collection; the gate is blocked until it exists).
- `../../benchmark/annotation/GUIDELINES.md` and `TEMPLATE.csv`: blind
  annotation guidelines, label definitions and the long-format label sheet for
  collecting the held-out set (#138).
- `../../scripts/annotation_agreement.py`: computes Krippendorff's alpha,
  pairwise agreement and the disagreement list before adjudication.
- `../../scripts/freeze_eval_set.py`: validates, de-duplicates, freezes and
  hashes a candidate dataset.
- `../../scripts/run_evaluation.py`: runs the pipeline or consumes raw
  predictions, writes raw per-item outputs and a Markdown/JSON report, and
  evaluates the v1.0 gate.

A dataset item must carry two independent labels (with agreement in the freeze
metadata), a source URL, a license, a label provenance note and the domain,
language and item type. Model outputs must never be used to label or tune on
this set; see the protocol for the full rules.
