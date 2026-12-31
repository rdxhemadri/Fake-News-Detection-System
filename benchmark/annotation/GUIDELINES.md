# Annotation guidelines for the v1.0 held-out set

These guidelines support issue
[#138](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/138) and
the pre-registered protocol in
[`benchmark/evaluation/protocol.json`](../evaluation/protocol.json). Read
[`docs/EVALUATION_GATE.md`](../../docs/EVALUATION_GATE.md) first. The goal is
an independent, licensed, multi-annotator evaluation set that nobody tunes on.

## What annotators label

Each item is a short news-style text (title plus body) from a licensed public
source. For every item, pick **one** canonical label:

| Label | When to use it |
| --- | --- |
| `Real` | A factual news report, or a satirical-looking item that is presented as real reporting (`satirical_looking_real`). |
| `Fake` | A false or fabricated claim, a hoax, a manipulated quote or a viral forward whose factual assertion is not true. |
| `Satire` | Clearly labelled or clearly recognisable parody/satire whose intent is humour, not deception. Do not mark satire as `Fake`. |

If the text is unverifiable, off-topic, too short, or you truly cannot decide,
**exclude it from the candidate pool** instead of guessing. Record why in the
item notes.

`expected_label` is derived mechanically from the item type:

| `category` | `expected_label` |
| --- | --- |
| `real` | `Real` |
| `hoax` | `Fake` |
| `satire` | `Satire` |
| `satirical_looking_real` | `Real` |

Do not create `satirical_looking_real` items by stripping a satire label from
a real parody text; they are real-looking reports that a satire detector might
wrongly flag. The benchmark's known false positive (`R09`) is an example.

## Blind, independent annotation

1. Annotators label candidate items **without** seeing model outputs, prompts,
   thresholds, the benchmark labels, retrieval results or other annotators'
   labels. Use only the text, its source URL and the item metadata.
2. At least two annotators label every item independently. Do not discuss
   items before submitting your sheet.
3. Compute agreement **before** adjudication:

   ```bash
   python scripts/annotation_agreement.py \
     --input labels.csv \
     --markdown agreement.md \
     --output agreement.json
   ```

   The protocol requires Krippendorff's alpha (ordinal, category order
   `Real < Satire < Fake`) of at least **0.67** before adjudication. Report it
   even if it is lower; do not quietly drop hard items to raise it.
4. A third reviewer adjudicates every disagreement and records the reason in
   the item's `label_provenance`. The adjudicator must not be one of the two
   original annotators for that item.
5. Keep the pre-adjudication sheets and agreement report with the dataset
   manifest so reviewers can verify the process.

## Label file format

Long-format CSV, TSV or JSONL with one row per (item, annotator):

```csv
item_id,annotator,label
CAND-0001,annotator-a,Real
CAND-0001,annotator-b,Fake
```

`benchmark/annotation/TEMPLATE.csv` is a copy-paste starting point. Accepted
aliases: `item_id`/`id`/`unit`, `annotator`/`annotator_id`/`coder`/`rater`,
`label`/`expected_label`/`rating`; labels accept `Real`/`Fake`/`Satire` and
common spellings (`real`, `hoax`, `satirical`). One annotator may not label the
same item twice.

The agreement script ignores items with fewer than two ratings and reports the
number of single-rated items; single-rated candidates must be double-annotated
before freezing.

## Building the candidate pool

- Recruit 2–3 independent annotators (fact-checkers, journalism students,
  researchers). Record their names/handles and roles in the freeze metadata.
- Copy the protocol quotas into the collection sheet:

  | Requirement | Minimum |
  | --- | --- |
  | Total items | 500 |
  | `real`, `hoax`, `satire`, `satirical_looking_real` | 100 each |
  | `politics`, `health`, `science`, `regional` | 75 each |
  | Domains (different publishers) | 4 |
  | Languages | English plus at least one other |
  | Indic-language items (`hi`, `mr`, `ta`, `bn`, ...) | 100 |
  | Annotated claims with expected labels | 100 |
  | Multi-annotator agreement | alpha >= 0.67 before adjudication |

- For every item record `source_url`, `license` and `label_provenance` (who
  labelled it, blinding, adjudication reason and date). Redistribute text only
  when its license allows it; otherwise keep the text in an access-controlled
  evaluator bundle and record its SHA-256 in the manifest.
- No item text may overlap `benchmark/dataset.jsonl`, `benchmark/heldout.jsonl`
  or `data/satire_train_extra.jsonl`. The freeze script checks hashes and
  rejects duplicates.
- Do not tune prompts, thresholds, search queries, model versions or UI copy on
  the held-out set.

## Freezing and running

Once adjudicated, put the rows in the item shape of
[`items.schema.json`](../evaluation/items.schema.json) (one JSON object per
line) and follow
[`benchmark/evaluation/README.md`](../evaluation/README.md) to freeze with
`scripts/freeze_eval_set.py`. The freeze metadata JSON needs `name`,
`frozen_by`, `annotator_agreement`, `annotation_guidelines` and
`label_provenance`. Commit the manifest and, when licenses allow, the frozen
JSONL under `benchmark/evaluation/frozen/`; never overwrite an existing frozen
set.

Questions about a borderline item belong in issue #138, not in a private chat
that other annotators cannot see.
