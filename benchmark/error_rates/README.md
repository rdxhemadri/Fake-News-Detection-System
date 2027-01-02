# Error-rate probe: false positives on news, opinion and satire

> **Not the v1.0 release gate.** This is a small, single-snapshot probe with
> publisher-section labels, not double-annotated ground truth, and it has no
> fake-news stratum. Fake/Real precision and recall come from the supplementary
> external benchmark ([`benchmark/external/`](../external/README.md)) and the
> planned v1.0 held-out set ([`docs/EVALUATION_GATE.md`](../../docs/EVALUATION_GATE.md)).

The 50-item failure analysis and the 550-item external benchmark report
accuracy on Real/Fake items, but they do not measure the error that hurts trust
most: flagging legitimate news, opinion and satire as `Fake` or `Satire`. This
probe measures those false-positive and abstention rates directly, publishes
raw per-item predictions, and can be rerun with one command.

## Frozen probe

`items.jsonl` (180 items, sha256
`657118b8b6f34dcb82c8d520c12c373b0ad0874ffe8da11fe2f55f2aac65fd1d`) was
collected on **2027-01-02T09:37:34Z** from 11 public RSS/Atom feeds. Each item
is the published title plus summary/description at collection time; no article
bodies were scraped.

| Category | Items | Feeds | Expected on this probe |
| --- | ---: | --- | --- |
| `news` | 80 | BBC News (30), The Conversation (30), The Hindu National (20) | not `Fake` or `Satire` |
| `opinion` | 60 | The Hindu Opinion (20), Editorial (20), Columns (10), NYT Opinion (10) | not `Fake` or `Satire` |
| `satire` | 40 | The Onion (10), The Beaverton (10), The Chaser (10), ClickHole (10) | `Satire` is a hit; `Fake` is a false positive |

Items are deduplicated by case-folded text hash and normalised source URL, and
excluded if 8-word shingles overlap an existing frozen repository item by at
least 50% of the shorter set. Selection is a seeded per-feed shuffle truncated
to each feed's quota (seed 42). Full provenance, feed metadata and license notes
are in [`manifest.json`](manifest.json) and on every row of `items.jsonl`.

### Metrics

- **Fake false-positive rate on news + opinion** — share of 140 legitimate
  items labelled `Fake`.
- **Satire false-positive rate on news + opinion** — share of 140 legitimate
  items labelled `Satire`.
- **Abstention/error rate on news + opinion** — share labelled `Unknown` or
  `Error`.
- **Satire recall** — share of 40 satire items labelled `Satire`.
- **Satire labelled Fake** — share of 40 satire items mislabelled `Fake`.
- **Satire precision** — of all items labelled `Satire` (any category), the
  share that are satire.

All rates carry Wilson 95% intervals. Per-source intervals are very wide at
10–30 items per feed; aggregate rates and intervals are the primary reporting
level.

## Reproducing the runs

The runner sets Hugging Face offline mode by default and ignores a local `.env`
for model selection, so the cached-model runs are deterministic from the
command-line flags. With `--agent`, only the brain/agent variables
(`FND_BRAIN_*`, `FND_AGENT_*` and provider `*_API_KEY`) are read from `.env`
or the environment, and the resolved provider/model/base URL are recorded in
the metrics JSON and every prediction row (never the key). The script records
model IDs, platform, Python version and start/finish times in the metrics JSON
and in every prediction row.

```bash
# 1. Default cached local pipeline: RoBERTa verdict + NLI + System 1 gatekeeper
python scripts/run_error_rate_probe.py --name 2027-01-02-local-cached

# 2. Claim-safe checkpoints: claim-safe satire transformer and calibrated
#    multilingual verdict encoder on the English route (local training bundles)
python scripts/run_error_rate_probe.py --name 2027-01-02-claim-safe \
  --multilingual-model .cache/multilingual-verdict --multilingual-english \
  --satire-model .cache/satire-transformer

# 3. Live web check enabled (network; non-deterministic search results)
python scripts/run_error_rate_probe.py --name 2027-01-02-web --web

# 4. Live web + System 2 agent on a reproducible stratified sample
#    (20 per category, seed 42); set FND_BRAIN_* in the environment or .env
python scripts/run_error_rate_probe.py --name 2027-01-02-agent-web-sample60 \
  --web --agent --sample-per-category 20 --seed 42 --resume
```

`--resume` reuses rows already written for the same `--name`, so use a fresh
`--name` whenever you change the configuration (model, web or agent). The
committed outputs for each run are
`results/<name>-predictions.jsonl`, `results/<name>-metrics.json` and
`results/<name>-report.md`. The reports list per-source breakdowns, label/method
paths and error examples; each prediction row records the label, confidence,
reason, method, decision summary, stage trail, latency and model versions, so
the aggregate numbers can be recomputed without loading a model. The frozen
item text and source URLs are in `items.jsonl`.

## Independent replication

The frozen items and every per-item prediction are committed so someone else
can check and rerun the numbers without asking us:

1. **Verify the frozen input.** `sha256sum benchmark/error_rates/items.jsonl`
   must equal `657118b8b6f34dcb82c8d520c12c373b0ad0874ffe8da11fe2f55f2aac65fd1d`
   (the runner also refuses a mismatch against `manifest.json`).
2. **Rerun a configuration on your own machine.** Install the `[ml]` extra,
   prefetch the four core models while online (`python -m fnd models prefetch
   --set core`), then run one of the commands above with a new `--name`.
   Hugging Face stays offline, so results do not depend on model downloads.
   Compare your `<name>-metrics.json` with the committed one (expect small
   floating-point/latency differences by hardware; labels should match for the
   cached configuration).
3. **Recheck the arithmetic without loading a model.** Metrics are computed
   from the committed prediction JSONL by the runner's `compute_metrics`
   (`tests/test_error_rate_probe.py` covers this path).
4. **Collect a fresh sample.** `python scripts/build_error_rate_probe.py --out
   /var/tmp/fnd-probe --force` builds a new snapshot from the same public feeds
   at a new timestamp. Treat it as a **new sample** (different articles), not a
   replication of this frozen snapshot, and publish its manifest and results.
5. **Report your numbers.** Post the machine, Python version, command, metrics
   JSON and any surprise in
   [#179](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/179)
   or the [Show and tell thread](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/185).
   We link independent runs from this page; we do not edit reported numbers.

## Measured rates (2027-01-02)

Full 180-item runs:

| Run | Configuration | Fake FPR (news+opinion) | Satire FPR (news+opinion) | Abstention (news+opinion) | Satire recall | Satire labelled Fake | Satire precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2027-01-02-local-cached` | cached RoBERTa + NLI + gatekeeper, no web/agent | **36.4%** (28.9–44.7%), 51/140 | **8.6%** (5.0–14.4%), 12/140 | 0.0% (0.0–2.7%), 0/140 | 45.0% (30.7–60.2%), 18/40 | 47.5% (32.9–62.5%), 19/40 | 60.0% (42.3–75.4%), 18/30 |
| `2027-01-02-claim-safe` | + multilingual encoder on English route + claim-safe satire transformer | 60.0% (51.7–67.7%), 84/140 | 3.6% (1.5–8.1%), 5/140 | 0.0% (0.0–2.7%), 0/140 | 45.0% (30.7–60.2%), 18/40 | 45.0% (30.7–60.2%), 18/40 | 78.3% (58.1–90.3%), 18/23 |
| `2027-01-02-web` | + live claim-level web check, no agent | **26.4%** (19.8–34.3%), 37/140 | 8.6% (5.0–14.4%), 12/140 | 0.0% (0.0–2.7%), 0/140 | 45.0% (30.7–60.2%), 18/40 | 47.5% (32.9–62.5%), 19/40 | 60.0% (42.3–75.4%), 18/30 |

Stratified 60-item subset (`2027-01-02-agent-web-sample60`, 20 per category,
seed 42; **rates cover only this subset**):

| Run | Configuration | Fake FPR (news+opinion) | Satire FPR (news+opinion) | Abstention (news+opinion) | Satire recall | Satire labelled Fake | Satire precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2027-01-02-local-cached` (same 60) | cached RoBERTa + NLI + gatekeeper | 42.5% (28.5–57.8%), 17/40 | 15.0% (7.1–29.1%), 6/40 | 0.0% (0.0–8.8%), 0/40 | 50.0% (29.9–70.1%), 10/20 | 35.0% (18.1–56.7%), 7/20 | 62.5% (38.6–81.5%), 10/16 |
| `2027-01-02-web` (same 60) | + live web check, no agent | 25.0% (14.2–40.2%), 10/40 | 15.0% (7.1–29.1%), 6/40 | 0.0% (0.0–8.8%), 0/40 | 50.0% (29.9–70.1%), 10/20 | 35.0% (18.1–56.7%), 7/20 | 62.5% (38.6–81.5%), 10/16 |
| `2027-01-02-agent-web-sample60` | + live web + System 2 agent (DeepSeek V4.1 Flash) | 20.0% (10.5–34.8%), 8/40 | 15.0% (7.1–29.1%), 6/40 | 27.5% (16.1–42.8%), 11/40 | 70.0% (48.1–85.5%), 14/20 | 25.0% (11.2–46.9%), 5/20 | 70.0% (48.1–85.5%), 14/20 |

The agent run escalated 42 items: 25 returned a usable verdict and 17 ended
with "no usable answer" (keeping the first-pass label). Mean latency was 31.5 s
per item (p50 34.6 s, p95 75.9 s). It used a hosted DeepSeek V4.1 Flash model
through an OpenAI-compatible gateway with live web search; results depend on
that model and on the search results of the day.

### By category (full runs)

| Run | Category | N | Real | Fake | Satire | Unknown/Error | Fake rate | Satire rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| local-cached | news | 80 | 50 | 23 | 7 | 0 | 28.7% | 8.8% |
| local-cached | opinion | 60 | 27 | 28 | 5 | 0 | 46.7% | 8.3% |
| local-cached | satire | 40 | 3 | 19 | 18 | 0 | 47.5% | 45.0% |
| claim-safe | news | 80 | 24 | 53 | 3 | 0 | 66.2% | 3.8% |
| claim-safe | opinion | 60 | 27 | 31 | 2 | 0 | 51.7% | 3.3% |
| claim-safe | satire | 40 | 4 | 18 | 18 | 0 | 45.0% | 45.0% |
| web | news | 80 | 53 | 20 | 7 | 0 | 25.0% | 8.8% |
| web | opinion | 60 | 38 | 17 | 5 | 0 | 28.3% | 8.3% |
| web | satire | 40 | 3 | 19 | 18 | 0 | 47.5% | 45.0% |

## What the numbers say

- **The default local pipeline is not trustworthy on short RSS text without
  the online/agent layers.** It marks 36.4% of legitimate news and opinion as
  `Fake`, including 28/60 opinion items, and marks 47.5% of satire as `Fake`.
  Many mistakes are at 99–100% confidence — raw softmax confidence is
  overconfident out of domain, not a probability that the text is fake.
- **Live web evidence helps but does not solve it.** Enabling the web check
  lowers the Fake false-positive rate from 36.4% to 26.4% (51/140 → 37/140) by
  resolving 35 items, while 115 items still fall through to the local verdict
  model and the satire errors are unchanged.
- **The claim-safe checkpoints trade one error for a worse one on this probe.**
  The satire transformer cuts Satire false positives from 8.6% to 3.6% and
  raises satire precision from 60.0% to 78.3%, but routing English through the
  multilingual verdict encoder raises Fake false positives from 36.4% to 60.0%
  (84/140). That route is validated on the multilingual external benchmark, not
  this English short-text setting; do not enable `FND_MULTILINGUAL_TRANSFORMER_ENGLISH`
  for headline-only English feeds without revalidating it.
- **No abstentions is not a win.** Every local run answered (0/140
  Unknown/Error); the pipeline has no calibrated "I don't know" threshold here,
  so errors appear as confident wrong labels rather than abstentions.
- **The optional agent trades confident errors for abstentions on the 60-item
  subset.** On the same 60 items, live web without the agent called 25.0%
  (10/40) of news+opinion `Fake`, 15.0% (6/40) `Satire`, abstained on 0/40,
  recalled 50.0% (10/20) of satire and labelled 35.0% (7/20) of satire `Fake`.
  Adding the System 2 agent lowered Fake false positives to 20.0% (8/40), left
  Satire false positives unchanged at 15.0% (6/40), raised satire recall to
  70.0% (14/20) and cut satire labelled `Fake` to 25.0% (5/20). That came with
  27.5% (11/40) abstention on news+opinion, 17/42 agent calls with no usable
  answer, and 31.5 s mean latency per item. With n=60 and a hosted model/search
  dependency this is a diagnostic, not a default-pipeline guarantee.
- **Per-source error rates vary widely.** For example, in the local-cached run
  The Hindu National is 1/20 `Fake` while The Conversation is 16/30 and NYT
  Opinion is 10/10; see the per-source tables in the run reports. At 10–30
  items per feed these differences are noisy and should not be read as outlet
  rankings.

## Fake/Real precision and recall (supplementary external benchmark)

This probe deliberately has no fake-news stratum, so it does not measure
Fake/Real precision or recall. Those come from the separate 550-item
supplementary external benchmark:
[`2027-01-01-calibrated-claim-safe-report.md`](../external/results/2027-01-01-calibrated-claim-safe-report.md)
(public human-labelled datasets; still not the v1.0 gate).

| Class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Real | 225 | 0.827 | 0.787 | 0.806 |
| Fake | 325 | 0.855 | 0.868 | 0.861 |

Overall accuracy was 0.835 (95% CI 0.802–0.866) with 98.9% coverage and
answered-item ECE 0.016. Those numbers use the optional multilingual verdict
encoder and claim-safe settings, not the default English-only cached pipeline;
see the external benchmark report and limits before comparing them with this
probe.

## Honest limits

- **Not the v1.0 release gate.** Labels come from the publisher's section
  (news/opinion/satire), not two independent annotators with adjudication; no
  Krippendorff's alpha, no verified domain quotas and no fake-news stratum.
- **Opinion is legitimate non-fake content, not a factual claim.** It should not
  be labelled Fake or Satire, but a `Real` label on an opinion piece is not a
  fact-check either.
- **Short text.** Items are RSS title + summary, not full article bodies; the
  verdict model was trained on longer statements, which makes this a deliberately
  hard and somewhat out-of-distribution setting.
- **Single snapshot.** RSS feeds change continuously; item IDs and rates belong
  to this frozen file and its sha256. Rebuilding later produces a new snapshot,
  not a new sample of the same distribution.
- **Training overlap is possible for The Onion.** Onion headlines are in the
  public News Headlines Dataset used to train the satire models; the other three
  satire feeds are unseen publications. Onion-only conclusions should not be
  generalised to all satire.
- **Licensing.** The Conversation items are CC BY-ND 4.0; the rest are publisher
  RSS metadata included for attributed, non-commercial evaluation with takedown
  on request. See `manifest.json`.
- **Small samples.** Wilson intervals at n=140 or n=40 are wide; a difference
  between runs whose intervals overlap should be treated as suggestive, not
  proven.

The v1.0 gate remains blocked on the independent, double-annotated 500+ item
held-out set described in [`docs/EVALUATION_GATE.md`](../../docs/EVALUATION_GATE.md).
This probe is supplementary diagnostic evidence and cannot pass or fail that
gate.
