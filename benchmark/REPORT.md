# Benchmark report: 50 items through the detector pipeline

Calibration metrics (ECE, Brier, reliability bins) for this saved run are in
[`CALIBRATION.md`](CALIBRATION.md); they are diagnostic only and not the v1.0
held-out gate.

Run date: 2026-12-20 16:59 UTC  
Machine: Python 3.14.4, Linux x86_64  
Dataset: `benchmark/dataset.jsonl` (20 real, 20 hoaxes, 10 satire)  
Web check: enabled (live search)  
Runtime: 1058.5 seconds

## Scoring

- **Real**: hit when the stage says `Real`.
- **Hoax**: hit when the stage says `Fake`.
- **Satire**: hit when the stage does **not** flag it as `Fake`.
  Satire is not a factual claim. A stage that says `Real`, `Uncertain` or
  gives no answer avoids the misinformation flag. A stage that says
  `Fake` is counted as a miss.
- A stage that gives no answer (`None`) counts as a miss for Real and Hoax.
- Confidence is the number each model returned, rounded by the code.

## Summary

| Stage | Real hits / 20 | Hoax hits / 20 | Satire not flagged Fake / 10 | Total hits / 50 |
| --- | ---: | ---: | ---: | ---: |
| 1. Live web check | 6/20 | 2/20 | 1/10 | 9/50 |
| 2. RoBERTa | 17/20 | 10/20 | 10/10 | 37/50 |
| 3. TF-IDF fallback | 7/20 | 0/20 | 8/10 | 15/50 |
| Full pipeline | 16/20 | 11/20 | 9/10 | 36/50 |

## Where RoBERTa was 100% confident and wrong

| ID | Expected | RoBERTa said | Confidence | Text (start) |
| --- | --- | --- | ---: | --- |
| H04 | Fake | Real | 100.0% | TATA company is distributing free laptops to all students who scored more than 90 percent in board exams. Only 500 laptops left in India! Send your marksheet an |
| H09 | Fake | Real | 100.0% | NASA has officially announced that the Earth will experience 26 hours of TOTAL DARKNESS on 21 December due to a rare planetary alignment. Do not panic, just sta |
| H14 | Fake | Real | 100.0% | BREAKING NEWS: Virat Kohli has announced that he is quitting cricket with immediate effect and joining politics with the BJP. He made the announcement in a late |
| H16 | Fake | Real | 100.0% | China is exporting fake rice made from plastic and chemicals to India and other countries. When you cook it, the rice does not soften and collects in your stoma |
| H18 | Fake | Real | 100.0% | Google has announced that all Gmail accounts and WhatsApp chats will be permanently DELETED on 31 December if users do not forward this message to 10 people. Th |

## Satire behaviour

RoBERTa and TF-IDF can only output `Real` or `Fake`. Satire therefore
often lands in one of those two boxes. This table shows what every stage
said about the 10 satire items. The full pipeline uses the System 1
satire gate (generic cues + trained classifier) before any truth search.

| ID | Web | RoBERTa | TF-IDF | Full pipeline |
| --- | --- | --- | --- | --- |
| S01 | - (no clear evidence) | Real (94.4%) | Real (53.4%) | Satire (60.0%) |
| S02 | - (no clear evidence) | Real (100.0%) | Real (50.6%) | Satire (80.0%) |
| S03 | - (no clear evidence) | Real (100.0%) | Fake (50.5%) | Satire (80.0%) |
| S04 | - (no clear evidence) | Real (100.0%) | Real (58.6%) | Satire (60.0%) |
| S05 | Real (74.0%) | Real (100.0%) | Fake (51.7%) | Satire (55.0%) |
| S06 | - (no clear evidence) | Real (100.0%) | Real (63.5%) | Satire (64.0%) |
| S07 | - (no clear evidence) | Real (100.0%) | Real (62.2%) | Satire (57.6%) |
| S08 | - (no clear evidence) | Real (100.0%) | Real (51.5%) | Satire (95.0%) |
| S09 | - (no clear evidence) | Real (100.0%) | Real (57.3%) | Real (100.0%) |
| S10 | Fake (93.0%) | Real (99.8%) | Real (59.6%) | Fake (95.0%) |

## Full table

`-` means the stage had no clear answer or failed. Pipeline shows the stage
that decided (`method`). A warning mark means RoBERTa was >= 99.95%
confident and wrong by the scoring above.

| ID | Expected | Web check | RoBERTa | TF-IDF | Full pipeline |
| --- | --- | --- | --- | --- | --- |
| R01 | Real | - (no clear evidence) | Real (100.0%) | Real (56.4%) | Real (100.0%, RoBERTa deep learning) |
| R02 | Real | Real (74.0%) | Real (100.0%) | Fake (54.5%) | Real (74.0%, Live web verification) |
| R03 | Real | - (no clear evidence) | Real (100.0%) | Fake (51.7%) | Real (100.0%, RoBERTa deep learning) |
| R04 | Real | Real (78.0%) | Real (100.0%) | Fake (57.7%) | Real (78.0%, Live web verification) |
| R05 | Real | Real (74.0%) | Real (100.0%) | Real (56.7%) | Real (74.0%, Live web verification) |
| R06 | Real | - (no clear evidence) | Real (100.0%) | Fake (56.7%) | Real (74.0%, Live web verification) |
| R07 | Real | - (no clear evidence) | Real (100.0%) | Fake (54.7%) | Real (100.0%, RoBERTa deep learning) |
| R08 | Real | - (no clear evidence) | Real (100.0%) | Fake (57.7%) | Real (100.0%, RoBERTa deep learning) |
| R09 | Real | Real (82.0%) | Real (100.0%) | Real (52.6%) | Satire (72.7%, System 1 gatekeeper (satire check)) |
| R10 | Real | - (no clear evidence) | Real (100.0%) | Fake (65.3%) | Real (100.0%, RoBERTa deep learning) |
| R11 | Real | - (no clear evidence) | Real (100.0%) | Fake (51.6%) | Real (74.0%, Live web verification) |
| R12 | Real | - (no clear evidence) | Real (100.0%) | Real (51.5%) | Real (100.0%, RoBERTa deep learning) |
| R13 | Real | Real (93.0%) | Real (100.0%) | Real (55.4%) | Real (93.0%, Live web verification) |
| R14 | Real | - (no clear evidence) | Real (100.0%) | Fake (50.7%) | Real (100.0%, RoBERTa deep learning) |
| R15 | Real | - (no clear evidence) | Fake (97.9%) | Fake (52.4%) | Fake (97.9%, RoBERTa deep learning) |
| R16 | Real | Real (74.0%) | Real (99.8%) | Real (52.9%) | Real (74.0%, Live web verification) |
| R17 | Real | - (no clear evidence) | Fake (68.0%) | Real (57.6%) | Fake (68.0%, RoBERTa deep learning) |
| R18 | Real | - (no clear evidence) | Real (100.0%) | Fake (54.4%) | Real (100.0%, RoBERTa deep learning) |
| R19 | Real | - (no clear evidence) | Fake (87.5%) | Fake (52.5%) | Fake (87.5%, RoBERTa deep learning) |
| R20 | Real | - (no clear evidence) | Real (100.0%) | Fake (51.8%) | Real (74.0%, Live web verification) |
| H01 | Fake | - (no clear evidence) | Fake (98.7%) | Real (56.6%) | Fake (98.7%, RoBERTa deep learning) |
| H02 | Fake | - (no clear evidence) | Real (99.5%) | Real (59.8%) | Real (99.5%, RoBERTa deep learning) |
| H03 | Fake | - (no clear evidence) | Fake (81.0%) | Real (57.1%) | Fake (81.0%, RoBERTa deep learning) |
| H04 | Fake | - (no clear evidence) | **WRONG** Real (100.0%) | Real (57.8%) | Real (100.0%, RoBERTa deep learning) |
| H05 | Fake | - (no clear evidence) | Fake (87.8%) | Real (53.8%) | Fake (87.8%, RoBERTa deep learning) |
| H06 | Fake | - (no clear evidence) | Fake (99.5%) | Real (61.5%) | Fake (99.5%, RoBERTa deep learning) |
| H07 | Fake | - (no clear evidence) | Real (99.1%) | Real (65.3%) | Real (99.1%, RoBERTa deep learning) |
| H08 | Fake | - (no clear evidence) | Fake (98.8%) | Real (59.9%) | Fake (98.8%, RoBERTa deep learning) |
| H09 | Fake | - (no clear evidence) | **WRONG** Real (100.0%) | Real (60.9%) | Real (100.0%, RoBERTa deep learning) |
| H10 | Fake | - (no clear evidence) | Fake (99.9%) | Real (58.4%) | Fake (99.9%, RoBERTa deep learning) |
| H11 | Fake | Fake (83.0%) | Fake (99.5%) | Real (59.6%) | Fake (83.0%, Live web verification) |
| H12 | Fake | Real (78.0%) | Real (63.8%) | Real (53.2%) | Real (78.0%, Live web verification) |
| H13 | Fake | - (no clear evidence) | Real (99.5%) | Real (62.6%) | Real (99.5%, RoBERTa deep learning) |
| H14 | Fake | Real (78.0%) | **WRONG** Real (100.0%) | Real (59.9%) | Real (78.0%, Live web verification) |
| H15 | Fake | - (no clear evidence) | Fake (75.7%) | Real (60.8%) | Real (78.0%, Live web verification) |
| H16 | Fake | - (no clear evidence) | **WRONG** Real (100.0%) | Real (56.7%) | Fake (83.0%, Live web verification) |
| H17 | Fake | - (no clear evidence) | Fake (99.9%) | Real (68.3%) | Fake (99.9%, RoBERTa deep learning) |
| H18 | Fake | - (no clear evidence) | **WRONG** Real (100.0%) | Real (53.1%) | Real (100.0%, RoBERTa deep learning) |
| H19 | Fake | Fake (88.0%) | Real (83.1%) | Real (62.3%) | Fake (88.0%, Live web verification) |
| H20 | Fake | Real (74.0%) | Fake (62.5%) | Real (61.1%) | Fake (88.0%, Live web verification) |
| S01 | Satire | - (no clear evidence) | Real (94.4%) | Real (53.4%) | Satire (60.0%, System 1 gatekeeper (satire check)) |
| S02 | Satire | - (no clear evidence) | Real (100.0%) | Real (50.6%) | Satire (80.0%, System 1 gatekeeper (satire check)) |
| S03 | Satire | - (no clear evidence) | Real (100.0%) | Fake (50.5%) | Satire (80.0%, System 1 gatekeeper (satire check)) |
| S04 | Satire | - (no clear evidence) | Real (100.0%) | Real (58.6%) | Satire (60.0%, System 1 gatekeeper (satire check)) |
| S05 | Satire | Real (74.0%) | Real (100.0%) | Fake (51.7%) | Satire (55.0%, System 1 gatekeeper (satire check)) |
| S06 | Satire | - (no clear evidence) | Real (100.0%) | Real (63.5%) | Satire (64.0%, System 1 gatekeeper (satire check)) |
| S07 | Satire | - (no clear evidence) | Real (100.0%) | Real (62.2%) | Satire (57.6%, System 1 gatekeeper (satire check)) |
| S08 | Satire | - (no clear evidence) | Real (100.0%) | Real (51.5%) | Satire (95.0%, System 1 gatekeeper (satire check)) |
| S09 | Satire | - (no clear evidence) | Real (100.0%) | Real (57.3%) | Real (100.0%, RoBERTa deep learning) |
| S10 | Satire | Fake (93.0%) | Real (99.8%) | Real (59.6%) | Fake (95.0%, Live web verification) |

## Notes

- Real items are live RSS titles and summaries from BBC, NPR, The Guardian,
  Al Jazeera, The Hindu and NDTV, collected on 2026-12-18. The source URL
  for each item is in `dataset.jsonl`.
- Hoaxes are text written for this benchmark from recurring, publicly
  debunked WhatsApp forwards and viral claims. They are not real messages
  copied from private chats.
- Satire items are original text written in the style of The Onion,
  Faking News and The Beaverton. They are not copied from those sites.
- The TF-IDF fallback was trained on a 6,000-row sample of the
  GonzaloA/fake_news dataset (`data/news.csv`, 3,000 Real + 3,000 Fake).
  It is a small model and only a fallback.
- The live web stage depends on search results on the day of the run.
  It needs internet and can get rate-limited.
- The full pipeline runs the System 1 gatekeeper (trained satire
  classifier and generic cues), claim-level web check, RoBERTa, TF-IDF
  fallback and a separate clickbait and AI-text signal.
- Held-out satire evaluation is reported separately in
  `benchmark/SATIRE.md`. The satire model was retrained after this run: the
  current model scores R09 at 0.333 (not satire) and flags no real benchmark
  item as satire, with 11 of 12 held-out satire items caught and 0 false
  positives.
- This is a 50-item benchmark, not a scientific test. Use it to find
  failure modes, not to claim an accuracy number.
