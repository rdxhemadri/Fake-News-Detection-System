# Error-rate probe report

> **Not the v1.0 release gate.** Publisher-section labels on a single
> RSS snapshot, not double-annotated. No Fake-news stratum: Fake/Real
> precision and recall come from the supplementary external benchmark.

- Run: `2027-01-02-agent-web-sample60`
- Frozen probe: `benchmark/error_rates/items.jsonl`
- Probe sha256: `657118b8b6f34dcb82c8d520c12c373b0ad0874ffe8da11fe2f55f2aac65fd1d`
- Collected at: 2027-01-02T09:37:34Z
- Items: 60 (news 20, opinion 20, satire 20)
- Run finished: 2027-01-02T10:59:48Z
- Configuration: live web: on · System 2 agent: on (custom/deepseek-v4.1-flash-free, max 4 turns)
- Subset run: seed-42 stratified sample, up to 20 per category; rates cover this subset only.

## Headline rates

| Measure | Rate (Wilson 95% CI) | Count |
| --- | --- | ---: |
| Fake false-positive rate on news + opinion | 20.0% (10.5–34.8%) | 8/40 |
| Satire false-positive rate on news + opinion | 15.0% (7.1–29.1%) | 6/40 |
| Abstention/error rate on news + opinion | 27.5% (16.1–42.8%) | 11/40 |
| Satire recall (Satire labelled on satire) | 70.0% (48.1–85.5%) | 14/20 |
| Satire labelled Fake | 25.0% (11.2–46.9%) | 5/20 |
| Satire precision (all predicted Satire) | 70.0% (48.1–85.5%) | 14/20 |

## By category

| Category | N | Real | Fake | Satire | Unknown/Error | Fake rate | Satire rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| news | 20 | 8 | 1 | 4 | 7 | 5.0% (0.9–23.6%) | 20.0% (8.1–41.6%) |
| opinion | 20 | 7 | 7 | 2 | 4 | 35.0% (18.1–56.7%) | 10.0% (2.8–30.1%) |
| satire | 20 | 1 | 5 | 14 | 0 | 25.0% (11.2–46.9%) | 70.0% (48.1–85.5%) |

## Satire detection (positive class = Satire)

| Metric | Value |
| --- | ---: |
| True positive | 14 |
| False positive (news/opinion predicted Satire) | 6 |
| False negative (satire not predicted Satire) | 6 |
| True negative | 34 |
| Precision | 70.0% |
| Recall | 70.0% |
| F1 | 70.0% |

Confusion naming above follows the positive class Satire:
TP = satire labelled Satire, FP = news/opinion labelled Satire,
FN = satire not labelled Satire (including Unknown/Error),
TN = news/opinion labelled anything else.

## By source

| Source | Category | N | Real | Fake | Satire | Unknown/Error | Fake rate | Satire rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bbc_news | news | 9 | 3 | 0 | 3 | 3 | 0.0% (0.0–29.9%) | 33.3% (12.1–64.6%) |
| clickhole | satire | 7 | 0 | 5 | 2 | 0 | 71.4% (35.9–91.8%) | 28.6% (8.2–64.1%) |
| nyt_opinion | opinion | 4 | 1 | 3 | 0 | 0 | 75.0% (30.1–95.4%) | 0.0% (0.0–49.0%) |
| the_beaverton | satire | 4 | 0 | 0 | 4 | 0 | 0.0% (0.0–49.0%) | 100.0% (51.0–100.0%) |
| the_chaser | satire | 4 | 1 | 0 | 3 | 0 | 0.0% (0.0–49.0%) | 75.0% (30.1–95.4%) |
| the_conversation | news | 7 | 4 | 1 | 1 | 1 | 14.3% (2.6–51.3%) | 14.3% (2.6–51.3%) |
| the_hindu_columns | opinion | 4 | 0 | 3 | 1 | 0 | 75.0% (30.1–95.4%) | 25.0% (4.6–69.9%) |
| the_hindu_editorial | opinion | 7 | 4 | 1 | 1 | 1 | 14.3% (2.6–51.3%) | 14.3% (2.6–51.3%) |
| the_hindu_national | news | 4 | 1 | 0 | 0 | 3 | 0.0% (0.0–49.0%) | 0.0% (0.0–49.0%) |
| the_hindu_opinion | opinion | 5 | 2 | 0 | 0 | 3 | 0.0% (0.0–43.5%) | 0.0% (0.0–43.5%) |
| the_onion | satire | 5 | 0 | 0 | 5 | 0 | 0.0% (0.0–43.5%) | 100.0% (56.5–100.0%) |

## Label and method paths

| Label | Count |
| --- | ---: |
| Real | 16 |
| Fake | 13 |
| Satire | 20 |
| Unknown | 11 |
| Error | 0 |

| Method | Count |
| --- | ---: |
| Live web verification | 4 |
| RoBERTa deep learning | 15 |
| System 1 gatekeeper (satire check) | 16 |
| System 2 agent (deepseek-v4.1-flash-free) | 25 |

## Error examples

### Fake on news/opinion (false positives): 8

| ID | Source | Label | Conf | Method | Title | Reason |
| --- | --- | --- | ---: | --- | --- | --- |
| ERR-NEWS-037 | the_conversation | Fake | 99.1 | RoBERTa deep learning | From praise-singers to hypemen: how Nigeria turned flattery into a business | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-040 | the_hindu_editorial | Fake | 99.2 | RoBERTa deep learning | Chill and fog: On the winter session of Parliament | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-042 | the_hindu_columns | Fake | 100.0 | RoBERTa deep learning | Madam Sir: How ‘Babita Singh Reporting’ shows the balancing act of women cops | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-044 | the_hindu_columns | Fake | 99.8 | RoBERTa deep learning | Column by Devdutt Pattanaik | The betel leaf’s Indian makeover | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-046 | the_hindu_columns | Fake | 94.2 | RoBERTa deep learning | Live-in relationships in India: Is marriage still the endgame? | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-058 | nyt_opinion | Fake | 100.0 | RoBERTa deep learning | Trump’s Attack on Cuba Is Illegal and Undisciplined | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-059 | nyt_opinion | Fake | 100.0 | RoBERTa deep learning | We Already Know How to Open Cuba | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-060 | nyt_opinion | Fake | 100.0 | RoBERTa deep learning | Trump’s Strikes on Cuba Are a Cold War Trap | The language model found wording and structure that are typical of misinformation. |

### Satire on news/opinion (false positives): 6

| ID | Source | Label | Conf | Method | Title | Reason |
| --- | --- | --- | ---: | --- | --- | --- |
| ERR-NEWS-001 | bbc_news | Satire | 75.6 | System 1 gatekeeper (satire check) | Five-year-old boy dies in parents' arms after developing sepsis | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-023 | bbc_news | Satire | 72.4 | System 1 gatekeeper (satire check) | Nigel Farage marries long-term partner Laure Ferrari | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-030 | bbc_news | Satire | 66.8 | System 1 gatekeeper (satire check) | Leeds beat struggling Everton to jump into top four | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-049 | the_conversation | Satire | 65.6 | System 1 gatekeeper (satire check) | In 2027, space agencies are preparing for space exploration that prioritizes pe… | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-OP-037 | the_hindu_editorial | Satire | 52.4 | System 1 gatekeeper (satire check) | Coming of age: on the three GST amendment Bills | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-OP-043 | the_hindu_columns | Satire | 90.4 | System 1 gatekeeper (satire check) | Column by Devdutt Pattanaik | Who made Hinduism vegetarian? | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |

### Satire not labelled Satire (misses): 6

| ID | Source | Label | Conf | Method | Title | Reason |
| --- | --- | --- | ---: | --- | --- | --- |
| ERR-SAT-029 | the_chaser | Real | 100.0 | RoBERTa deep learning | Millions impacted after Lil’ Susie’s Lemonade is hacked | The language model found wording and structure that are typical of factual reporting. |
| ERR-SAT-031 | clickhole | Fake | 100.0 | RoBERTa deep learning | CORRECTION: Grandma Just Died | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-034 | clickhole | Fake | 100.0 | RoBERTa deep learning | Did ‘Sesame Street’ Go Too Far When A Scientist Vivisected Grover And Used What… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-035 | clickhole | Fake | 100.0 | RoBERTa deep learning | God Help This Generation: Kids Are Asking ChatGPT What Windshield Wiper Fluid T… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-038 | clickhole | Fake | 100.0 | RoBERTa deep learning | Not Buying It Anymore: Every Family Gathering For The Past 9 Years Has Been Fra… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-039 | clickhole | Fake | 100.0 | RoBERTa deep learning | An Amazing Gift: This Man Can Point Out What’s Problematic About Even The Most… | The language model found wording and structure that are typical of misinformation. |

## Run configuration

```json
{
  "mode": "run-detector",
  "web": true,
  "agent": {
    "max_turns": 4,
    "max_retries": 2,
    "escalate_without_evidence": true,
    "provider": "custom",
    "model": "deepseek-v4.1-flash-free",
    "base_url": "http://172.18.0.1:8080/v1",
    "api_mode": "chat_completions",
    "key_configured": true
  },
  "offline": false,
  "subset": true,
  "selected_ids": [
    "ERR-NEWS-001",
    "ERR-NEWS-005",
    "ERR-NEWS-009",
    "ERR-NEWS-017",
    "ERR-NEWS-019",
    "ERR-NEWS-023",
    "ERR-NEWS-024",
    "ERR-NEWS-027",
    "ERR-NEWS-030",
    "ERR-NEWS-033",
    "ERR-NEWS-037",
    "ERR-NEWS-039",
    "ERR-NEWS-041",
    "ERR-NEWS-049",
    "ERR-NEWS-053",
    "ERR-NEWS-058",
    "ERR-NEWS-062",
    "ERR-NEWS-067",
    "ERR-NEWS-075",
    "ERR-NEWS-076",
    "ERR-OP-003",
    "ERR-OP-007",
    "ERR-OP-016",
    "ERR-OP-018",
    "ERR-OP-019",
    "ERR-OP-027",
    "ERR-OP-028",
    "ERR-OP-035",
    "ERR-OP-036",
    "ERR-OP-037",
    "ERR-OP-039",
    "ERR-OP-040",
    "ERR-OP-042",
    "ERR-OP-043",
    "ERR-OP-044",
    "ERR-OP-046",
    "ERR-OP-054",
    "ERR-OP-058",
    "ERR-OP-059",
    "ERR-OP-060",
    "ERR-SAT-001",
    "ERR-SAT-002",
    "ERR-SAT-003",
    "ERR-SAT-008",
    "ERR-SAT-009",
    "ERR-SAT-012",
    "ERR-SAT-016",
    "ERR-SAT-017",
    "ERR-SAT-018",
    "ERR-SAT-021",
    "ERR-SAT-022",
    "ERR-SAT-028",
    "ERR-SAT-029",
    "ERR-SAT-031",
    "ERR-SAT-034",
    "ERR-SAT-035",
    "ERR-SAT-036",
    "ERR-SAT-037",
    "ERR-SAT-038",
    "ERR-SAT-039"
  ],
  "sample_per_category": 20,
  "sample_seed": 42,
  "resumed_predictions": 11,
  "dataset_sha256": "657118b8b6f34dcb82c8d520c12c373b0ad0874ffe8da11fe2f55f2aac65fd1d",
  "started_at": "2027-01-02T10:34:29Z",
  "finished_at": "2027-01-02T10:59:48Z",
  "note": "Frozen error-rate probe run; not the v1.0 release gate.",
  "models": {
    "fnd_version": "0.3.0",
    "python": "3.14.10",
    "platform": "Linux-7.4.0-1-omarchy-x86_64-with-glibc2.44",
    "transformer_model": "hamzab/roberta-fake-news-classification",
    "transformer_enabled": true,
    "nli_enabled": true,
    "nli_model": "cross-encoder/nli-deberta-v3-xsmall",
    "multilingual_enabled": true,
    "multilingual_nli_model": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    "multilingual_transformer_model": "none",
    "multilingual_transformer_english": false,
    "multilingual_transformer_temperature": 0.0,
    "satire_transformer_model": "none",
    "web_check": true,
    "offline": false,
    "hf_offline": true,
    "ai_check": false,
    "legacy_enabled": false,
    "agent_enabled": true,
    "agent": {
      "max_turns": 4,
      "max_retries": 2,
      "escalate_without_evidence": true,
      "provider": "custom",
      "model": "deepseek-v4.1-flash-free",
      "base_url": "http://172.18.0.1:8080/v1",
      "api_mode": "chat_completions",
      "key_configured": true
    },
    "run_started_at": "2027-01-02T10:34:29Z"
  }
}
```

## Honest limits

- The Onion headlines appear in the public News Headlines Dataset used to train the satire models; the other satire feeds are unseen publications, and all items are current 2027 feed entries.
- Opinion is legitimate non-fake content; a Fake label on it is a false positive, but it is not a factual claim that should be rated Real or Fake in journalism.
- The Conversation items are CC BY-ND 4.0; other items are RSS metadata under publisher copyright, included for attributed non-commercial evaluation with takedown on request.
- Small per-source quotas mean per-source rates are noisy; aggregate rates and Wilson intervals are the primary reporting level.

## Latency

- Mean: 31498.05 ms · p50: 34558.6 ms · p95: 75902.05 ms · total: 1889882.9 ms
- Cost: $0 in this run for the local cached models and the configured free/self-hosted model brain; no paid API was called. Check your provider's pricing before using a paid model.
