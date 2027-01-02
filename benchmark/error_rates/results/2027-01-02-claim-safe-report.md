# Error-rate probe report

> **Not the v1.0 release gate.** Publisher-section labels on a single
> RSS snapshot, not double-annotated. No Fake-news stratum: Fake/Real
> precision and recall come from the supplementary external benchmark.

- Run: `2027-01-02-claim-safe`
- Frozen probe: `benchmark/error_rates/items.jsonl`
- Probe sha256: `657118b8b6f34dcb82c8d520c12c373b0ad0874ffe8da11fe2f55f2aac65fd1d`
- Collected at: 2027-01-02T09:37:34Z
- Items: 180 (news 80, opinion 60, satire 40)
- Run finished: 2027-01-02T09:37:52Z
- Configuration: live web: off · System 2 agent: off

## Headline rates

| Measure | Rate (Wilson 95% CI) | Count |
| --- | --- | ---: |
| Fake false-positive rate on news + opinion | 60.0% (51.7–67.7%) | 84/140 |
| Satire false-positive rate on news + opinion | 3.6% (1.5–8.1%) | 5/140 |
| Abstention/error rate on news + opinion | 0.0% (0.0–2.7%) | 0/140 |
| Satire recall (Satire labelled on satire) | 45.0% (30.7–60.2%) | 18/40 |
| Satire labelled Fake | 45.0% (30.7–60.2%) | 18/40 |
| Satire precision (all predicted Satire) | 78.3% (58.1–90.3%) | 18/23 |

## By category

| Category | N | Real | Fake | Satire | Unknown/Error | Fake rate | Satire rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| news | 80 | 24 | 53 | 3 | 0 | 66.2% (55.4–75.6%) | 3.8% (1.3–10.4%) |
| opinion | 60 | 27 | 31 | 2 | 0 | 51.7% (39.3–63.8%) | 3.3% (0.9–11.4%) |
| satire | 40 | 4 | 18 | 18 | 0 | 45.0% (30.7–60.2%) | 45.0% (30.7–60.2%) |

## Satire detection (positive class = Satire)

| Metric | Value |
| --- | ---: |
| True positive | 18 |
| False positive (news/opinion predicted Satire) | 5 |
| False negative (satire not predicted Satire) | 22 |
| True negative | 135 |
| Precision | 78.3% |
| Recall | 45.0% |
| F1 | 57.1% |

Confusion naming above follows the positive class Satire:
TP = satire labelled Satire, FP = news/opinion labelled Satire,
FN = satire not labelled Satire (including Unknown/Error),
TN = news/opinion labelled anything else.

## By source

| Source | Category | N | Real | Fake | Satire | Unknown/Error | Fake rate | Satire rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bbc_news | news | 30 | 5 | 25 | 0 | 0 | 83.3% (66.4–92.7%) | 0.0% (0.0–11.3%) |
| clickhole | satire | 10 | 0 | 10 | 0 | 0 | 100.0% (72.2–100.0%) | 0.0% (0.0–27.8%) |
| nyt_opinion | opinion | 10 | 1 | 9 | 0 | 0 | 90.0% (59.6–98.2%) | 0.0% (0.0–27.8%) |
| the_beaverton | satire | 10 | 0 | 0 | 10 | 0 | 0.0% (0.0–27.8%) | 100.0% (72.2–100.0%) |
| the_chaser | satire | 10 | 2 | 5 | 3 | 0 | 50.0% (23.7–76.3%) | 30.0% (10.8–60.3%) |
| the_conversation | news | 30 | 10 | 19 | 1 | 0 | 63.3% (45.5–78.1%) | 3.3% (0.6–16.7%) |
| the_hindu_columns | opinion | 10 | 2 | 8 | 0 | 0 | 80.0% (49.0–94.3%) | 0.0% (0.0–27.8%) |
| the_hindu_editorial | opinion | 20 | 13 | 6 | 1 | 0 | 30.0% (14.5–51.9%) | 5.0% (0.9–23.6%) |
| the_hindu_national | news | 20 | 9 | 9 | 2 | 0 | 45.0% (25.8–65.8%) | 10.0% (2.8–30.1%) |
| the_hindu_opinion | opinion | 20 | 11 | 8 | 1 | 0 | 40.0% (21.9–61.3%) | 5.0% (0.9–23.6%) |
| the_onion | satire | 10 | 2 | 3 | 5 | 0 | 30.0% (10.8–60.3%) | 50.0% (23.7–76.3%) |

## Label and method paths

| Label | Count |
| --- | ---: |
| Real | 55 |
| Fake | 102 |
| Satire | 23 |
| Unknown | 0 |
| Error | 0 |

| Method | Count |
| --- | ---: |
| Multilingual transformer | 157 |
| System 1 gatekeeper (satire check) | 23 |

## Error examples

### Fake on news/opinion (false positives): 84

| ID | Source | Label | Conf | Method | Title | Reason |
| --- | --- | --- | ---: | --- | --- | --- |
| ERR-NEWS-001 | bbc_news | Fake | 93.7 | Multilingual transformer | Five-year-old boy dies in parents' arms after developing sepsis | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-002 | bbc_news | Fake | 97.6 | Multilingual transformer | Arrests after 52 dogs stolen from research site | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-003 | bbc_news | Fake | 71.1 | Multilingual transformer | The Papers: 'Nigel weds in secret' and 'Power struggle over oil' | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-004 | bbc_news | Fake | 52.9 | Multilingual transformer | What we know about US and Israel's latest strikes on Iran | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-005 | bbc_news | Fake | 73.7 | Multilingual transformer | Jason Manford hosts a spectacular celebration of musical theatre | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-006 | bbc_news | Fake | 58.0 | Multilingual transformer | 'I'm a dreamer' - Fabregas' rise from Arsenal teenager to exciting coach | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-007 | bbc_news | Fake | 76.9 | Multilingual transformer | Analysis: Trump reignites Iran war and readies for fight with Congress | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-008 | bbc_news | Fake | 68.6 | Multilingual transformer | Download now | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-009 | bbc_news | Fake | 87.7 | Multilingual transformer | My family received death threats - Calvert-Lewin | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-011 | bbc_news | Fake | 75.8 | Multilingual transformer | 'Elbows up': How Carney's Canada is pushing back against Trump | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-012 | bbc_news | Fake | 83.2 | Multilingual transformer | Paul Mescal and Denzel Washington star in Ridley Scott’s epic sequel | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-013 | bbc_news | Fake | 74.2 | Multilingual transformer | Raducanu helps GB win on her return from injury | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-014 | bbc_news | Fake | 92.4 | Multilingual transformer | Truck explosion in New York City injures eight people | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-017 | bbc_news | Fake | 61.3 | Multilingual transformer | Storm Eric brings snow and ice for parts of the UK | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-018 | bbc_news | Fake | 67.1 | Multilingual transformer | Will I get the £100 energy payment and when will I receive it? | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-019 | bbc_news | Fake | 73.8 | Multilingual transformer | The sidearm men - meet England's secret weapons | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-020 | bbc_news | Fake | 80.9 | Multilingual transformer | Burnham urged alternative to Iran strikes in Trump call, No 10 says | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-021 | bbc_news | Fake | 97.3 | Multilingual transformer | Inside the Havana shipyard targeted by US strikes | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-022 | bbc_news | Fake | 53.7 | Multilingual transformer | Can the food we eat boost our mood? | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-023 | bbc_news | Fake | 82.0 | Multilingual transformer | Nigel Farage marries long-term partner Laure Ferrari | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-024 | bbc_news | Fake | 62.1 | Multilingual transformer | Traitors series 5 reviews: 'A delightfully chaotic start' but is novelty 'weari… | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-025 | bbc_news | Fake | 56.7 | Multilingual transformer | We're hearing sirens and seeing flares: BBC reporter in Jerusalem | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-026 | bbc_news | Fake | 89.2 | Multilingual transformer | Moyes 'knows Everton DNA' - but can he stop their slump? | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-027 | bbc_news | Fake | 95.9 | Multilingual transformer | Pine martens spotted in Glasgow as species recovers from near extinction | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-028 | bbc_news | Fake | 63.7 | Multilingual transformer | Myanmar rings in new year with Rain, the biggest K-pop act to perform since the… | The multilingual language model found wording and structure that are typical of misinformation. |
| … | | | | | | +59 more in predictions JSONL |

### Satire on news/opinion (false positives): 5

| ID | Source | Label | Conf | Method | Title | Reason |
| --- | --- | --- | ---: | --- | --- | --- |
| ERR-NEWS-035 | the_conversation | Satire | 56.8 | System 1 gatekeeper (satire check) | Are you cheering them on or driving them crazy? How to support someone’s goals… | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-061 | the_hindu_national | Satire | 71.8 | System 1 gatekeeper (satire check) | High Court revives 1988 case against Rajasthan BJP president, 28 others | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-068 | the_hindu_national | Satire | 95.0 | System 1 gatekeeper (satire check) | BMRDA launches app to verify approved layouts, plots before purchase | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-OP-008 | the_hindu_opinion | Satire | 95.0 | System 1 gatekeeper (satire check) | Reflections on women’s reservation | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-OP-026 | the_hindu_editorial | Satire | 57.9 | System 1 gatekeeper (satire check) | Ports in a storm: on Sagarmala 2.0 | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |

### Satire not labelled Satire (misses): 22

| ID | Source | Label | Conf | Method | Title | Reason |
| --- | --- | --- | ---: | --- | --- | --- |
| ERR-SAT-001 | the_onion | Fake | 67.9 | Multilingual transformer | Pros And Cons Of Fossil Fuels | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-004 | the_onion | Real | 57.9 | Multilingual transformer | Trump Demands Cuba Explain Why He Just Bombed Them | The multilingual language model found wording and structure that are typical of factual reporting. |
| ERR-SAT-005 | the_onion | Fake | 58.0 | Multilingual transformer | Americans Make New Year’s Resolutions | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-006 | the_onion | Real | 54.1 | Multilingual transformer | Woman Locked Out Of Parents’ HBO Figures She Might As Well Hop On ‘Harry Potter… | The multilingual language model found wording and structure that are typical of factual reporting. |
| ERR-SAT-010 | the_onion | Fake | 93.4 | Multilingual transformer | Tips For Taking Care Of Your Cat | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-021 | the_chaser | Real | 90.4 | Multilingual transformer | Drownings spike as Jess Wilson removes all red and yellow flags | The multilingual language model found wording and structure that are typical of factual reporting. |
| ERR-SAT-022 | the_chaser | Fake | 72.1 | Multilingual transformer | Sydney to Hobart interrupted by drowning streaker | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-023 | the_chaser | Fake | 73.4 | Multilingual transformer | Trump vetoes Santa’s Naughty and Nice list | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-024 | the_chaser | Fake | 75.9 | Multilingual transformer | Cummins seriously considering ducking to Bunnings this morning | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-028 | the_chaser | Real | 52.4 | Multilingual transformer | Christmas cancelled after data breach hits Santa’s naughty and nice list | The multilingual language model found wording and structure that are typical of factual reporting. |
| ERR-SAT-029 | the_chaser | Fake | 84.5 | Multilingual transformer | Millions impacted after Lil’ Susie’s Lemonade is hacked | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-030 | the_chaser | Fake | 52.2 | Multilingual transformer | Pauline defends giving beer to big clumsy animal, “Barnaby was really thirsty” | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-031 | clickhole | Fake | 86.1 | Multilingual transformer | CORRECTION: Grandma Just Died | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-032 | clickhole | Fake | 93.2 | Multilingual transformer | The Abysmal State Of America’s Schools: This Teacher Has To Demonstrate Condom… | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-033 | clickhole | Fake | 85.4 | Multilingual transformer | Hard To Watch: President Trump Has Started Waving Like He’s Deboarding Air Forc… | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-034 | clickhole | Fake | 56.7 | Multilingual transformer | Did ‘Sesame Street’ Go Too Far When A Scientist Vivisected Grover And Used What… | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-035 | clickhole | Fake | 88.3 | Multilingual transformer | God Help This Generation: Kids Are Asking ChatGPT What Windshield Wiper Fluid T… | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-036 | clickhole | Fake | 68.8 | Multilingual transformer | Compassionate Innovation: This Shelter Is Increasing Pet Adoptions By Claiming… | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-037 | clickhole | Fake | 74.2 | Multilingual transformer | Never A Dull Moment: Grandma Somehow Got Mixed In With The Thanksgiving Leftove… | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-038 | clickhole | Fake | 57.9 | Multilingual transformer | Not Buying It Anymore: Every Family Gathering For The Past 9 Years Has Been Fra… | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-039 | clickhole | Fake | 79.2 | Multilingual transformer | An Amazing Gift: This Man Can Point Out What’s Problematic About Even The Most… | The multilingual language model found wording and structure that are typical of misinformation. |
| ERR-SAT-040 | clickhole | Fake | 87.6 | Multilingual transformer | Heartbreaking: This Man Who Just Accidentally Walked In The Background Of A Tik… | The multilingual language model found wording and structure that are typical of misinformation. |

## Run configuration

```json
{
  "mode": "run-detector",
  "web": false,
  "agent": null,
  "offline": false,
  "subset": false,
  "selected_ids": null,
  "sample_per_category": null,
  "sample_seed": null,
  "resumed_predictions": 0,
  "dataset_sha256": "657118b8b6f34dcb82c8d520c12c373b0ad0874ffe8da11fe2f55f2aac65fd1d",
  "started_at": "2027-01-02T09:37:49Z",
  "finished_at": "2027-01-02T09:37:52Z",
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
    "multilingual_transformer_model": ".cache/multilingual-verdict",
    "multilingual_transformer_english": true,
    "multilingual_transformer_temperature": 0.0,
    "satire_transformer_model": ".cache/satire-transformer",
    "web_check": false,
    "offline": false,
    "hf_offline": true,
    "ai_check": false,
    "legacy_enabled": false,
    "agent_enabled": false,
    "agent": null,
    "run_started_at": "2027-01-02T09:37:49Z"
  }
}
```

## Honest limits

- The Onion headlines appear in the public News Headlines Dataset used to train the satire models; the other satire feeds are unseen publications, and all items are current 2027 feed entries.
- Opinion is legitimate non-fake content; a Fake label on it is a false positive, but it is not a factual claim that should be rated Real or Fake in journalism.
- The Conversation items are CC BY-ND 4.0; other items are RSS metadata under publisher copyright, included for attributed non-commercial evaluation with takedown on request.
- Small per-source quotas mean per-source rates are noisy; aggregate rates and Wilson intervals are the primary reporting level.

## Latency

- Mean: 19.55 ms · p50: 7.14 ms · p95: 10.9 ms · total: 3519.19 ms
- Cost: $0 for this local configuration; no paid API is called.
