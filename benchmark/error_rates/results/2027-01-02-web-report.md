# Error-rate probe report

> **Not the v1.0 release gate.** Publisher-section labels on a single
> RSS snapshot, not double-annotated. No Fake-news stratum: Fake/Real
> precision and recall come from the supplementary external benchmark.

- Run: `2027-01-02-web`
- Frozen probe: `benchmark/error_rates/items.jsonl`
- Probe sha256: `657118b8b6f34dcb82c8d520c12c373b0ad0874ffe8da11fe2f55f2aac65fd1d`
- Collected at: 2027-01-02T09:37:34Z
- Items: 180 (news 80, opinion 60, satire 40)
- Run finished: 2027-01-02T09:47:19Z
- Configuration: live web: on · System 2 agent: off

## Headline rates

| Measure | Rate (Wilson 95% CI) | Count |
| --- | --- | ---: |
| Fake false-positive rate on news + opinion | 26.4% (19.8–34.3%) | 37/140 |
| Satire false-positive rate on news + opinion | 8.6% (5.0–14.4%) | 12/140 |
| Abstention/error rate on news + opinion | 0.0% (0.0–2.7%) | 0/140 |
| Satire recall (Satire labelled on satire) | 45.0% (30.7–60.2%) | 18/40 |
| Satire labelled Fake | 47.5% (32.9–62.5%) | 19/40 |
| Satire precision (all predicted Satire) | 60.0% (42.3–75.4%) | 18/30 |

## By category

| Category | N | Real | Fake | Satire | Unknown/Error | Fake rate | Satire rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| news | 80 | 53 | 20 | 7 | 0 | 25.0% (16.8–35.5%) | 8.8% (4.3–17.0%) |
| opinion | 60 | 38 | 17 | 5 | 0 | 28.3% (18.5–40.8%) | 8.3% (3.6–18.1%) |
| satire | 40 | 3 | 19 | 18 | 0 | 47.5% (32.9–62.5%) | 45.0% (30.7–60.2%) |

## Satire detection (positive class = Satire)

| Metric | Value |
| --- | ---: |
| True positive | 18 |
| False positive (news/opinion predicted Satire) | 12 |
| False negative (satire not predicted Satire) | 22 |
| True negative | 128 |
| Precision | 60.0% |
| Recall | 45.0% |
| F1 | 51.4% |

Confusion naming above follows the positive class Satire:
TP = satire labelled Satire, FP = news/opinion labelled Satire,
FN = satire not labelled Satire (including Unknown/Error),
TN = news/opinion labelled anything else.

## By source

| Source | Category | N | Real | Fake | Satire | Unknown/Error | Fake rate | Satire rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bbc_news | news | 30 | 24 | 3 | 3 | 0 | 10.0% (3.5–25.6%) | 10.0% (3.5–25.6%) |
| clickhole | satire | 10 | 0 | 8 | 2 | 0 | 80.0% (49.0–94.3%) | 20.0% (5.7–51.0%) |
| nyt_opinion | opinion | 10 | 5 | 5 | 0 | 0 | 50.0% (23.7–76.3%) | 0.0% (0.0–27.8%) |
| the_beaverton | satire | 10 | 0 | 0 | 10 | 0 | 0.0% (0.0–27.8%) | 100.0% (72.2–100.0%) |
| the_chaser | satire | 10 | 3 | 6 | 1 | 0 | 60.0% (31.3–83.2%) | 10.0% (1.8–40.4%) |
| the_conversation | news | 30 | 11 | 16 | 3 | 0 | 53.3% (36.1–69.8%) | 10.0% (3.5–25.6%) |
| the_hindu_columns | opinion | 10 | 3 | 5 | 2 | 0 | 50.0% (23.7–76.3%) | 20.0% (5.7–51.0%) |
| the_hindu_editorial | opinion | 20 | 14 | 4 | 2 | 0 | 20.0% (8.1–41.6%) | 10.0% (2.8–30.1%) |
| the_hindu_national | news | 20 | 18 | 1 | 1 | 0 | 5.0% (0.9–23.6%) | 5.0% (0.9–23.6%) |
| the_hindu_opinion | opinion | 20 | 16 | 3 | 1 | 0 | 15.0% (5.2–36.0%) | 5.0% (0.9–23.6%) |
| the_onion | satire | 10 | 0 | 5 | 5 | 0 | 50.0% (23.7–76.3%) | 50.0% (23.7–76.3%) |

## Label and method paths

| Label | Count |
| --- | ---: |
| Real | 94 |
| Fake | 56 |
| Satire | 30 |
| Unknown | 0 |
| Error | 0 |

| Method | Count |
| --- | ---: |
| Live web verification | 35 |
| RoBERTa deep learning | 115 |
| System 1 gatekeeper (satire check) | 30 |

## Error examples

### Fake on news/opinion (false positives): 37

| ID | Source | Label | Conf | Method | Title | Reason |
| --- | --- | --- | ---: | --- | --- | --- |
| ERR-NEWS-008 | bbc_news | Fake | 63.6 | RoBERTa deep learning | Download now | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-010 | bbc_news | Fake | 74.6 | RoBERTa deep learning | From call centre to composing music for Minecraft | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-012 | bbc_news | Fake | 100.0 | RoBERTa deep learning | Paul Mescal and Denzel Washington star in Ridley Scott’s epic sequel | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-032 | the_conversation | Fake | 99.9 | RoBERTa deep learning | Leaking urine when exercising is seen as a ‘fact of life’ for many women. It do… | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-033 | the_conversation | Fake | 92.9 | RoBERTa deep learning | Lagos and Nairobi are emerging fashion cities. Where do designers find their in… | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-035 | the_conversation | Fake | 100.0 | RoBERTa deep learning | Are you cheering them on or driving them crazy? How to support someone’s goals… | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-037 | the_conversation | Fake | 99.1 | RoBERTa deep learning | From praise-singers to hypemen: how Nigeria turned flattery into a business | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-040 | the_conversation | Fake | 65.0 | RoBERTa deep learning | The Constitution’s framers all agreed on one thing: A president shouldn’t have… | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-041 | the_conversation | Fake | 99.9 | RoBERTa deep learning | Is it possible to slow or reverse aging? When it comes to your heart, the answe… | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-042 | the_conversation | Fake | 99.9 | RoBERTa deep learning | How can you start collecting art? An artist’s tips for curating your own home c… | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-044 | the_conversation | Fake | 100.0 | RoBERTa deep learning | I’m a weight loss doctor, and here are 5 myths I wish my patients would ignore… | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-046 | the_conversation | Fake | 100.0 | RoBERTa deep learning | Can a bellbird really kill a gum tree? Amazingly, the answer is yes (with some… | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-050 | the_conversation | Fake | 100.0 | RoBERTa deep learning | How long will I live, doc? AI may one day tell you | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-051 | the_conversation | Fake | 92.4 | RoBERTa deep learning | When should you ring your bike bell? | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-055 | the_conversation | Fake | 99.6 | RoBERTa deep learning | Is AI good for our mental health or making it worse? | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-056 | the_conversation | Fake | 100.0 | RoBERTa deep learning | The medium is the monster: how the video tape became a trope of the horror genre | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-058 | the_conversation | Fake | 99.9 | RoBERTa deep learning | Why some people think a Brazilian made the first powered flight instead of the… | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-059 | the_conversation | Fake | 99.8 | RoBERTa deep learning | How AI fake news can shape our health system – if we let it | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-060 | the_conversation | Fake | 100.0 | RoBERTa deep learning | Australia’s first bushranger was a Black convict. Why isn’t he part of the lege… | The language model found wording and structure that are typical of misinformation. |
| ERR-NEWS-071 | the_hindu_national | Fake | 99.8 | RoBERTa deep learning | 22 streets in Perambur, Vyasarpadi to get a ₹42-cr. makeover in six months | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-007 | the_hindu_opinion | Fake | 70.7 | RoBERTa deep learning | A cow protection Bill that misses the bigger picture | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-008 | the_hindu_opinion | Fake | 93.8 | RoBERTa deep learning | Reflections on women’s reservation | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-012 | the_hindu_opinion | Fake | 99.0 | RoBERTa deep learning | A watershed moment and a spring of hope | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-023 | the_hindu_editorial | Fake | 85.9 | RoBERTa deep learning | Sealed cover-up: on the Court and the 2025 Air India crash investigation | The language model found wording and structure that are typical of misinformation. |
| ERR-OP-031 | the_hindu_editorial | Fake | 99.9 | RoBERTa deep learning | Competent care: On the High Court and the Maharashtra homoeopathic (Amendment)… | The language model found wording and structure that are typical of misinformation. |
| … | | | | | | +12 more in predictions JSONL |

### Satire on news/opinion (false positives): 12

| ID | Source | Label | Conf | Method | Title | Reason |
| --- | --- | --- | ---: | --- | --- | --- |
| ERR-NEWS-001 | bbc_news | Satire | 75.6 | System 1 gatekeeper (satire check) | Five-year-old boy dies in parents' arms after developing sepsis | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-023 | bbc_news | Satire | 72.4 | System 1 gatekeeper (satire check) | Nigel Farage marries long-term partner Laure Ferrari | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-030 | bbc_news | Satire | 66.8 | System 1 gatekeeper (satire check) | Leeds beat struggling Everton to jump into top four | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-036 | the_conversation | Satire | 51.4 | System 1 gatekeeper (satire check) | AI reached new heights last year. Here are 4 expert predictions for what will h… | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-049 | the_conversation | Satire | 65.6 | System 1 gatekeeper (satire check) | In 2027, space agencies are preparing for space exploration that prioritizes pe… | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-057 | the_conversation | Satire | 73.6 | System 1 gatekeeper (satire check) | How a word for loneliness became a rallying point for misogyny | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-NEWS-079 | the_hindu_national | Satire | 52.8 | System 1 gatekeeper (satire check) | 2 security guards injured in 'explosion' at cultural institute in Patna | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-OP-001 | the_hindu_opinion | Satire | 65.2 | System 1 gatekeeper (satire check) | In praise of imperfection | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-OP-021 | the_hindu_editorial | Satire | 55.0 | System 1 gatekeeper (satire check) | Selection bias: J&K Assembly and Lieutenant Governor’s nominations | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-OP-037 | the_hindu_editorial | Satire | 52.4 | System 1 gatekeeper (satire check) | Coming of age: on the three GST amendment Bills | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-OP-043 | the_hindu_columns | Satire | 90.4 | System 1 gatekeeper (satire check) | Column by Devdutt Pattanaik | Who made Hinduism vegetarian? | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |
| ERR-OP-047 | the_hindu_columns | Satire | 91.3 | System 1 gatekeeper (satire check) | Satire | Going to Jantar Mantar | The text looks like satire or parody. Satire is not a factual claim, so the app does not label it Real or Fake. |

### Satire not labelled Satire (misses): 22

| ID | Source | Label | Conf | Method | Title | Reason |
| --- | --- | --- | ---: | --- | --- | --- |
| ERR-SAT-003 | the_onion | Fake | 100.0 | RoBERTa deep learning | ‘You Have Been Divinely Blessed’ Says Pope Covering For New Dog Peeing On Worsh… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-004 | the_onion | Fake | 100.0 | RoBERTa deep learning | Trump Demands Cuba Explain Why He Just Bombed Them | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-005 | the_onion | Fake | 100.0 | RoBERTa deep learning | Americans Make New Year’s Resolutions | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-006 | the_onion | Fake | 100.0 | RoBERTa deep learning | Woman Locked Out Of Parents’ HBO Figures She Might As Well Hop On ‘Harry Potter… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-010 | the_onion | Fake | 100.0 | RoBERTa deep learning | Tips For Taking Care Of Your Cat | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-021 | the_chaser | Fake | 99.7 | RoBERTa deep learning | Drownings spike as Jess Wilson removes all red and yellow flags | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-022 | the_chaser | Real | 76.4 | RoBERTa deep learning | Sydney to Hobart interrupted by drowning streaker | The language model found wording and structure that are typical of factual reporting. |
| ERR-SAT-023 | the_chaser | Fake | 99.9 | RoBERTa deep learning | Trump vetoes Santa’s Naughty and Nice list | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-024 | the_chaser | Fake | 100.0 | RoBERTa deep learning | Cummins seriously considering ducking to Bunnings this morning | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-026 | the_chaser | Fake | 100.0 | RoBERTa deep learning | Return to hometown not as romantic as movies suggest | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-027 | the_chaser | Fake | 100.0 | RoBERTa deep learning | Bakers Delight jealous as no one wants to hack them | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-028 | the_chaser | Real | 100.0 | RoBERTa deep learning | Christmas cancelled after data breach hits Santa’s naughty and nice list | The language model found wording and structure that are typical of factual reporting. |
| ERR-SAT-029 | the_chaser | Real | 100.0 | RoBERTa deep learning | Millions impacted after Lil’ Susie’s Lemonade is hacked | The language model found wording and structure that are typical of factual reporting. |
| ERR-SAT-030 | the_chaser | Fake | 100.0 | RoBERTa deep learning | Pauline defends giving beer to big clumsy animal, “Barnaby was really thirsty” | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-031 | clickhole | Fake | 100.0 | RoBERTa deep learning | CORRECTION: Grandma Just Died | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-032 | clickhole | Fake | 100.0 | RoBERTa deep learning | The Abysmal State Of America’s Schools: This Teacher Has To Demonstrate Condom… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-033 | clickhole | Fake | 100.0 | RoBERTa deep learning | Hard To Watch: President Trump Has Started Waving Like He’s Deboarding Air Forc… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-034 | clickhole | Fake | 100.0 | RoBERTa deep learning | Did ‘Sesame Street’ Go Too Far When A Scientist Vivisected Grover And Used What… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-035 | clickhole | Fake | 100.0 | RoBERTa deep learning | God Help This Generation: Kids Are Asking ChatGPT What Windshield Wiper Fluid T… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-038 | clickhole | Fake | 100.0 | RoBERTa deep learning | Not Buying It Anymore: Every Family Gathering For The Past 9 Years Has Been Fra… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-039 | clickhole | Fake | 100.0 | RoBERTa deep learning | An Amazing Gift: This Man Can Point Out What’s Problematic About Even The Most… | The language model found wording and structure that are typical of misinformation. |
| ERR-SAT-040 | clickhole | Fake | 100.0 | RoBERTa deep learning | Heartbreaking: This Man Who Just Accidentally Walked In The Background Of A Tik… | The language model found wording and structure that are typical of misinformation. |

## Run configuration

```json
{
  "mode": "run-detector",
  "web": true,
  "agent": null,
  "offline": false,
  "subset": false,
  "selected_ids": null,
  "sample_per_category": null,
  "sample_seed": null,
  "resumed_predictions": 0,
  "dataset_sha256": "657118b8b6f34dcb82c8d520c12c373b0ad0874ffe8da11fe2f55f2aac65fd1d",
  "started_at": "2027-01-02T09:38:00Z",
  "finished_at": "2027-01-02T09:47:19Z",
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
    "agent_enabled": false,
    "agent": null,
    "run_started_at": "2027-01-02T09:38:00Z"
  }
}
```

## Honest limits

- The Onion headlines appear in the public News Headlines Dataset used to train the satire models; the other satire feeds are unseen publications, and all items are current 2027 feed entries.
- Opinion is legitimate non-fake content; a Fake label on it is a false positive, but it is not a factual claim that should be rated Real or Fake in journalism.
- The Conversation items are CC BY-ND 4.0; other items are RSS metadata under publisher copyright, included for attributed non-commercial evaluation with takedown on request.
- Small per-source quotas mean per-source rates are noisy; aggregate rates and Wilson intervals are the primary reporting level.

## Latency

- Mean: 3109.71 ms · p50: 2747.93 ms · p95: 6598.64 ms · total: 559748.07 ms
- Cost: $0 for this local configuration; no paid API is called.
