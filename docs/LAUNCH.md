# Launch and growth kit

Research date: **2026-12-21**; status updated **2027-01-01**. This file turns
the plan in [`FLAGSHIP.md`](FLAGSHIP.md) into a short checklist and
ready-to-paste text. The goal is simple: a person who reads one post should be
able to try the tool, and a developer who likes it should know how to help.
The community map, labels and moderation rules live in [`COMMUNITY.md`](COMMUNITY.md).

## What is already live

- Repository About text, homepage (GitHub Pages demo) and 20 topics. Updated
  with `python scripts/set_github_about.py`. The script uses the dedicated
  topics endpoint because a plain repository PATCH did not save topics, and it
  verifies that the demo URL returns HTTP 200 after enabling Pages.
- Static browser demo published by `.github/workflows/pages.yml` and clearly
  labelled as the offline AI-text heuristic only, not the full claim/evidence
  pipeline. `scripts/check_links.py` runs in `.github/workflows/link-check.yml`
  on docs changes and weekly to catch broken README/docs links.
- Discussions enabled. Issue forms, pull request template and area labels.
  Since 2026-12-31, `scripts/welcome_contributor.py` (run by
  `.github/workflows/welcome.yml`) posts one thank-you comment on a
  contributor's first issue or pull request. It adds a one-time star invitation
  only when the author has not starred the repository, skips maintainers,
  collaborators and bots, and never repeats the comment on later items.
- **Community push, 2027-01-01.** Discussion labels `community`, `showcase`
  and `rfc` added and applied to all active threads; category forms for
  General, Ideas, Q&A and Show and tell added in
  `.github/DISCUSSION_TEMPLATE/`; pinned hub #57 and contributor hub #77
  rewritten; six seeded threads opened:
  - [#181 The 2027 Verification Challenge](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/181) (Announcements, benchmark/help wanted)
  - [#182 Introduce yourself](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/182) (General)
  - [#183 v0.4 newsroom beta vote](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/183) (Ideas)
  - [#184 Ask a maintainer / Q&A](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/184) (Q&A)
  - [#185 Show and tell](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/185) (Show and tell)
  - [#186 Failure files](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/186) (Ideas)
  - First comments seeded by the maintainer in #181, #182, #184, #185, #186.
- **Five public gists published** (canonical share links; edit in place if a
  number or command changes):
  - [Why fake-news detectors fail](https://gist.github.com/rdxhemadri/6d35ad04f934ad5c04d30d57e0a570f0)
  - [How to check a viral claim, image or video in 10 minutes](https://gist.github.com/rdxhemadri/a94ef659e687b47870a78824b3c0bfc2)
  - [Run an evidence-first fact-checking pipeline on your laptop](https://gist.github.com/rdxhemadri/f777299a98937ecdd4622d2ce297a26f)
  - [7 ways to contribute — no ML PhD or GPU needed](https://gist.github.com/rdxhemadri/24030014a1eb2ba7f86c47f15719f42f)
  - [A 2-week newsroom pilot plan + scorecard](https://gist.github.com/rdxhemadri/49f2bd617a3f454f356b8366002635dc)
  - Wired into README's Community section, `SUPPORT.md`, issue-template
    contact links, `docs/COMMUNITY.md`, the pinned hub and the seeded threads.
- Evidence-first README (#125), model/dataset cards (#128), bounded evidence
  snapshots (#129), v1.0 evaluation gate (#130), hardened Chrome/Edge extension
  (#131) and release-grade CI with locked dependencies, audit, Scorecard and
  signed release artifacts (#132) are merged.
- `v0.3.0` GitHub Release is published with contributor credits and now carries
  the signed sdist/wheel, `.sigstore.json` bundles, build attestation and
  CycloneDX SBOM (rebuilt from the tag with the fixed manual dispatch in #137).
  The GHCR image has a `v0.3.0` tag.
- Open queue (checked 2027-01-01): good-first issues #4 (benchmark rows) and
  #176 (brain prompt/tool snapshots); help-wanted #179 (January benchmark
  run), #178 (Slack/Mattermost bot), #177 (Firefox build), #175 (MCP client),
  #174 (brain skills), #143 (hosted full-pipeline demo), #138 (independent
  v1.0 held-out set), #76 (real-model testers), #40 (multilingual routing).
  Prioritisation is open in [Discussion #183](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/183);
  the live contributor queue is [Discussion #77](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/77).
  `scripts/create_good_first_issues.sh` is idempotent (it skips existing
  titles) and needs only Python 3 and a GitHub token, not `gh`.
- Installable package: `pip install .` adds the `fnd` command and puts
  templates, static files, the satire model and `fnd.brain` in the wheel.
- Published on PyPI: [`fake-news-detection-system`](https://pypi.org/project/fake-news-detection-system/)
  **0.3.0** (wheel + sdist, published 2026-12-31 through `publish-pypi.yml` with
  GitHub OIDC Trusted Publishing and no API token). The live 0.3.0 page shows
  Homepage, Repository, Issues and Changelog links; #116 tracks the release
  checklist and full steps are in [`RELEASING.md`](RELEASING.md#pypi-publishing).

## What still needs the maintainer

1. ~~Upload [`docs/assets/social-preview.png`](assets/social-preview.png) in
   **Settings → General → Social preview** (1280 × 640).~~ Verified 2026-12-31:
   the repository serves a custom Open Graph image. Re-upload if the brand asset
   changes.
2. ~~Publish the package to PyPI.~~ **Done 2026-12-31:** `fake-news-detection-system`
   0.3.0 is live at <https://pypi.org/project/fake-news-detection-system/>
   (wheel + sdist), published by the **Publish to PyPI** workflow using the
   configured Trusted Publisher for `rdxhemadri/Fake-News-Detection-System`,
   workflow `publish-pypi.yml`, environment `pypi`. The page shows Homepage,
   Repository, Issues and Changelog links.

   A manual upload remains an emergency fallback:

   ```bash
   python -m pip install build twine
   python -m build
   twine check dist/*
   twine upload dist/*     # username: __token__ ; password: your PyPI API token
   ```

   Create a token at <https://pypi.org/manage/account/token/> only if trusted
   publishing is unavailable.
3. Pin the new highlight threads in the Discussions UI: #57 is already pinned
   as the canonical hub. Pin [#181 The 2027 Verification Challenge](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/181),
   [#183 the v0.4 vote](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/183)
   and [#184 Q&A](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/184)
   (pinning is a UI-only action; the API exposes no pin mutation). Optionally
   open a GitHub Project for the 11 open issues.
4. Activate funding: the repository's **Sponsor** button is wired to
   `.github/FUNDING.yml` (`github: [rdxhemadri]`), but no GitHub Sponsors
   listing is published yet. Enable 2FA, join GitHub Sponsors, connect
   payout/tax details, create tiers and publish. Optionally add one alternative
   channel (Ko-fi, Buy Me a Coffee, Polar or a custom India-friendly payment
   page) once a real account exists. See [SPONSORSHIP.md](SPONSORSHIP.md) for
   the checklist, and [MONETIZATION.md](MONETIZATION.md) for hosted API,
   private deployments and grants.
5. Post the launch texts below from your own accounts. Do not ask for upvotes
   or comments, and do not ask for stars in public launch posts (only the
   one-time contributor welcome comment may include the optional star
   invitation). Answer questions in the thread for the first few hours. Link
   the relevant gist rather than pasting the README; mention that you are the
   maintainer. External posting cannot be done by a coding agent without your
   accounts, and no post guarantees Trending. See [Community push —
   what remains](#community-push--what-remains) for the channel order and
   eligibility checks.

## Community push — what remains

Done on 2027-01-01: labels, forms, hub refreshes, six seeded threads, five
gists, demo/release cross-links (#188) and three GitHub-hosted directory
submissions (up-for-grabs #7014, awesome-journalism #73, awesome-local-ai
#212; see below). Not done, because each needs your account or a decision:

1. **Show HN** — post the draft below on a weekday morning US time; link the
   "Why fake-news detectors fail" gist in the first comment. Answer every
   technical question for 3–4 hours.
2. **r/opensource / r/LocalLLaMA / r/selfhosted** — pick one subreddit that
   fits the tool, read its self-promotion rules and post the adapted version.
   Do not cross-post identical text.
3. **DEV / Hashnode / Medium** — publish the "Why fake-news detectors fail"
   essay (the gist is already written) with canonical URL set to the gist or
   repository. One technical article beats five announcements.
4. **Product Hunt** — only if you can commit to replying all day; otherwise
   skip it. The demo link is the static AI-text heuristic; say so.
5. **Directories and awesome lists** — see below. Three GitHub-hosted
   submissions were opened on 2027-01-01 (up-for-grabs #7014,
   awesome-journalism #73, awesome-local-ai #212). Remaining form-based
   directories need your accounts; submit only where the rules fit.
6. **Newsletters** — two-line emails to open-source, data-journalism and
   fact-checking newsletters, pointing to the gist + release.
7. **Recruit 3–5 named design partners** (fact-checkers, journalism schools,
   small newsrooms) for the two-week pilot. Send the pilot gist directly, not
   a mass email.
8. **Hold the cadence** — answer threads within 48 hours, post the February
   benchmark thread, credit contributors, and report real metrics (stars,
   forks, clones, discussion replies, pilots) at the end of January.

No fake stars, engagement pods, bought engagement, star-swap requests or
unsolicited mass DMs. They violate GitHub policy and destroy the credibility
this project is trying to build.

## Day-one launch posts

Post where the audience is. Adapt the wording to the community and follow its
rules. These are drafts. No post guarantees reach.

### Show HN (https://news.ycombinator.com/showhn.html)

Title: `Show HN: Open-source fake news and AI-media detector that runs locally`

First comment:

> I built this because most "fake news detector" demos are one classifier and
> one accuracy number. This app keeps the checks separate: claim evidence from
> trusted outlets and fact-checkers, a satire gate, a separate AI-text signal,
> a separate clickbait signal, image/video/audio provenance, and a signed
> audit trail. It runs locally with no API key by default. Hosted models are
> optional and use your own key.
>
> The 50-item benchmark is public, including the misses and the cases where
> RoBERTa was 100% confident and wrong. A verdict is a hint, not the truth.
> The longer write-up is here: https://gist.github.com/rdxhemadri/6d35ad04f934ad5c04d30d57e0a570f0
>
> Try the browser demo (no backend, AI-text heuristic only): https://rdxhemadri.github.io/Fake-News-Detection-System/
> Run it: `pip install "fake-news-detection-system[ml]"` (PyPI: https://pypi.org/project/fake-news-detection-system/)
> or `docker run --rm -p 5000:5000 ghcr.io/rdxhemadri/fake-news-detection-system:latest`
> Code: https://github.com/rdxhemadri/Fake-News-Detection-System
> Start here / Q&A: https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/57
>
> Feedback I want most: false positives on real news, and which language or
> region to add next.

### Reddit

Use a subreddit where the tool solves a real problem, for example
r/opensource, r/LocalLLaMA, r/selfhosted, r/misinformation or a fact-checking
community. Read the subreddit rules first. Many remove plain announcements.
Write a short post with one real example and say that you are the author.

Title idea: `I made a local-first fake-news + AI-media checker (open source, MIT)`

Body points:

- What it does in two sentences.
- One real example with the method and evidence shown.
- One honest limitation (style-based verdicts are not truth).
- How to run: `pip install "fake-news-detection-system[ml]"` or `./scripts/quickstart.sh --ml`.
- Link the relevant gist: [Why fake-news detectors fail](https://gist.github.com/rdxhemadri/6d35ad04f934ad5c04d30d57e0a570f0)
  for technical subreddits, [How to check a viral claim in 10 minutes](https://gist.github.com/rdxhemadri/a94ef659e687b47870a78824b3c0bfc2)
  for journalism/fact-checking communities.
- Ask for one labelled benchmark row or one failure case.

### Product Hunt

Name: Fake News Detection System
Tagline: Check news claims, AI text and media locally with an audit trail.
First comment: reuse the Show HN comment. Reply to every comment.

### DEV Community, Hashnode or Medium

Write one technical article, not an advertisement. The gist
[Why fake-news detectors fail](https://gist.github.com/rdxhemadri/6d35ad04f934ad5c04d30d57e0a570f0)
is already a complete draft; publish it with the canonical URL pointing to the
gist or repository, and adapt the intro for the platform's audience.

Suggested title: `Why a fake news detector should show its evidence (and its mistakes)`

Outline:

1. The problem: one classifier is not verification.
2. The pipeline: satire gate, claims, evidence, wording model, separate
   signals.
3. The 50-item benchmark: what failed, including confident mistakes.
4. How the media check works, and why video frames are lossless PNG.
5. How to run it and how to add a labelled row.

### Directories and awesome lists

Submit only after you have read the rules and the project has a tagged
release.

- OpenAlternative, LibHunt, selfh.st and self-hosted directories: submit the
  repository and the live demo. Read each submission form first; some require
  an account, a logo, or a minimum age.
- **awesome-selfhosted** (`awesome-selfhosted/awesome-selfhosted-data`):
  **do not let an agent submit.** Their CONTRIBUTING.md explicitly prohibits
  agent/LLM issues, PRs or entry text, and requires the first release to be
  more than four months old. Check the current release age and rules, then
  submit manually as a human if and when eligible. It is not a launch-day task.
- **awesome-osint** (`jivoi/awesome-osint`): **do not let an agent submit.**
  Their contributing guide says LLM/agent PRs will be closed. A human
  maintainer can submit the project as an entry under Fact Checking once it is
  a good fit; read the formatting rules first.
- **Up-for-grabs.net** (for contributors): **submitted 2027-01-01** in
  [up-for-grabs/up-for-grabs.net#7014](https://github.com/up-for-grabs/up-for-grabs.net/pull/7014).
  The listing accepts any issue label (not only one called `up-for-grabs`), and
  their bot verifies that the label exists with open issues. It points at
  `good first issue` (#4 and #176); keep at least one genuinely newcomer-friendly
  issue open and follow the PR review.
- **awesome-journalism** (`awelist/awesome-journalism`): **submitted
  2027-01-01** via its issue-first workflow in
  [#73](https://github.com/awelist/awesome-journalism/issues/73), category
  Fact-Checking & Verification, with maintainer disclosure.
- **awesome-local-ai** (`msb-msb/awesome-local-ai`): **submitted 2027-01-01**
  in [#212](https://github.com/msb-msb/awesome-local-ai/pull/212) under Use
  Cases as a locally executable, MIT-licensed verification app.
- **GitHub Topics and Collections:** 20 topics are already set. Ask to be
  added to relevant GitHub-curated collections only when an official
  submission path exists; do not mass-email maintainers.
- **Hugging Face Spaces / model hubs:** only if a working demo or model card
  is actually published; a model card for the satire classifier or a Space
  running the static demo is a later step, not a launch-day task. The
  full-pipeline Space deploy kit is ready (`scripts/deploy_hf_space.py` and the
  manual `deploy-hf-space.yml` workflow; owner checklist, 0 USD cost cap and
  teardown in [DEPLOYMENT.md §10](DEPLOYMENT.md#10-hosted-research-demo-hugging-face-space)) — publish the Space URL first, then submit it.
- Awesome lists: search for a list that fits before you send a pull request.
  - `awesome-selfhosted`: check the licence, release age and install rules.
  - `awesome-osint`, privacy lists and fact-checking or misinformation lists.
  - `awesome-python` is for general Python libraries; check fit before sending.
  - `awesome-fake-news-detection` / `awesome-misinformation` style lists:
    verify that the list is maintained, accepts tools, and has a documented
    entry format.
- Write a short pull request body: one sentence on the project, the demo link
  and why it fits that list. Do not open requests for lists where it does not
  fit, and do not open a PR to an awesome list if its rules require an issue,
  a star count or a specific age.

### Newsletters, communities and mentions

- Send a two-line note to open-source and data-journalism newsletters.
- Share benchmark updates, not only launches. A new held-out result or a fixed
  failure is a useful post.
- Watch for people asking "how do I check if this image or article is AI?" and
  answer the question first. Link the tool only when it is relevant.
- Ask 3–5 fact-checkers or researchers for one labelled row or one failure
  case, then credit them in the changelog and release notes.

## Ongoing cadence

- One release every 4–6 weeks with clear notes.
- A monthly benchmark issue where anyone can post one new result or one row.
- Review first-time pull requests within a few days and thank each contributor
  in the release notes.
- Keep the demo and screenshots current with each release.

## What not to do

- Do not ask for upvotes, stars or shares anywhere. Show HN, Product Hunt and
  most subreddits punish this.
- Do not claim an accuracy number that was not measured on a held-out set.
- Do not add topics that do not match the project.
- Do not post the same text to many communities without adapting it.
