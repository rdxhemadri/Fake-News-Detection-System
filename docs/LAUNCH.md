# Launch and growth kit

Research date: **2026-12-21**. This file turns the plan in
[`FLAGSHIP.md`](FLAGSHIP.md) into a short checklist and ready-to-paste text.
The goal is simple: a person who reads one post should be able to try the tool,
and a developer who likes it should know how to help.

## What is already live

- Repository About text, homepage (GitHub Pages demo) and 20 topics. Updated
  with `python scripts/set_github_about.py`. The script uses the dedicated
  topics endpoint because a plain repository PATCH did not save topics, and it
  verifies that the demo URL returns HTTP 200 after enabling Pages.
- Static browser demo published by `.github/workflows/pages.yml` and clearly
  labelled as the offline AI-text heuristic only, not the full claim/evidence
  pipeline. `scripts/check_links.py` runs in `.github/workflows/link-check.yml`
  on docs changes and weekly to catch broken README/docs links.
- Discussions enabled. Issue forms, pull request template, area labels and a
  welcome message for first-time contributors.
- Good-first and help-wanted issues (start with #4, #6, #8, #9, #11 and the new
  #62–#75) plus the call for real-model testers (#76). Start-here Discussion
  #77 lists the best entry points. `scripts/create_good_first_issues.sh` is
  idempotent (it skips existing titles) and needs only Python 3 and a GitHub
  token, not `gh`.
- Installable package: `pip install .` adds the `fnd` command and puts
  templates, static files, the satire model and `fnd.brain` in the wheel.
- Published on PyPI: [`fake-news-detection-system`](https://pypi.org/project/fake-news-detection-system/)
  0.2.0 (wheel + sdist). README has the PyPI badge and base/`[ml]` install
  commands. The 0.2.0 metadata was uploaded before `[project.urls]` was added,
  so the PyPI page will show Homepage/Repository/Issues from the next release
  (0.2.1).

## What still needs the maintainer

1. ~~Upload [`docs/assets/social-preview.png`](assets/social-preview.png) in
   **Settings → General → Social preview** (1280 × 640).~~ Verified 2026-12-31:
   the repository reports a custom Open Graph image is configured. Re-upload if
   the brand asset changes.
2. ~~Publish the package to PyPI.~~ **Done 2026-12-21:** `fake-news-detection-system`
   0.2.0 is live at <https://pypi.org/project/fake-news-detection-system/>
   (wheel + sdist). Next release: bump to 0.2.1 so the `[project.urls]` links
   (Homepage, Repository, Issues, Changelog) appear on the PyPI page.

   For later uploads, use the same flow:

   ```bash
   python -m pip install build twine
   python -m build
   twine check dist/*
   twine upload dist/*     # username: __token__ ; password: your PyPI API token
   ```

   Create a token at <https://pypi.org/manage/account/token/> or use trusted
   publishing.
3. Pin Discussion #77 (`Start here: good first issues + call for real-model
   testers`) in the Discussions UI, and pin the 3 best issues or open them as a
   GitHub Project.
4. Cut a release: update the version files, run `git tag v0.3.0`, then
   `git push origin main --tags`. The Release and Docker workflows publish
   notes and a fresh GHCR image.
5. Post the launch texts below. Do not ask for upvotes or comments. Answer
   questions in the thread for the first few hours.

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
>
> Try the browser demo (no backend): https://rdxhemadri.github.io/Fake-News-Detection-System/
> Run it: `pip install "fake-news-detection-system[ml]"` (PyPI: https://pypi.org/project/fake-news-detection-system/)
> or `docker run --rm -p 5000:5000 ghcr.io/rdxhemadri/fake-news-detection-system:latest`
> Code: https://github.com/rdxhemadri/Fake-News-Detection-System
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
- Ask for one labelled benchmark row or one failure case.

### Product Hunt

Name: Fake News Detection System
Tagline: Check news claims, AI text and media locally with an audit trail.
First comment: reuse the Show HN comment. Reply to every comment.

### DEV Community, Hashnode or Medium

Write one technical article, not an advertisement. Suggested title:
`Why a fake news detector should show its evidence (and its mistakes)`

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

- OpenAlternative, LibHunt and self-hosted directories: submit the repository
  and the live demo.
- Awesome lists: search for a list that fits before you send a pull request.
  - `awesome-selfhosted`: check the licence, release age and install rules.
  - `awesome-osint`, privacy lists and fact-checking or misinformation lists.
  - `awesome-python` is for general Python libraries; check fit before sending.
- Write a short pull request body: one sentence on the project, the demo link
  and why it fits that list. Do not open requests for lists where it does not
  fit.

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
