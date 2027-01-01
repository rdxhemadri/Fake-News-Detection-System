# Community and discussions

Fake News Detection System is built in public. This page is the map: where to
talk, what each label means, how to contribute in 15 minutes or a weekend, and
how maintainers run the community. For ready-to-post launch texts, see
[`LAUNCH.md`](LAUNCH.md).

## Start here

- **Pinned community hub:** [Discussions #57](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/57) — orientation, live threads, gists, rules and the honest project snapshot.
- **Contributor hub:** [Discussions #77](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/77) — good-first queue, real-model testers and how to get a PR merged.
- **2027 Verification Challenge:** [Discussions #181](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/181) — help build the independent evaluation set, benchmark runs and pilots.
- **Monthly benchmark thread:** [Issue #179](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/179) — post one run, one labelled row or one failure case each month.
- **Good first issues:** [open `good first issue` filter](https://github.com/rdxhemadri/Fake-News-Detection-System/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).

## Live conversation map

| Thread | Category | Labels | Use it for |
| --- | --- | --- | --- |
| [#57 Start here](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/57) | Announcements (pinned) | `community`, `documentation` | Orientation, links, house rules |
| [#181 2027 Verification Challenge](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/181) | Announcements | `community`, `benchmark`, `help wanted` | Monthly challenge, benchmark rows, pilots |
| [#182 Introduce yourself](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/182) | General | `community` | Low-pressure first reply |
| [#183 v0.4 roadmap vote](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/183) | Ideas | `enhancement`, `community` | Vote on which three features ship first |
| [#184 Ask a maintainer / Q&A](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/184) | Q&A | `question`, `documentation`, `community` | Evaluation, licences, deployment, contributing |
| [#185 Show and tell](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/185) | Show and tell | `showcase` | Real results and failures |
| [#186 Failure files](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/186) | Ideas | `benchmark`, `community` | Hard claim/media types to test next |
| [#77 Contributor hub](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/77) | Announcements | `community`, `good first issue`, `help wanted` | Queue and PR expectations |
| [#135 v0.3.0 roadmap](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/135) | Announcements | `release`, `community` | Release context |
| [#122 positioning RFC](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/122) | Ideas | `rfc` | Closed decision record |

Discussion categories **General**, **Ideas**, **Q&A** and **Show and tell** have
forms in [`.github/DISCUSSION_TEMPLATE/`](../.github/DISCUSSION_TEMPLATE/), so
new threads start with useful structure and an automatic label.

### Labels

Labels on discussions are the same labels used on issues, so filters work
everywhere:

| Label | Meaning |
| --- | --- |
| `community` | Hub, intros, roadmap votes and open conversation |
| `question` | Q&A; helpful answers can be marked |
| `enhancement` | Product or workflow idea |
| `rfc` | Design decision or request for comments |
| `showcase` | Show and tell: results, integrations and failures |
| `benchmark` | Evaluation, labelled rows and benchmark runs |
| `help wanted` | Maintainers want this done and will review it |
| `good first issue` | Scoped entry point for new contributors |
| `documentation` | Docs, guides, translations and community pages |
| `release` | Release notes and release process |

Filter any label in the Discussions search, for example:
<https://github.com/rdxhemadri/Fake-News-Detection-System/discussions?discussions_q=label%3Aquestion>.

## Public gist series

Standalone, shareable posts. Use the gist when posting outside GitHub so the
same canonical link is shared everywhere:

| Gist | Audience | Use it for |
| --- | --- | --- |
| [Why fake-news detectors fail](https://gist.github.com/rdxhemadri/6d35ad04f934ad5c04d30d57e0a570f0) | Developers, researchers, technical media | The 36/50 story, five confident mistakes and evidence-first architecture |
| [How to check a viral claim, image or video in 10 minutes](https://gist.github.com/rdxhemadri/a94ef659e687b47870a78824b3c0bfc2) | Journalists, students, teachers, general readers | Practical verification workflow; works without installing anything |
| [Run an evidence-first pipeline locally](https://gist.github.com/rdxhemadri/f777299a98937ecdd4622d2ce297a26f) | Developers and self-hosters | CLI, API and Docker quickstart with honest limits |
| [7 ways to contribute (no ML PhD needed)](https://gist.github.com/rdxhemadri/24030014a1eb2ba7f86c47f15719f42f) | Potential contributors | Concrete first contributions from 15 minutes to a weekend |
| [A 2-week newsroom pilot plan + scorecard](https://gist.github.com/rdxhemadri/49f2bd617a3f454f356b8366002635dc) | Editors, fact-checking leads, journalism schools | Evaluate the tool on 10 real items before adopting it |

Link these gists from external posts instead of pasting the whole README. Gists
can be edited in place, so corrections do not break shared links. Pin the best
gists on the maintainer's GitHub profile when the profile is next updated.

## Ways to contribute

| Time | Contribution | Where |
| --- | --- | --- |
| 5 min | Share a real result, failure or hard claim type | [#185](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/185) or [#186](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/186) |
| 15 min | Add one labelled benchmark row with a public source and licence note | [#4](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/4) or [#179](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/179) |
| 30 min | Run the 50-item benchmark and report machine/settings/surprises | [#179](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/179) |
| 1 hour | Test a real model or deployment and report | [#76](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/76) |
| Evening | Doc fix, translation, model card or test with fakes | [good first issues](https://github.com/rdxhemadri/Fake-News-Detection-System/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) |
| Weekend | Brain skills, MCP client, Firefox build, Slack bot, hosted demo, multilingual routing | [`ROADMAP.md`](../ROADMAP.md) |
| Ongoing | Run a newsroom/classroom pilot, annotate held-out items, review in your area | [#138](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/138), [pilot plan](https://gist.github.com/rdxhemadri/49f2bd617a3f454f356b8366002635dc), [`GOVERNANCE.md`](../GOVERNANCE.md) |

No GPU, API key or machine-learning background is required for the first five
lanes. Never tune on the benchmark or held-out sets, never invent labels, and
never post private text, API keys or paywalled full text.

## Community cadence

- **Within 48 hours:** reply to new discussions and substantive comments where possible; a polite bump is welcome. First-time issue and PR authors get one thank-you comment from `scripts/welcome_contributor.py`; it is never repeated.
- **Monthly:** post the next benchmark thread, summarise runs/rows/failures, credit contributors, review the good-first queue, and update the roadmap/milestone.
- **Every release:** credit all contributors in `CHANGELOG.md` and release notes, refresh the pinned hub and gist links, and check for stale good-first issues.
- **Quarterly:** run a roadmap vote or RFC, invite consistent contributors into reviewer roles and review `CODEOWNERS`.

## House rules and moderation

- **Evidence over tribe.** Attack arguments, not people. Identity, nationality, religion and politics are not proxies for credibility.
- **No harassment, hate, doxxing or private data.** Do not post private chats, paywalled full text, API keys, personal information or non-consensual intimate media. Content that violates this is removed and repeat offenders are blocked.
- **No fake engagement.** No bought stars, star/upvote swaps, mass pings, sockpuppet accounts or link-spam in unrelated communities. We report real usage, contributors and pilots, not vanity metrics. Spam and manipulation are removed. See GitHub's [Acceptable Use Policies](https://docs.github.com/en/site-policy/acceptable-use-policies/github-acceptable-use-policies).
- **No unmeasured claims.** Label confidence as uncalibrated unless calibration was validated on the independent held-out set. Do not present the 50-item failure analysis as general accuracy.
- **Security issues go private.** Follow [`SECURITY.md`](../SECURITY.md); do not open a public issue or discussion for a vulnerability.
- **Moderation:** maintainers may label, lock, hide or delete content that breaks these rules and may block accounts for spam or abuse. Decisions are recorded when they affect the community. Concerns can be raised in [Q&A](https://github.com/rdxhemadri/Fake-News-Detection-System/discussions/184) or privately with the maintainer.

## External distribution

External posting is done from the maintainer's accounts, not automated. The
gists above are the canonical links. Channel-specific drafts are in
[`LAUNCH.md`](LAUNCH.md); adapt each post to the community's rules, disclose
that you are the maintainer, answer questions for the first few hours, and
never ask for stars or upvotes.

What actually grows a verification project:

1. **Useful failures and benchmark updates** posted monthly, not only launch announcements.
2. **Newsroom/classroom pilots** that produce de-identified scorecards and, eventually, public case studies.
3. **Recognisable contributors** who get credited, reviewed quickly and invited into ownership.
4. **Directories and awesome lists only where the project fits** and after reading their contribution rules. Do not spam lists with open PRs.
5. **Consistent releases** with honest notes and working install commands.

No file can guarantee GitHub Trending. Trending depends on star/fork velocity
from unique accounts in a short window and cannot be ethically manufactured.
The community's job is to be genuinely worth sharing; the maintainer's job is
to ship, respond and ask for the next useful contribution.
