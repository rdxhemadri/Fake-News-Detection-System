# Support

## Check these first

- **Try the demo:** <https://rdxhemadri.github.io/Fake-News-Detection-System/> runs the AI-text style check in your browser.
- **Read the README:** setup, configuration, API and limitations are in [README.md](README.md).
- **Model and dataset terms:** the license inventory, commercial-use notes and permissive defaults are in [MODEL_LICENSES.md](MODEL_LICENSES.md) and [`models/manifest.json`](models/manifest.json).
- **Check the health endpoint:** open <http://127.0.0.1:5000/health> to see which engines are ready.
- **Search existing issues:** <https://github.com/rdxhemadri/Fake-News-Detection-System/issues>.

## Ask a question

Open a [question issue](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/new/choose). Include the version or commit, how you run the app, the exact input or command, and the error message.

Remove private text, URLs and tokens before you post logs.

## Costs and data sent to services

Local text classifiers and the local ClaimReview index run without an API key.
The default live web and fact-check searches are also keyless, and send search
queries derived from the article to external search services. Checking an
article URL may also contact the publisher to retrieve its text.

Hosted model providers are optional. If you configure a hosted provider and
your own API key, requests to that provider may contain article text or claims.
Provider free tiers, quotas and data policies can change.

For a local text check, paste the text and use local models and data with live
search and hosted providers disabled. See [Platform configuration](docs/PLATFORM.md)
and the [security policy](SECURITY.md) for details.

## Report a bug

Use the [bug report form](https://github.com/rdxhemadri/Fake-News-Detection-System/issues/new?template=bug_report.yml). Steps to reproduce help most.

## Report a security problem

Do not open a public issue. Use [GitHub Security Advisories](https://github.com/rdxhemadri/Fake-News-Detection-System/security/advisories/new) and read [SECURITY.md](SECURITY.md) first.

## Help the project

- Start a contribution with [CONTRIBUTING.md](CONTRIBUTING.md).
- Open the repository in GitHub Codespaces from the badge in the README. The dev container installs the test dependencies for you.
- Pick an item from the [Roadmap](ROADMAP.md) or a `good first issue`.
- Read [GOVERNANCE.md](GOVERNANCE.md) for roles, decisions and how to become a reviewer.
- Star the repository or share it with someone who checks news claims.
- Sponsor development through the **Sponsor** button on the repository page, or read [docs/SPONSORSHIP.md](docs/SPONSORSHIP.md) for current funding status and alternatives.

A first issue or pull request from a new contributor gets one thank-you comment from the repository bot. If that author has not starred the repository, the comment includes a single optional star invitation. The bot skips maintainers, collaborators and bots, does not comment on later contributions, and never repeats the comment on the same issue or pull request.
