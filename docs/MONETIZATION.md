# How this project can earn money (without selling out users)

The code is MIT licensed. That is a feature: people can trust it, use it in
newsrooms and build on it. MIT does **not** stop you from earning. You earn
from the hosted service, the support and the integrations around the free
core — not by hiding the detector behind a login.

## 1. Hosted API with free + paid tiers (best first step)

Keep the repo and self-hosting free. Charge for a hosted `POST /api/predict`
endpoint that is fast, maintained and has an SLA.

| Plan | Price idea | What the user gets |
| --- | --- | --- |
| Free | 0 | 500 checks/day, shared CPU, no SLA, rate limit |
| Starter | $9–$19 / month | 20k checks/month, API key, email support |
| Business | $99–$249 / month | 500k checks, webhook, usage dashboard, 99.5% SLA |
| Newsroom / Enterprise | custom | private deployment, SSO, audit logs, invoice, support |

Why people pay: they do not want to run PyTorch, keep models updated, handle
search rate limits, or manage a server. You already have the pipeline. Add
API keys, per-key rate limits and usage counting first (both are in the
roadmap). Stripe or Razorpay can handle billing; do not build billing by hand.

Early realistic target: 10–30 paying developers at $15/month is $150–$450/month.
That is a useful start, not "millions". Treat every user as a real person.

## 2. Paid private deployments for newsrooms and fact-checkers

Organizations that verify claims (newsrooms, election teams, NGOs, universities,
brand-safety teams) often cannot send articles to a third-party API. Offer a
fixed-price on-premise or private-cloud install:

- one-time setup fee: $500–$5,000
- optional yearly support: 15–20% of the setup fee
- add their language, their trusted-source list, or an internal dashboard

This is consulting work with a product behind it. It pays much more per
customer than a $9 subscription and gives you real feedback from professionals.

## 3. Grants and misinformation funding

Fact-checking and media-literacy work gets grants. Apply with real numbers
from the benchmark and real users, not just a demo:

- Google News Initiative / Google.org
- Meta and other platform misinformation programs
- Knight Foundation, Mozilla Foundation, Internews, IFCN
- national media-literacy and STEM research grants in India (DST, MeitY)
- university collaborations: they get a paper, you get a grant and contributors

Grants usually pay for a specific deliverable: multilingual support, a labelled
Indian-language benchmark, a WhatsApp-tipline integration, or a public report.

## 4. Sponsorships and bounties

- `.github/FUNDING.yml` already points the repository's **Sponsor** button at
  `github: [rdxhemadri]`. The button is displayed, but GitHub Sponsors is not
  accepting payments until the maintainer publishes the listing (enable 2FA,
  join GitHub Sponsors, connect payout/tax details, create tiers, publish).
  See [SPONSORSHIP.md](SPONSORSHIP.md) for the full checklist.
- Add at most one or two alternative channels once real accounts exist. The
  supported keys in `.github/FUNDING.yml` are `buy_me_a_coffee`, `ko_fi`,
  `patreon`, `open_collective`, `liberapay`, `polar`, `thanks_dev`, `tidelift`,
  `issuehunt` and `custom` (up to four URLs). Do not commit placeholder links.
  India-friendly options include GitHub Sponsors (supported region), Ko-fi,
  Buy Me a Coffee and a custom UPI/Razorpay/Stripe Payment Link page.
- Add sponsor tiers for people and organizations: name/logo in the supporter
  list, priority on issues, or a monthly project update. Keep benefits modest
  and accurate.
- Accept paid bounties for features organizations need (e.g., Hindi/Bengali
  models, Redis cache, claim extraction). Publish a "sponsor a feature" list.
- Explore grant and fiscal-host options if you want to accept organization
  invoices or grant funding: Open Collective (with a fiscal host), IFCN,
  Google News Initiative, Knight Foundation, Mozilla and Internews. Grants need
  real usage numbers, so apply after the first pilot users.
- Do not sell user data or inject ads into verdicts. Trust is the product.

## 5. Products built on top of the engine

The library is free; convenience can be paid:

- browser extension / WhatsApp bot / Telegram bot with a cheap monthly plan
- bulk CSV/URL checking for research teams (pay per 1,000 URLs)
- monitoring: "tell me when a claim about my brand or my election is spreading"
- a monthly public benchmark report or dataset license for companies that need
  evaluation data (keep the benchmark data open; sell analysis and custom sets)
- workshops for schools and newsrooms on spotting AI text and misinformation

## 6. Keep the trust rules

- Never promise "100% accurate". The README already says it is a hint.
- Publish the benchmark and its misses. People share honest work.
- Keep the core MIT. Paid hosting, support and private installs are enough.
- Add an API key and rate limit before charging, so free users cannot be
  drowned out and paying users get a stable service.
- Put prices and terms in a simple `TERMS.md` and `PRIVACY.md` before the first
  paid customer. Do not collect article text longer than needed.

## Order to do it

1. Ship the demos (GitHub Pages check, Colab notebook and GHCR Docker image) and the benchmark report.
2. Add API keys + rate limiting + usage counters to `/api/predict`.
3. Put a paid hosted API behind a small signup page.
4. List a "private deployment" package and a sponsor tier.
5. Talk to 10 fact-checkers, 5 newsrooms and 5 researchers. Ask what they
   would pay for and build only that.
