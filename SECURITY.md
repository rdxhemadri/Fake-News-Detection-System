# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| Latest 0.x release | Yes |
| Older releases | No |

Security fixes are released on the latest `0.x` line. Upgrade to the newest release before reporting an issue that may already be fixed.

## Reporting a vulnerability

Do not open a public issue. Send a private report through [GitHub Security Advisories](https://github.com/rdxhemadri/Fake-News-Detection-System/security/advisories/new), or contact the [maintainer](https://github.com/rdxhemadri) through the profile page. Include the version, the steps to reproduce and the impact. You get an answer within 7 days.

## Risks this app already handles

- **Server-side request forgery (SSRF).** `fnd/scraper.py` accepts only `http` and `https`, rejects credentials in the URL, resolves the host name and refuses private, loopback, link-local, reserved and multicast addresses. Every redirect hop is re-validated and the connection uses the resolved, pinned address (`fetch_url_pinned`), so DNS rebinding and redirect tricks do not bypass the check. `FND_ALLOW_PRIVATE_URLS` switches this off and must stay `false` on a public server.
- **Oversized requests and media.** `FND_MAX_UPLOAD_BYTES` caps the request body; a larger request gets HTTP 413. Media uploads and CLI media files are checked against `FND_MAX_MEDIA_BYTES` before reading, and image decoding rejects files above 40,000,000 pixels or 16,384 px per side (`open_bounded_image` in `fnd/provenance.py`).
- **Debug mode.** `FND_DEBUG` is `false` by default. Never enable it on a public server, because the debugger allows code execution.
- **Untrusted HTML.** Evidence titles are escaped by Jinja2, and evidence links use `rel="noopener noreferrer nofollow"`. API responses reject non-object JSON bodies with a clear error.
- **Audit tamper evidence.** Audit bundles are signed when `FND_AUDIT_SECRET` is set. Without a server-side secret, hashes are still checked but anyone can recompute them; keep the secret private and rotate it deliberately.

## Risks to watch when you deploy

- Put the app behind a reverse proxy with TLS, a request rate limit and a request timeout.
- Run it as a non-root user, as the Dockerfile does. Keep the host, Python dependencies and media parsers (Pillow, FFmpeg) patched; application-level limits reduce but do not replace process isolation for untrusted files.
- API keys are optional and off by default. Set `FND_API_KEYS` (and keep `.env` out of Git) or put a gateway in front before you expose `/api/*` to the internet. HTML form routes are not protected by API keys; rate-limit them at the proxy too.
- The URL fetcher and optional web search/fact-check lookups make outbound requests. Restrict egress where possible. Configured hosted model providers and webhooks receive the article text, claims or results you send to them; review their data policies before enabling them on sensitive material.
- Do not expose the local model servers (Ollama, vLLM, LM Studio) or Redis directly to the internet. Keep them on a private network or behind authenticated reverse proxies.
