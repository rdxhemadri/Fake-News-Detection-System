#!/usr/bin/env python3
"""Stage the repository as a Hugging Face Space (Docker SDK, free CPU).

The staging directory is a minimal runtime copy of the repository with:

- a Space README carrying the required YAML front matter (``sdk: docker``,
  ``app_port: 5000`` and an MIT license), and
- a Dockerfile that turns on ``FND_DEMO_MODE=true``, a 10/minute per-IP limit,
  two concurrent analysis slots and one trusted proxy hop for client IPs.

It does not push anything by itself. The maintainer creates the Space in their
Hugging Face account, then either runs the "Deploy Hugging Face Space demo"
GitHub Actions workflow (repository secret ``HF_TOKEN``, variable
``HF_SPACE_ID``) or pushes the staged directory manually::

    python scripts/deploy_hf_space.py --output /tmp/fnd-space
    cd /tmp/fnd-space
    git init -b main
    git add -A && git commit -m "Deploy demo"
    git push --force https://<hf-user>:<hf-token>@huggingface.co/spaces/<owner>/<space> main

See docs/DEPLOYMENT.md for the owner checklist, cost cap and teardown steps.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SPACE_FRONT_MATTER = """---
title: Fake News Detection Demo
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 5000
pinned: false
license: mit
short_description: Local-first fake-news and AI-media research demo
---
"""

SPACE_README = f"""{SPACE_FRONT_MATTER}
# Fake News Detection Demo

Public, rate-limited research demo of the local-first
[Fake News Detection System](https://github.com/rdxhemadri/Fake-News-Detection-System).
The same web UI as a local install runs the real pipeline in this Space:
claim extraction, evidence search, the System 1 satire gate, local NLI stance,
RoBERTa / TF-IDF verdict models, AI-text and clickbait signals, provenance and
an in-memory audit trail.

**Research demo, not the v1.0 release gate.** Automated verdicts are hints,
not truth, and measured error rates are high: on the 50-item failure-analysis
benchmark the full pipeline got 36/50, and the supplementary 550-item external
diagnostic scored 0.460 on answered items with 45.1% coverage. The
pre-registered v1.0 gate is still blocked on an independently double-annotated
held-out set. See the
[benchmark documentation](https://github.com/rdxhemadri/Fake-News-Detection-System/tree/main/benchmark)
for every raw result.

## Limits on this hosted demo

- **Rate limit:** 10 analysis requests per minute per client IP; 429 responses
  include `Retry-After`.
- **Queue:** at most 2 analyses run at once; extra requests wait up to 20 s
  and then receive 503 with `Retry-After` instead of piling up.
- **Privacy:** audits and evidence snapshots are kept in memory only and
  vanish on restart. Do not paste private or sensitive text. The Space's own
  platform logs may retain request metadata.
- **Inputs:** text/URL checks and image/video/audio media checks via the web
  form; batch API calls are capped at 3 items. File size caps stay at the
  defaults (2 MB text, 50 MB media).
- **Cold starts:** models are downloaded on first use; the first request after
  a restart or sleep is slow. The free CPU hardware may pause after inactivity.

## API

```bash
curl -s -X POST "https://<space-subdomain>.hf.space/api/predict" \\
  -H "Content-Type: application/json" \\
  -d '{{"text": "The ministry confirmed the campaign starts in April."}}'
```

The API is public but rate-limited and capped; for real use, clone the
repository or `pip install fake-news-detection-system` and run it locally.

## Source, license and security

- Source, issues and docs: <https://github.com/rdxhemadri/Fake-News-Detection-System>
- License: MIT (models have their own licenses; see `MODEL_LICENSES.md` in the repository).
- No API keys or secrets are stored in this Space or sent to the browser.
"""

DEMO_ENV = (
    "ENV FND_DEMO_MODE=true \\\n"
    "    FND_RATE_LIMIT_PER_MINUTE=10 \\\n"
    "    FND_MAX_CONCURRENT_ANALYSES=2 \\\n"
    "    FND_ANALYSIS_QUEUE_TIMEOUT=20 \\\n"
    "    FND_TRUST_PROXY=true\n\n"
)

RUNTIME_FILES = ("Dockerfile", "app.py", "requirements-container.lock", ".dockerignore")
RUNTIME_DIRS = ("fnd", "templates", "static", "models")


def space_dockerfile(text: str) -> str:
    """Return the runtime Dockerfile with the demo env block before CMD."""
    marker = 'CMD ["gunicorn"'
    if marker not in text:
        raise ValueError("Dockerfile does not contain the expected gunicorn CMD")
    if "FND_DEMO_MODE" in text:
        return text
    return text.replace(marker, DEMO_ENV + marker, 1)


def _ignore(_directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name == "__pycache__" or name.endswith(".pyc")}


def stage_space(output_dir: Path, *, repo_root: Path = ROOT) -> Path:
    """Copy the minimal runtime tree and Space metadata into ``output_dir``."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in RUNTIME_FILES:
        source = repo_root / name
        if not source.is_file():
            raise FileNotFoundError(f"missing runtime file: {source}")
        shutil.copy2(source, output_dir / name)
    for name in RUNTIME_DIRS:
        source = repo_root / name
        if not source.is_dir():
            raise FileNotFoundError(f"missing runtime directory: {source}")
        shutil.copytree(source, output_dir / name, ignore=_ignore)
    dockerfile = output_dir / "Dockerfile"
    dockerfile.write_text(
        space_dockerfile(dockerfile.read_text(encoding="utf-8")), encoding="utf-8"
    )
    (output_dir / "README.md").write_text(SPACE_README, encoding="utf-8")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        required=True,
        help="Directory to create for the Space repository (must be empty or missing)",
    )
    args = parser.parse_args(argv)
    staged = stage_space(Path(args.output))
    files = sum(1 for path in staged.rglob("*") if path.is_file())
    print(f"Staged Hugging Face Space in {staged} ({files} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
