#!/usr/bin/env bash
# One-command local setup for Fake News Detection System.
#
# Usage:
#   ./scripts/quickstart.sh                # web app only, starts the server
#   ./scripts/quickstart.sh --ml           # also install local language models
#   ./scripts/quickstart.sh --ml --prefetch  # also download models (works offline later)
#   ./scripts/quickstart.sh --no-run       # set up only, do not start the app
set -euo pipefail

cd "$(dirname "$0")/.."

WITH_ML=0
PREFETCH=0
PREFETCH_SET="${PREFETCH_SET:-core}"
RUN=1
for arg in "$@"; do
    case "$arg" in
        --ml) WITH_ML=1 ;;
        --prefetch) PREFETCH=1 ;;
        --prefetch=*) PREFETCH=1; PREFETCH_SET="${arg#*=}" ;;
        --no-run) RUN=0 ;;
        -h|--help)
            sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python 3.11+ is required. Set PYTHON to your Python binary." >&2
    exit 1
fi

if [ ! -d .venv ]; then
    echo "Creating virtual environment in .venv ..."
    "$PYTHON" -m venv .venv
fi
VENV_PY=".venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    echo "Could not find $VENV_PY. Recreate .venv and try again." >&2
    exit 1
fi

"$VENV_PY" -m pip install --quiet --upgrade pip
if [ "$WITH_ML" = 1 ]; then
    echo "Installing web app and local language model dependencies ..."
    "$VENV_PY" -m pip install -r requirements-ml.txt
else
    echo "Installing web app dependencies (add --ml for local language models) ..."
    "$VENV_PY" -m pip install -r requirements.txt
fi

if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env from .env.example. Edit it to change settings."
fi

if [ "$WITH_ML" = 1 ] && ! command -v ffmpeg >/dev/null 2>&1; then
    echo "Note: FFmpeg is not installed. Image checks work; video keyframe checks need it (apt install ffmpeg)."
fi

if [ "$PREFETCH" = 1 ]; then
    if [ "$WITH_ML" != 1 ]; then
        echo "Note: prefetch needs the ML extras; rerun with --ml --prefetch." >&2
    fi
    echo "Downloading models for preset '$PREFETCH_SET' (so FND_OFFLINE=true works later) ..."
    "$VENV_PY" -m fnd models prefetch --set "$PREFETCH_SET"
fi

if [ "$RUN" = 0 ]; then
    echo "Setup complete. Start the app with: .venv/bin/python app.py"
    echo "Check readiness with: .venv/bin/python -m fnd doctor"
    exit 0
fi

echo "Starting the app on http://127.0.0.1:5000 (Ctrl+C to stop) ..."
exec "$VENV_PY" app.py
