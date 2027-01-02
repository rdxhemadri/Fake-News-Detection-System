# CPU image. Models are downloaded on first use and cached in the HF_HOME volume.
# Build with `--build-arg PREFETCH_MODELS=1` (and optionally
# `--build-arg PREFETCH_PRESET=core|english|all`) to bake the models into the
# image so the container can run with FND_OFFLINE=true.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ARG PREFETCH_MODELS=0
ARG PREFETCH_PRESET=core

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    FND_HOST=0.0.0.0 \
    FND_PORT=5000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl ffmpeg libxml2-dev libxslt1-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-container.lock ./
# Runtime, ML extras (Torch, Transformers, scikit-learn, pandas, numpy,
# Pillow) and the Redis client are installed from one hash-pinned lock.
# The lock pins CPU-only Torch, which lives on PyTorch's CPU wheel index;
# pip does not read the uv header comment, so pass the index explicitly.
RUN pip install --no-cache-dir --require-hashes -r requirements-container.lock --extra-index-url https://download.pytorch.org/whl/cpu

COPY . .

RUN useradd --create-home app \
    && mkdir -p /home/app/.cache/huggingface /app/audit \
    && chown -R app:app /app /home/app/.cache
USER app

# Optional offline image: download the requested model preset at build time.
# The default image stays small and downloads models on first use instead.
RUN if [ "$PREFETCH_MODELS" = "1" ]; then \
        python -m fnd models prefetch --set "$PREFETCH_PRESET"; \
    fi

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:5000/livez || exit 1

# One worker: each extra worker keeps its own copy of the models in memory.
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "120", \
     "--graceful-timeout", "30", "--keep-alive", "5", \
     "--access-logfile", "-", "--error-logfile", "-", \
     "--bind", "0.0.0.0:5000", "app:app"]
