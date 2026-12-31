# CPU image. Models are downloaded on first use and cached in the HF_HOME volume.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    FND_HOST=0.0.0.0 \
    FND_PORT=5000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl ffmpeg libxml2-dev libxslt1-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-ml.txt ./
COPY requirements.lock ./
# Core dependencies are installed from the hash-pinned lock; ML extras and the
# Redis client (needed by docker-compose.yml) follow. requirements-ml.txt still
# includes requirements.txt for local installs; pip keeps the locked versions.
RUN pip install --no-cache-dir --require-hashes -r requirements.lock \
    && pip install --no-cache-dir -r requirements-ml.txt "redis>=5.0"

COPY . .

RUN useradd --create-home app \
    && mkdir -p /home/app/.cache/huggingface /app/audit \
    && chown -R app:app /app /home/app/.cache
USER app

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:5000/livez || exit 1

# One worker: each extra worker keeps its own copy of the models in memory.
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "120", \
     "--graceful-timeout", "30", "--keep-alive", "5", \
     "--access-logfile", "-", "--error-logfile", "-", \
     "--bind", "0.0.0.0:5000", "app:app"]
