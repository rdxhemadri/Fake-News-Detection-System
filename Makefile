.PHONY: help install install-ml install-platform run dev test lint link-check format check hooks train media-smoke factcheck-index docker clean

DB ?= data/factcheck.db

help:
	@echo "install     Install the web app dependencies"
	@echo "install-ml  Install the language model dependencies"
	@echo "install-platform  Install optional C2PA, Redis, PostgreSQL and media packages"
	@echo "run         Run the app on 127.0.0.1:5000"
	@echo "dev         Run the app with reload on 127.0.0.1:5000"
	@echo "test        Run the test suite"
	@echo "lint        Check style with ruff"
	@echo "link-check  Check README and docs links (local; use scripts/check_links.py --external for public URLs)"
	@echo "format      Format the code with ruff"
	@echo "check       Run lint and tests"
	@echo "hooks       Install the optional git pre-commit hook"
	@echo "train       Train the fallback model (DATA=path/to/news.csv)"
	@echo "media-smoke Run real image and video scoring with FFmpeg and a local model"
	@echo "factcheck-index  Build the local ClaimReview index (DB=data/factcheck.db)"
	@echo "docker      Build the Docker image"
	@echo "clean       Remove caches"

install:
	python -m pip install -r requirements-dev.txt

install-ml:
	python -m pip install -r requirements-ml.txt

install-platform:
	python -m pip install -r requirements-platform.txt

run:
	python app.py

dev:
	FND_DEBUG=true python app.py

test:
	python -m pytest

lint:
	ruff check .

link-check:
	python scripts/check_links.py

format:
	ruff check --fix .
	ruff format .

check: lint test

hooks:
	pre-commit install

train:
	python train.py --data $(DATA) --download-nltk

media-smoke:
	python scripts/media_smoke.py

factcheck-index:
	python scripts/build_factcheck_db.py --download --db $(DB)

docker:
	docker build -t fake-news-detector:latest .

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
