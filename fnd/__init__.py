"""Fake news detection engine.

The package is split in small layers so that every stage can be tested and
replaced on its own:

``text_utils``   text normalisation helpers that need no heavy dependency.
``scraper``      URL validation and article extraction.
``web_check``    live cross-referencing against trusted outlets and fact-checkers.
``transformer``  the RoBERTa classifier (optional, loaded on first use).
``legacy``       the scikit-learn TF-IDF fallback (optional artifacts).
``ai_detect``    separate AI-generated text check (never changes Real/Fake).
``detector``     the pipeline that decides which stage wins.
``app``          the Flask application factory.
"""

from __future__ import annotations

__version__ = "0.3.0"

__all__ = ["__version__"]
