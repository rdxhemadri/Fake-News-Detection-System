"""Shared pytest fixtures."""

from __future__ import annotations

import shutil

import pytest
from helpers import FakeModel

from fnd.config import Settings
from fnd.detector import Detector


@pytest.fixture(autouse=True)
def _disable_dotenv(monkeypatch):
    """A developer's local .env file must not change test results."""
    monkeypatch.setenv("FND_DISABLE_DOTENV", "1")


@pytest.fixture(autouse=True)
def _restore_hf_offline_constant():
    """Undo the module-level HF offline flag set by ``configure_hf_offline``."""
    try:
        from huggingface_hub import constants as hf_constants
    except Exception:  # noqa: BLE001 - optional dependency
        yield
        return
    old = getattr(hf_constants, "HF_HUB_OFFLINE", False)
    yield
    hf_constants.HF_HUB_OFFLINE = old


@pytest.fixture(autouse=True)
def _hide_host_tools(monkeypatch):
    """Make tests independent of optional host binaries.

    CI runners, developer machines and containers disagree on whether
    ``ffmpeg``, ``ffprobe`` or ``node`` exist. Tests that need one must stub
    the command; this fixture keeps every other test on the same code path
    everywhere (for example ``extract_metadata``, which only calls ffprobe
    when ``shutil.which`` finds it).
    """
    real_which = shutil.which
    hidden = {"ffmpeg", "ffprobe", "node"}

    def hermetic_which(command, *args, **kwargs):
        if str(command) in hidden:
            return None
        return real_which(command, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", hermetic_which)


@pytest.fixture
def settings() -> Settings:
    return Settings(enable_web_check=False, cache_ttl_seconds=0, max_content_chars=5_000)


@pytest.fixture
def detector(settings: Settings) -> Detector:
    return Detector(
        settings,
        transformer=FakeModel("Fake", 91.5),
        legacy=FakeModel("Real", 60.0),
        web_checker=None,
    )
