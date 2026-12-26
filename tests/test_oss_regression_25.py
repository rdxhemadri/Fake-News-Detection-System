import importlib
from types import SimpleNamespace
from unittest.mock import Mock

from fnd.app import create_app
from fnd.config import Settings
from fnd.detector import Detector


def test_web_only_readiness_checks_search_dependency_without_a_query(monkeypatch):
    settings = Settings(enable_transformer=False, enable_legacy=False)
    import_module = importlib.import_module
    search_module = None

    def load_module(name, package=None):
        if name != "ddgs":
            return import_module(name, package)
        if search_module is None:
            raise ModuleNotFoundError("No module named 'ddgs'")
        return search_module

    monkeypatch.setattr(importlib, "import_module", load_module)
    client = create_app(settings).test_client()
    ready = client.get("/readyz")
    assert ready.status_code == 503
    assert ready.get_json()["engines"]["web"] == "missing"
    assert client.get("/health").get_json()["status"] == "degraded"

    search_module = SimpleNamespace(DDGS=Mock())
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.get_json()["engines"]["web"] == "ready"
    search_module.DDGS.assert_not_called()

    detector = Detector(settings, web_checker=lambda text: None)
    unverified = create_app(settings, detector=detector).test_client().get("/readyz")
    assert unverified.status_code == 503
    assert unverified.get_json()["engines"]["web"] == "enabled"
