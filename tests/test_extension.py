from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extension"


def test_extension_check_script_passes():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_extension.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Extension check: OK" in result.stdout


def test_manifest_permissions_icons_and_optional_hosts():
    manifest = json.loads((EXT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert set(manifest["permissions"]) == {"activeTab", "scripting", "storage"}
    assert manifest["host_permissions"] == ["http://127.0.0.1/*", "http://localhost/*"]
    assert set(manifest["optional_host_permissions"]) == {"http://*/*", "https://*/*"}
    manifest_text = (EXT / "manifest.json").read_text(encoding="utf-8")
    assert "<all_urls>" not in manifest_text
    assert "https://*/*" not in manifest["host_permissions"]
    for size in (16, 32, 48, 128):
        path = EXT / "icons" / f"icon{size}.png"
        data = path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        width, height = struct.unpack(">II", data[16:24])
        assert (width, height) == (size, size)
    assert manifest["icons"]["128"] == "icons/icon128.png"
    assert manifest["action"]["default_icon"]["48"] == "icons/icon48.png"


def test_popup_js_avoids_innerhtml_and_validates_urls_and_size():
    popup = (EXT / "popup.js").read_text(encoding="utf-8")
    helpers = (EXT / "popup_helpers.js").read_text(encoding="utf-8")
    html = (EXT / "popup.html").read_text(encoding="utf-8")
    assert "innerHTML" not in popup
    assert "escapeHtml" not in popup
    assert "createElement" in popup and "textContent" in popup
    assert "safeHttpUrl" in popup and "permissionPattern" in popup
    assert "permissions.request" in popup
    assert "MAX_PAGE_CHARS" in popup
    assert "MAX_EVIDENCE_ITEMS" in helpers
    assert "http:" in helpers and "https:" in helpers
    assert "javascript:" not in popup
    assert "popup_helpers.js" in html
    assert html.index("popup_helpers.js") < html.index("popup.js")
    assert 'id="clear-key"' in html
    assert "plaintext" in html


def test_store_listing_screenshot_and_privacy_are_complete():
    listing = json.loads((EXT / "store" / "listing.json").read_text(encoding="utf-8"))
    for field in (
        "name",
        "short_description",
        "detailed_description",
        "category",
        "screenshots",
        "privacy_policy",
        "permissions_rationale",
    ):
        assert listing.get(field), field
    screenshot = EXT / "store" / listing["screenshots"][0]
    assert screenshot.is_file()
    data = screenshot.read_bytes()
    width, height = struct.unpack(">II", data[16:24])
    assert width >= 640 and height >= 400
    privacy = (EXT / "PRIVACY.md").read_text(encoding="utf-8").lower()
    for phrase in ("visible text", "plaintext", "clear saved api key", "no analytics", "firefox"):
        assert phrase in privacy, phrase
    readme = (EXT / "README.md").read_text(encoding="utf-8")
    for phrase in (
        "optional_host_permissions",
        "plaintext",
        "Firefox",
        "about:debugging",
        "check_extension.py",
        "build_extension.py",
    ):
        assert phrase in readme, phrase
    assert "Safari | Not supported" in readme


def test_popup_helpers_node_tests_when_node_is_available():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [node, "--test", str(EXT / "popup_helpers.test.js")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "fail 0" in result.stdout


def test_firefox_manifest_fragment_and_store_listing():
    fragment = json.loads((EXT / "manifest.firefox.json").read_text(encoding="utf-8"))
    assert set(fragment) == {"browser_specific_settings"}
    gecko = fragment["browser_specific_settings"]["gecko"]
    assert "@" in gecko["id"]
    assert gecko["strict_min_version"] == "140.0"
    assert gecko["data_collection_permissions"] == {"required": ["none"]}
    listing = json.loads((EXT / "store" / "firefox-listing.json").read_text(encoding="utf-8"))
    assert listing["data_collection"] == "none"
    assert listing["privacy_policy"].startswith("https://")


def test_build_extension_packages_both_manifests_deterministically(tmp_path):
    import hashlib
    import zipfile

    script = ROOT / "scripts" / "build_extension.py"
    first = subprocess.run(
        [sys.executable, str(script), "--out", str(tmp_path / "a"), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 0, first.stderr
    result = json.loads(first.stdout)
    assert set(result["packages"]) == {"chromium", "firefox"}
    version = json.loads((EXT / "manifest.json").read_text(encoding="utf-8"))["version"]
    for name in ("chromium", "firefox"):
        path = Path(result["packages"][name]["path"])
        assert path.is_file()
        assert path.name == f"fake-news-detection-{name}-{version}.zip"
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            assert {"manifest.json", "popup.html", "popup.js", "popup_helpers.js", "popup.css"} <= names
            assert "store/listing.json" not in names
            assert "manifest.firefox.json" not in names
            manifest = json.loads(archive.read("manifest.json"))
        assert manifest["manifest_version"] == 3
        if name == "firefox":
            gecko = manifest["browser_specific_settings"]["gecko"]
            assert gecko["data_collection_permissions"] == {"required": ["none"]}
            assert gecko["strict_min_version"] == "140.0"
        else:
            assert "browser_specific_settings" not in manifest
        assert manifest["permissions"] == ["activeTab", "scripting", "storage"]

    second = subprocess.run(
        [sys.executable, str(script), "--out", str(tmp_path / "b"), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    second_result = json.loads(second.stdout)
    for name in ("chromium", "firefox"):
        a = Path(result["packages"][name]["path"]).read_bytes()
        b = Path(second_result["packages"][name]["path"]).read_bytes()
        assert hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest()
