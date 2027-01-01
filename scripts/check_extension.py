#!/usr/bin/env python3
"""Smoke-check the Manifest V3 extension for store submission safety.

Validates the manifest permission scope, icons and store metadata, and checks
the popup for safe DOM/URL handling and privacy copy. No browser required.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "extension"


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError(f"{path} is not a PNG")
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def check_manifest(errors: list[str]) -> None:
    manifest_path = EXT / "manifest.json"
    if not manifest_path.is_file():
        errors.append("extension/manifest.json is missing")
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"manifest.json is not valid JSON: {exc}")
        return
    if manifest.get("manifest_version") != 3:
        errors.append("manifest_version must be 3")
    permissions = manifest.get("permissions") or []
    for needed in ("activeTab", "scripting", "storage"):
        if needed not in permissions:
            errors.append(f"permissions is missing {needed!r}")
    host_permissions = manifest.get("host_permissions") or []
    for entry in host_permissions:
        if entry in {"<all_urls>", "*://*/*", "http://*/*", "https://*/*"}:
            errors.append(f"host_permissions is too broad: {entry!r}")
    if not manifest.get("optional_host_permissions"):
        errors.append("optional_host_permissions is required for remote API origins")
    for entry in manifest.get("optional_host_permissions") or []:
        if entry == "<all_urls>":
            errors.append("optional_host_permissions must not use <all_urls>")
    icons = manifest.get("icons") or {}
    for size in ("16", "32", "48", "128"):
        rel = icons.get(size)
        if not rel:
            errors.append(f"icons.{size} is missing")
            continue
        path = EXT / rel
        if not path.is_file():
            errors.append(f"icon file is missing: {rel}")
            continue
        try:
            width, height = png_size(path)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if (width, height) != (int(size), int(size)):
            errors.append(f"icon {rel} is {width}x{height}, expected {size}x{size}")
    action = manifest.get("action") or {}
    if action.get("default_popup") != "popup.html":
        errors.append("action.default_popup must be popup.html")
    default_icon = action.get("default_icon") or {}
    if not default_icon:
        errors.append("action.default_icon is missing")
    for rel in default_icon.values():
        if not (EXT / rel).is_file():
            errors.append(f"action icon file is missing: {rel}")


def check_firefox_manifest(errors: list[str]) -> None:
    """Validate the Firefox manifest fragment and store metadata."""
    fragment_path = EXT / "manifest.firefox.json"
    listing_path = EXT / "store" / "firefox-listing.json"
    if not fragment_path.is_file():
        errors.append("extension/manifest.firefox.json is missing")
        return
    try:
        fragment = json.loads(fragment_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"manifest.firefox.json is not valid JSON: {exc}")
        return
    extra_keys = set(fragment) - {"browser_specific_settings"}
    if extra_keys:
        errors.append(
            "manifest.firefox.json may only add browser_specific_settings; "
            f"unexpected keys: {sorted(extra_keys)}"
        )
    gecko = (fragment.get("browser_specific_settings") or {}).get("gecko") or {}
    if not isinstance(gecko.get("id"), str) or "@" not in str(gecko.get("id")):
        errors.append("manifest.firefox.json needs a gecko add-on id like name@example.org")
    if not gecko.get("strict_min_version"):
        errors.append("manifest.firefox.json needs browser_specific_settings.gecko.strict_min_version")
    consent = gecko.get("data_collection_permissions") or {}
    if consent.get("required") != ["none"]:
        errors.append(
            "manifest.firefox.json must declare gecko.data_collection_permissions.required=['none']"
        )
    firefox_text = fragment_path.read_text(encoding="utf-8")
    if "<all_urls>" in firefox_text:
        errors.append("manifest.firefox.json must not contain <all_urls>")
    if not listing_path.is_file():
        errors.append("extension/store/firefox-listing.json is missing")
        return
    try:
        listing = json.loads(listing_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"firefox-listing.json is not valid JSON: {exc}")
        return
    for field in (
        "name",
        "summary",
        "description",
        "categories",
        "homepage_url",
        "support_url",
        "privacy_policy",
        "permissions_rationale",
    ):
        if not listing.get(field):
            errors.append(f"firefox-listing.json is missing {field!r}")
    if listing.get("data_collection") != "none":
        errors.append("firefox-listing.json data_collection must be 'none'")
    if not str(listing.get("privacy_policy", "")).startswith("https://"):
        errors.append("firefox-listing.json privacy_policy must be a public https URL")


def check_popup(errors: list[str]) -> None:
    html_path = EXT / "popup.html"
    js_path = EXT / "popup.js"
    helpers_path = EXT / "popup_helpers.js"
    for path in (html_path, js_path, helpers_path):
        if not path.is_file():
            errors.append(f"{path.relative_to(ROOT)} is missing")
    if not (html_path.is_file() and js_path.is_file() and helpers_path.is_file()):
        return
    html = html_path.read_text(encoding="utf-8")
    js = js_path.read_text(encoding="utf-8")
    helpers = helpers_path.read_text(encoding="utf-8")
    if html.index("popup_helpers.js") > html.index("popup.js"):
        errors.append("popup_helpers.js must load before popup.js")
    for element_id in ("api-url", "api-key", "check", "clear-key", "status", "result", "privacy-note"):
        if f'id="{element_id}"' not in html:
            errors.append(f"popup.html is missing #{element_id}")
    if "innerHTML" in js:
        errors.append("popup.js must not use innerHTML")
    if "escapeHtml" in js:
        errors.append("popup.js must not rely on escapeHtml")
    for token in (
        "textContent",
        "createElement",
        "helpers.safeHttpUrl",
        "helpers.permissionPattern",
        "helpers.clampText",
        "MAX_PAGE_CHARS",
        "permissions.request",
        "storage.local.remove",
    ):
        if token not in js:
            errors.append(f"popup.js is missing expected safe behavior: {token}")
    if "innerHTML" in helpers:
        errors.append("popup_helpers.js must not use innerHTML")
    if "safeHttpUrl" not in helpers:
        errors.append("popup_helpers.js must define safeHttpUrl")
    if "javascript:" in js:
        errors.append("unexpected javascript: URL in popup.js")
    if "textContent" not in html and "privacy-note" not in html:
        errors.append("popup.html is missing privacy note")
    if shutil.which("node"):
        for path in (js_path, helpers_path):
            result = subprocess.run(
                ["node", "--check", str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                errors.append(f"node --check failed for {path.name}: {result.stderr.strip()}")


def check_store_and_privacy(errors: list[str]) -> None:
    listing_path = EXT / "store" / "listing.json"
    privacy_path = EXT / "PRIVACY.md"
    if not listing_path.is_file():
        errors.append("extension/store/listing.json is missing")
    else:
        try:
            listing = json.loads(listing_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"listing.json is not valid JSON: {exc}")
            listing = {}
        for field in (
            "name",
            "short_description",
            "detailed_description",
            "screenshots",
            "privacy_policy",
            "permissions_rationale",
        ):
            if not listing.get(field):
                errors.append(f"listing.json is missing {field!r}")
        if listing.get("category") not in {"Productivity", "Utilities", "Tools"}:
            errors.append("listing.json category should be a store category")
        screenshots = listing.get("screenshots") or []
        for name in screenshots:
            path = EXT / "store" / name
            if not path.is_file():
                errors.append(f"store screenshot is missing: {name}")
                continue
            try:
                width, height = png_size(path)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if width < 640 or height < 400:
                errors.append(f"screenshot {name} is too small: {width}x{height}")
        if listing.get("screenshots") and len(listing["screenshots"]) > 5:
            errors.append("listing.json has more than 5 screenshots")
    if not privacy_path.is_file():
        errors.append("extension/PRIVACY.md is missing")
    else:
        privacy = privacy_path.read_text(encoding="utf-8").lower()
        for phrase in ("visible text", "plaintext", "clear saved api key", "http", "firefox"):
            if phrase not in privacy:
                errors.append(f"PRIVACY.md is missing {phrase!r}")
    readme = EXT / "README.md"
    if not readme.is_file():
        errors.append("extension/README.md is missing")
    else:
        text = readme.read_text(encoding="utf-8")
        for phrase in ("optional_host_permissions", "plaintext", "Firefox", "innerHTML", "check_extension.py"):
            if phrase not in text:
                errors.append(f"extension/README.md is missing {phrase!r}")


def check_not_broad(errors: list[str]) -> None:
    manifest = (EXT / "manifest.json").read_text(encoding="utf-8")
    if "<all_urls>" in manifest:
        errors.append("manifest.json must not contain <all_urls>")
    if re.search(r'src\s*=\s*["\']https?://', (EXT / "popup.html").read_text(encoding="utf-8")):
        errors.append("popup.html must not load remote scripts or styles")


def main() -> int:
    errors: list[str] = []
    check_manifest(errors)
    check_firefox_manifest(errors)
    check_popup(errors)
    check_store_and_privacy(errors)
    if (EXT / "manifest.json").is_file():
        check_not_broad(errors)
    if errors:
        print("Extension check failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(
        "Extension check: OK (chromium + firefox manifests, icons, popup safety, "
        "store metadata, privacy)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
