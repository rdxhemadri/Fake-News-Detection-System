"""Lightweight Unicode script detection for pipeline routing.

This is intentionally a script heuristic, not a statistical language
identifier. It keeps the default install dependency-free and answers one
question reliably: does the input use a non-Latin script that the default
English-only models and cue lists were not built for?

For Devanagari, Hindi and Marathi (and other languages written in Devanagari)
cannot be separated by script alone, so the report names them together.
Latin-script languages other than English are currently treated as the default
English path; that limitation is documented in ``docs/MODELS.md``.
"""

from __future__ import annotations

import unicodedata

METHOD = "Unicode script heuristic"

# Ranges are checked in order. Combining marks are included where useful so
# vowel signs in Indic scripts count with their letters.
_SCRIPT_RANGES: tuple[tuple[int, int, str], ...] = (
    (0x0900, 0x097F, "Devanagari"),
    (0x0980, 0x09FF, "Bengali"),
    (0x0A00, 0x0A7F, "Gurmukhi"),
    (0x0A80, 0x0AFF, "Gujarati"),
    (0x0B00, 0x0B7F, "Odia"),
    (0x0B80, 0x0BFF, "Tamil"),
    (0x0C00, 0x0C7F, "Telugu"),
    (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"),
    (0x0D80, 0x0DFF, "Sinhala"),
    (0x0600, 0x06FF, "Arabic"),
    (0x0750, 0x077F, "Arabic"),
    (0x08A0, 0x08FF, "Arabic"),
    (0xFB50, 0xFDFF, "Arabic"),
    (0xFE70, 0xFEFF, "Arabic"),
    (0x0590, 0x05FF, "Hebrew"),
    (0x0400, 0x052F, "Cyrillic"),
    (0x0370, 0x03FF, "Greek"),
    (0x0530, 0x058F, "Armenian"),
    (0x10A0, 0x10FF, "Georgian"),
    (0x2D00, 0x2D2F, "Georgian"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x0E80, 0x0EFF, "Lao"),
    (0x1000, 0x109F, "Myanmar"),
    (0x1200, 0x137F, "Ethiopic"),
    (0x3040, 0x309F, "Hiragana"),
    (0x30A0, 0x30FF, "Katakana"),
    (0xAC00, 0xD7AF, "Hangul"),
    (0x1100, 0x11FF, "Hangul"),
    (0x3130, 0x318F, "Hangul"),
    (0x4E00, 0x9FFF, "Han"),
    (0x3400, 0x4DBF, "Han"),
    (0xF900, 0xFAFF, "Han"),
    (0x0041, 0x005A, "Latin"),
    (0x0061, 0x007A, "Latin"),
    (0x00C0, 0x024F, "Latin"),
    (0x1E00, 0x1EFF, "Latin"),
)

# script -> (representative language code, display name)
_SCRIPT_LANGUAGES: dict[str, tuple[str, str]] = {
    "Latin": ("en", "Latin script (default English path)"),
    "Devanagari": ("hi", "Hindi/Marathi (Devanagari)"),
    "Bengali": ("bn", "Bengali"),
    "Gurmukhi": ("pa", "Punjabi (Gurmukhi)"),
    "Gujarati": ("gu", "Gujarati"),
    "Odia": ("or", "Odia"),
    "Tamil": ("ta", "Tamil"),
    "Telugu": ("te", "Telugu"),
    "Kannada": ("kn", "Kannada"),
    "Malayalam": ("ml", "Malayalam"),
    "Sinhala": ("si", "Sinhala"),
    "Arabic": ("ar", "Arabic"),
    "Hebrew": ("he", "Hebrew"),
    "Cyrillic": ("ru", "Russian/Cyrillic"),
    "Greek": ("el", "Greek"),
    "Armenian": ("hy", "Armenian"),
    "Georgian": ("ka", "Georgian"),
    "Thai": ("th", "Thai"),
    "Lao": ("lo", "Lao"),
    "Myanmar": ("my", "Burmese"),
    "Ethiopic": ("am", "Amharic"),
    "Hiragana": ("ja", "Japanese"),
    "Katakana": ("ja", "Japanese"),
    "Japanese": ("ja", "Japanese"),
    "Hangul": ("ko", "Korean"),
    "Han": ("zh", "Chinese (Han)"),
    "Unknown": ("und", "Unknown script"),
}


def _script_for(char: str) -> str | None:
    codepoint = ord(char)
    for start, end, script in _SCRIPT_RANGES:
        if start <= codepoint <= end:
            return script
    name = unicodedata.name(char, "")
    if name.startswith("CJK "):
        return "Han"
    if name:
        first = name.split(" ", 1)[0].capitalize()
        if first not in {"Combining", "Modifier"}:
            return first
    return None


def _count_scripts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for char in text or "":
        category = unicodedata.category(char)
        if not category or category[0] not in {"L", "M"}:
            continue
        script = _script_for(char)
        if script is None:
            continue
        counts[script] = counts.get(script, 0) + 1
    return counts


def _merge_japanese(counts: dict[str, int]) -> dict[str, int]:
    if counts.get("Hiragana") or counts.get("Katakana"):
        kana = counts.get("Hiragana", 0) + counts.get("Katakana", 0)
        han = counts.get("Han", 0)
        if han and kana:
            merged = dict(counts)
            merged["Japanese"] = han + kana
            merged.pop("Han", None)
            merged.pop("Hiragana", None)
            merged.pop("Katakana", None)
            return merged
    return counts


def detect_language(text: str) -> dict[str, object]:
    """Return a script-based language report for ``text``.

    ``english`` is true for Latin-script inputs (the default pipeline path)
    and for inputs with no detectable letters. Non-Latin scripts report the
    dominant script, a representative language code/name, the share of
    letters it accounts for and whether another script is also present.
    """
    counts = _merge_japanese(_count_scripts(text))
    total = sum(counts.values())
    if not total:
        return {
            "checked": True,
            "script": "Unknown",
            "language": "und",
            "language_name": "Unknown script",
            "english": True,
            "detected": False,
            "confidence": 0.0,
            "mixed": False,
            "method": METHOD,
        }

    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    script, count = ordered[0]
    second = ordered[1][1] if len(ordered) > 1 else 0
    ratio = round(count / total, 3)
    code, name = _SCRIPT_LANGUAGES.get(script, ("und", script))
    return {
        "checked": True,
        "script": script,
        "language": code,
        "language_name": name,
        "english": script == "Latin",
        "detected": True,
        "confidence": ratio,
        "mixed": second > 0,
        "method": METHOD,
    }


def is_english(report: dict[str, object] | None) -> bool:
    """Return whether ``report`` should use the English-only fast path."""
    if not report:
        return True
    return bool(report.get("english", True))


def language_summary(report: dict[str, object]) -> str:
    """Human-readable one-line description for the verdict trail."""
    if not report.get("detected"):
        return "No letters detected; keeping the default pipeline path"
    name = str(report.get("language_name") or report.get("script") or "unknown")
    confidence = round(float(report.get("confidence", 0.0)) * 100)
    mixed = " (mixed scripts)" if report.get("mixed") else ""
    if report.get("english"):
        return f"{name} {confidence}%{mixed}; default English path"
    return f"{name} {confidence}%{mixed}; non-English script ({METHOD})"
