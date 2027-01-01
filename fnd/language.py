"""Lightweight language detection for pipeline routing.

This is intentionally a small, dependency-free heuristic, not a full statistical
language identifier. It answers two routing questions:

1. Which Unicode script dominates the input?
2. For Latin-script input, is it English or another Latin-script language?

Non-Latin scripts are reported with a representative language code and always
route to the multilingual path (English-only stages are skipped). Latin-script
text is scored with compact stopword profiles for common languages plus
diacritic hints; when no profile is confident, the input keeps the default
English path with a low confidence value. The result never blocks analysis: it
only decides which stages run.
"""

from __future__ import annotations

import re
import unicodedata

METHOD = "Unicode script heuristic + Latin stopword profiles"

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

# Compact stopword profiles for Latin-script routing. Words are folded to
# ASCII-like lowercase before matching (see _fold_token).
_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        ["the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up", "out", "if", "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time", "no", "just", "him", "know", "take", "people", "into", "year", "your", "good", "some", "could", "them", "see", "other", "than", "then", "now", "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two", "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any", "these", "give", "day", "most", "us", "is", "are", "was", "were", "has", "had", "been", "said", "says", "may", "more", "must", "should"]
    ),
    "es": frozenset(
        ["el", "la", "de", "que", "y", "a", "en", "un", "una", "los", "las", "del", "se", "por", "con", "no", "para", "como", "mas", "pero", "sus", "le", "ya", "o", "este", "si", "porque", "esta", "entre", "cuando", "muy", "sin", "sobre", "tambien", "me", "hasta", "hay", "donde", "quien", "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos", "e", "esto", "mi", "antes", "algunos", "que", "unos", "yo", "otro", "otras", "otra", "el", "tanto", "esa", "estos", "mucho", "quienes", "nada", "muchos", "cual", "poco", "ella", "estar", "estas", "algunas", "algo", "nosotros", "mis", "tu", "te", "ti", "tus", "ellas", "os", "su", "suyo", "suya", "nuestro", "nuestra", "vuestro", "vuestra", "esos", "esas", "estoy", "estas", "esta", "estamos", "estan", "fue", "fueron", "era", "eran", "ser", "son", "es", "al", "lo", "gobierno", "hoy", "nueva", "nuevo", "anuncio", "anunciado", "medidas", "ciudadanos"]
    ),
    "fr": frozenset(
        ["le", "la", "les", "de", "des", "du", "un", "une", "et", "en", "est", "que", "qui", "dans", "pour", "pas", "sur", "au", "aux", "avec", "ce", "ces", "cette", "il", "elle", "ils", "elles", "nous", "vous", "je", "tu", "on", "se", "sa", "son", "ses", "leur", "leurs", "mais", "ou", "ou", "donc", "or", "ni", "car", "ne", "plus", "par", "comme", "sans", "sous", "entre", "vers", "chez", "tout", "tous", "toute", "toutes", "etre", "avoir", "fait", "faites", "dit", "aussi", "bien", "encore", "deja", "tres", "meme", "autre", "autres", "deux", "trois", "pays", "gouvernement", "annonce", "annonce", "nouvelle", "nouveau", "mesures", "citoyens"]
    ),
    "de": frozenset(
        ["der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer", "eines", "und", "oder", "aber", "in", "im", "am", "an", "auf", "aus", "bei", "mit", "nach", "von", "vor", "zu", "zum", "zur", "fur", "uber", "unter", "durch", "gegen", "ohne", "um", "ist", "sind", "war", "waren", "wird", "werden", "wurde", "wurden", "hat", "haben", "hatte", "hatten", "sein", "seine", "seinem", "seinen", "seiner", "nicht", "kein", "keine", "auch", "noch", "schon", "nur", "sehr", "mehr", "wie", "als", "wenn", "dass", "weil", "damit", "ob", "so", "wir", "ich", "er", "sie", "es", "ihr", "ihre", "ihrem", "ihren", "dieser", "diese", "dieses", "diesen", "diesem", "heute", "neue", "neuen", "neuer", "regierung", "sagte", "sagt", "burger", "massnahme"]
    ),
    "pt": frozenset(
        ["o", "a", "os", "as", "um", "uma", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "por", "pelo", "pela", "para", "com", "sem", "sobre", "entre", "ate", "depois", "antes", "que", "quem", "qual", "quando", "onde", "como", "porque", "pois", "mas", "ou", "e", "se", "nao", "sim", "mais", "muito", "muita", "pouco", "tambem", "ja", "ainda", "so", "apenas", "seu", "sua", "seus", "suas", "este", "esta", "estes", "estas", "esse", "essa", "isso", "aquele", "aquela", "ele", "ela", "eles", "elas", "eu", "tu", "voce", "nos", "voces", "foi", "foram", "e", "sao", "era", "eram", "ser", "estar", "tem", "tinham", "tinha", "disse", "governo", "anunciou", "hoje", "nova", "novo", "medidas", "cidadaos"]
    ),
    "it": frozenset(
        ["il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "del", "dello", "della", "dei", "degli", "delle", "a", "al", "allo", "alla", "ai", "agli", "alle", "da", "dal", "dallo", "dalla", "dai", "dagli", "dalle", "in", "nel", "nello", "nella", "nei", "negli", "nelle", "su", "sul", "sullo", "sulla", "sui", "sugli", "sulle", "per", "tra", "fra", "con", "senza", "contro", "e", "ed", "o", "ma", "pero", "perche", "che", "chi", "cui", "non", "piu", "molto", "anche", "ancora", "gia", "solo", "come", "dove", "quando", "questo", "questa", "questi", "queste", "quello", "quella", "e", "sono", "era", "erano", "essere", "ha", "hanno", "aveva", "disse", "governo", "oggi", "nuova", "nuovo", "misura", "misure", "cittadini"]
    ),
    "nl": frozenset(
        ["de", "het", "een", "en", "van", "in", "op", "aan", "met", "voor", "door", "over", "onder", "tussen", "naar", "bij", "uit", "om", "tot", "dat", "die", "dit", "deze", "hij", "zij", "ze", "wij", "jullie", "ik", "jij", "u", "zijn", "haar", "hun", "ons", "niet", "geen", "wel", "ook", "nog", "al", "maar", "of", "want", "omdat", "als", "dan", "toen", "nu", "hier", "daar", "wie", "wat", "waar", "hoe", "waarom", "is", "zijn", "was", "waren", "wordt", "worden", "werd", "werden", "heeft", "hebben", "had", "hadden", "kan", "kunnen", "zal", "zullen", "zei", "zegt", "regering", "vandaag", "nieuwe", "maatregel", "burgers"]
    ),
    "id": frozenset(
        ["yang", "dan", "di", "ini", "itu", "dengan", "untuk", "dari", "dalam", "pada", "ke", "oleh", "sebagai", "akan", "juga", "sudah", "telah", "tidak", "bukan", "ada", "adalah", "karena", "jika", "kalau", "agar", "supaya", "saat", "ketika", "setelah", "sebelum", "tetapi", "namun", "atau", "hanya", "lebih", "paling", "sangat", "bisa", "dapat", "harus", "perlu", "kami", "kita", "saya", "aku", "kamu", "anda", "mereka", "dia", "ia", "nya", "para", "semua", "beberapa", "banyak", "sedikit", "hari", "baru", "pemerintah", "mengumumkan", "kata", "ujar", "tahun", "orang"]
    ),
    "ms": frozenset(
        ["yang", "dan", "di", "ini", "itu", "dengan", "untuk", "dari", "dalam", "pada", "ke", "oleh", "sebagai", "akan", "juga", "sudah", "telah", "tidak", "bukan", "ada", "adalah", "kerana", "jika", "kalau", "supaya", "ketika", "selepas", "sebelum", "tetapi", "namun", "atau", "hanya", "lebih", "sangat", "boleh", "dapat", "mesti", "perlu", "kami", "kita", "saya", "aku", "kamu", "anda", "mereka", "dia", "ia", "para", "semua", "beberapa", "banyak", "hari", "baru", "kerajaan", "mengumumkan", "kata", "rakyat"]
    ),
    "tr": frozenset(
        ["ve", "bir", "bu", "da", "de", "icin", "ile", "cok", "daha", "en", "gibi", "olarak", "ama", "fakat", "veya", "ya", "ki", "mi", "mu", "degil", "var", "yok", "olan", "oldugu", "sonra", "once", "kadar", "gore", "ise", "ancak", "hem", "her", "hic", "bazi", "tum", "butun", "kendi", "biz", "siz", "onlar", "ben", "sen", "o", "su", "bunu", "bunun", "simdi", "bugun", "yeni", "hukumet", "acikladi", "dedi", "yil", "ulke", "insanlar"]
    ),
    "vi": frozenset(
        ["cua", "va", "la", "cac", "nhung", "mot", "trong", "ngoai", "tren", "duoi", "voi", "de", "cho", "tu", "den", "tai", "ve", "theo", "boi", "vi", "nen", "ma", "hoac", "khong", "co", "duoc", "da", "dang", "se", "nay", "do", "ay", "toi", "ban", "chung", "ho", "minh", "nguoi", "nuoc", "moi", "hom", "chinh", "phu", "cong", "bo", "bi", "bao", "ve", "dan"]
    ),
    "pl": frozenset(
        ["i", "w", "na", "do", "z", "ze", "sie", "nie", "to", "jest", "sa", "by", "dla", "od", "po", "za", "przez", "przy", "o", "a", "ale", "lub", "oraz", "jak", "co", "ktory", "ktora", "ktore", "tego", "tej", "tym", "jego", "jej", "ich", "nas", "was", "moj", "twoj", "swoj", "juz", "jeszcze", "tylko", "tez", "bardzo", "moze", "bedzie", "byc", "ma", "maja", "mial", "powiedzial", "dzisiaj", "nowy", "nowa", "nowe", "rzad", "kraj", "ludzie"]
    ),
    "ro": frozenset(
        ["si", "in", "de", "la", "cu", "pe", "pentru", "din", "care", "un", "o", "este", "sunt", "a", "al", "ai", "ale", "lui", "ei", "lor", "nu", "ca", "sa", "mai", "dar", "sau", "ca", "dupa", "inainte", "pana", "cand", "unde", "cum", "daca", "fi", "fost", "are", "au", "avea", "spus", "azi", "astazi", "nou", "noua", "guvernul", "tara", "oamenii", "masuri"]
    ),
    "sv": frozenset(
        ["och", "att", "det", "som", "en", "ett", "pa", "i", "for", "med", "till", "av", "den", "ar", "var", "inte", "om", "men", "eller", "sa", "fran", "vid", "over", "under", "mellan", "efter", "fore", "mot", "utan", "har", "hade", "ha", "kan", "kunde", "ska", "skulle", "vill", "blev", "blir", "sager", "sade", "nya", "idag", "regeringen", "landet", "manniskor"]
    ),
    "cs": frozenset(
        ["a", "v", "na", "se", "je", "ze", "to", "s", "z", "do", "pro", "od", "po", "za", "pri", "o", "ale", "nebo", "jako", "co", "ktery", "ktera", "ktere", "tohoto", "teto", "tim", "jeho", "jeji", "jejich", "nas", "vas", "muj", "tvuj", "svuj", "uz", "jeste", "jen", "take", "velmi", "muze", "bude", "byt", "ma", "maji", "mel", "rekl", "dnes", "novy", "nova", "nove", "vlada", "zeme", "lide"]
    ),
    "hu": frozenset(
        ["a", "az", "es", "hogy", "nem", "is", "de", "ha", "meg", "egy", "ez", "van", "volt", "lesz", "mint", "vagy", "mar", "meg", "csak", "minden", "nagyon", "lehet", "kell", "utan", "elott", "kozott", "alatt", "felett", "mellett", "nelkul", "altal", "miatt", "mi", "ti", "ok", "en", "te", "ezek", "azok", "uj", "ma", "kormany", "orszag", "emberek"]
    ),
}

_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "id": "Indonesian",
    "ms": "Malay",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "pl": "Polish",
    "ro": "Romanian",
    "sv": "Swedish",
    "cs": "Czech",
    "hu": "Hungarian",
}

# Diacritics that strongly point at one language in the profiles above. Shared
# accents (for example é in Spanish, French, Italian, Portuguese) are omitted
# on purpose; stopwords carry the decision there.
_LATIN_HINTS: dict[str, str] = {
    "es": "ñ¿¡",
    "fr": "çœèêëîïôûù",
    "de": "äöüß",
    "pt": "ãõ",
    "it": "ìò",
    "pl": "ąćęłńśźż",
    "tr": "ğış",
    "vi": "đăâêôơưảạậặẻẽẹỉĩịỏốồộớờợủứừửữựỳỵỷỹ",
    "ro": "ăâîșț",
    "cs": "čďěňřšťůž",
    "hu": "őű",
    "sv": "åäö",
}

_LATIN_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_FOLD_TRANSLATION = str.maketrans(
    {
        "đ": "d",
        "ø": "o",
        "ł": "l",
        "ß": "ss",
        "æ": "ae",
        "œ": "oe",
        "ı": "i",
    }
)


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


def _fold_token(token: str) -> str:
    decomposed = unicodedata.normalize("NFKD", token.lower())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.translate(_FOLD_TRANSLATION)


def _is_latin_word(token: str) -> bool:
    letters = [ch for ch in token if ch.isalpha()]
    if not letters:
        return False
    return all("LATIN" in unicodedata.name(ch, "") for ch in letters)


def _latin_language(text: str) -> dict[str, object]:
    """Identify a Latin-script language with stopword profiles.

    Returns ``language`` (code, ``"und"`` when undecided), ``language_name``,
    ``english`` (routing flag), ``confidence`` and ``margin``.
    """
    tokens = [
        folded
        for folded in (_fold_token(word) for word in _LATIN_TOKEN_RE.findall(text or ""))
        if folded and any(ch.isalpha() for ch in folded)
    ]
    if not tokens:
        return {
            "language": "und",
            "language_name": "Latin script (default English path)",
            "english": True,
            "confidence": 0.0,
            "margin": 0.0,
        }

    total = len(tokens)
    lower = (text or "").lower()
    token_set = set(tokens)
    scores: dict[str, float] = {}
    for code, words in _LATIN_STOPWORDS.items():
        matches = sum(1 for token in tokens if token in words)
        score = matches / total
        hint_chars = {ch for ch in _LATIN_HINTS.get(code, "") if ch in lower}
        if hint_chars:
            # A hint only counts when the text has Latin letters to score.
            score += min(0.2, 0.04 * len(hint_chars))
        scores[code] = score

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_code, best_score = ordered[0]
    second_score = ordered[1][1] if len(ordered) > 1 else 0.0
    english_score = scores.get("en", 0.0)
    margin = best_score - second_score

    if best_code == "en" and best_score >= 0.15:
        confidence = round(min(0.95, 0.4 + 0.8 * best_score + min(0.08, 0.4 * margin)), 3)
        return {
            "language": "en",
            "language_name": "English (Latin script)",
            "english": True,
            "confidence": confidence,
            "margin": round(margin, 3),
        }
    if (
        best_code != "en"
        and best_score >= 0.22
        and (best_score - english_score) >= 0.08
        and token_set
    ):
        name = _LANGUAGE_NAMES.get(best_code, best_code)
        confidence = round(
            min(0.9, 0.35 + 0.6 * best_score + min(0.08, 0.5 * margin)), 3
        )
        return {
            "language": best_code,
            "language_name": f"{name} (Latin script)",
            "english": False,
            "confidence": confidence,
            "margin": round(margin, 3),
        }
    # Undecided Latin script: keep the default English path, but report low
    # confidence and an unknown language code instead of guessing a language.
    confidence = round(max(0.25, min(0.55, 0.25 + max(best_score, english_score))), 3)
    return {
        "language": "und",
        "language_name": "Latin script (default English path)",
        "english": True,
        "confidence": confidence,
        "margin": round(margin, 3),
    }


def detect_language(text: str) -> dict[str, object]:
    """Return a language report for ``text``.

    Non-Latin scripts report the dominant script, a representative language
    code/name, the share of letters it accounts for and whether another script
    is also present. Latin-script text is scored against compact stopword
    profiles: confident non-English input gets ``english=False`` and routes to
    the multilingual path; undecided Latin-script input keeps the default
    English path with ``language="und"`` and low confidence.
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
            "route": "english",
            "method": METHOD,
        }

    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    script, count = ordered[0]
    second = ordered[1][1] if len(ordered) > 1 else 0
    ratio = round(count / total, 3)
    mixed = second > 0

    if script == "Latin":
        latin = _latin_language(text)
        english = bool(latin["english"])
        return {
            "checked": True,
            "script": "Latin",
            "language": latin["language"],
            "language_name": latin["language_name"],
            "english": english,
            "detected": True,
            "confidence": latin["confidence"],
            "mixed": mixed,
            "route": "english" if english else "multilingual",
            "latin_margin": latin["margin"],
            "method": METHOD,
        }

    code, name = _SCRIPT_LANGUAGES.get(script, ("und", script))
    return {
        "checked": True,
        "script": script,
        "language": code,
        "language_name": name,
        "english": False,
        "detected": True,
        "confidence": ratio,
        "mixed": mixed,
        "route": "multilingual",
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
    return (
        f"{name} {confidence}%{mixed}; non-English script input ({METHOD}); "
        "multilingual route"
    )
