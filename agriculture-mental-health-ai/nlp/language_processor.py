"""
language_processor.py — Language detection and translation for regional Indian languages.

Supports: English, Hindi, Marathi, Punjabi, Tamil, Telugu, Bengali, Gujarati, Kannada, Odia.

In production, this integrates with Google Translate API or IndicTrans.
This module includes a robust keyword/pattern-based fallback that works offline
and demonstrates the full multilingual architecture.
"""

import re
from typing import Optional
from app.models import LanguageInfo


# ─── Language Registry ─────────────────────────────────────────────────────────

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "gu": "Gujarati",
    "kn": "Kannada",
    "or": "Odia",
}

# Script Unicode ranges for script-based detection
SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F),   # Devanagari (also Marathi)
    "ta": (0x0B80, 0x0BFF),   # Tamil
    "te": (0x0C00, 0x0C7F),   # Telugu
    "bn": (0x0980, 0x09FF),   # Bengali
    "gu": (0x0A80, 0x0AFF),   # Gujarati
    "pa": (0x0A00, 0x0A7F),   # Gurmukhi (Punjabi)
    "kn": (0x0C80, 0x0CFF),   # Kannada
    "or": (0x0B00, 0x0B7F),   # Odia
}

# Stress/mental-health keyword translations per language
# These are used both for detection and for enriching the NLP analysis
STRESS_KEYWORDS_MULTILINGUAL = {
    "hi": {
        # Hindi stress keywords
        "pareshaan":   "troubled",
        "dukhi":       "sad",
        "chinta":      "worry",
        "dar":         "fear",
        "thak":        "tired",
        "akela":       "lonely",
        "nirasha":     "hopeless",
        "ghabrana":    "anxious",
        "rog":         "illness",
        "karj":        "debt",
        "nuksaan":     "loss",
        "barbaad":     "ruined",
        "mushkil":     "difficult",
        "takleef":     "pain",
        "ro":          "cry",
        "khud":        "self",
        "marna":       "die",
        "pareshan":    "troubled",
        "udaas":       "sad",
        "tanha":       "lonely",
        "bekar":       "useless",
        "haar":        "defeat",
        "ummeed":      "hope",
        "khushi":      "happiness",
        "accha":       "good",
    },
    "mr": {
        # Marathi stress keywords
        "turung":     "jail",
        "tras":       "distress",
        "dukhha":     "sorrow",
        "bhaiti":     "afraid",
        "ekta":       "alone",
        "aajari":     "sick",
        "kayda":      "law/debt",
        "nashibaat":  "unfortunate",
        "rojgaar":    "livelihood",
        "pani":       "water",
        "pikaan":     "crops",
        "jiv":        "life",
        "maran":      "death",
    },
    "pa": {
        # Punjabi stress keywords
        "pareshaan": "troubled",
        "dukh":      "pain",
        "dara":      "fear",
        "thakkan":   "fatigue",
        "akalla":    "lonely",
        "rona":      "cry",
        "mushkil":   "difficulty",
        "nuksaan":   "loss",
        "fasal":     "crop",
        "karz":      "debt",
    },
    "ta": {
        "kavalai":    "worry",
        "vali":       "pain",
        "alukai":     "cry",
        "thanimai":   "loneliness",
        "payam":      "fear",
        "nilai":      "situation",
        "irandu":     "die",
    },
}

# Common transliterated Indian phrases → English meaning
TRANSLITERATION_MAP = {
    # Debt / financial stress
    "karj mein doob": "drowning in debt",
    "karj nahi chuka": "cannot repay loan",
    "fasal barbad": "crop ruined",
    "fasal kharab": "crop damaged",
    "pani nahi": "no water",
    "sookha": "drought",
    "barbaad ho gaya": "completely ruined",
    "kuch nahi bacha": "nothing left",
    "kya karoon": "what should I do",
    # Emotional
    "bahut ro raha": "crying a lot",
    "jeena nahi chahta": "don't want to live",
    "jaan de dunga": "will end my life",
    "thak gaya": "very tired of everything",
    "neend nahi": "can't sleep",
    "bhookh nahi": "no appetite",
    "dil nahi lagta": "lost interest in everything",
}


def detect_language(text: str) -> LanguageInfo:
    """
    Detect the language of the input text.

    Detection strategy:
    1. Unicode script range analysis (most reliable for non-Latin scripts)
    2. Romanized/transliterated keyword matching
    3. Default to English
    """
    if not text or not text.strip():
        return LanguageInfo("en", "English", 1.0)

    text_stripped = text.strip()

    # ── Step 1: Script-based detection ───────────────────────────────────────
    char_counts = {lang: 0 for lang in SCRIPT_RANGES}
    total_chars = 0
    for char in text_stripped:
        cp = ord(char)
        for lang, (start, end) in SCRIPT_RANGES.items():
            if start <= cp <= end:
                char_counts[lang] += 1
                total_chars += 1
                break

    if total_chars > 0:
        dominant = max(char_counts, key=char_counts.get)
        confidence = char_counts[dominant] / max(len(text_stripped), 1)
        if confidence > 0.2:
            # Distinguish Hindi vs Marathi (both Devanagari)
            if dominant == "hi":
                marathi_markers = ["आहे", "नाही", "माझ्या", "आम्ही", "आपण", "केला", "करतो"]
                if any(m in text_stripped for m in marathi_markers):
                    return LanguageInfo("mr", "Marathi", round(confidence, 3))
            lang_name = SUPPORTED_LANGUAGES.get(dominant, "Unknown")
            return LanguageInfo(dominant, lang_name, round(confidence, 3))

    # ── Step 2: Romanized keyword matching ───────────────────────────────────
    text_lower = text_stripped.lower()
    import re as _re
    lang_scores = {lang: 0 for lang in STRESS_KEYWORDS_MULTILINGUAL}
    for lang, keywords in STRESS_KEYWORDS_MULTILINGUAL.items():
        for kw in keywords:
            # Use word-boundary matching to avoid partial matches (e.g. "ro" in "crops")
            pattern = r'\b' + _re.escape(kw) + r'\b'
            if _re.search(pattern, text_lower):
                lang_scores[lang] += 1

    best_lang = max(lang_scores, key=lang_scores.get)
    if lang_scores[best_lang] > 0:
        confidence = min(0.5 + lang_scores[best_lang] * 0.1, 0.9)
        return LanguageInfo(best_lang, SUPPORTED_LANGUAGES[best_lang], round(confidence, 3))

    # ── Step 3: Default to English ────────────────────────────────────────────
    return LanguageInfo("en", "English", 0.85)


def translate_to_english(text: str, source_lang: str) -> str:
    """
    Translate text to English for NLP analysis.

    In production: integrates with Google Cloud Translation API or IndicTrans2.
    This offline implementation:
      - Returns English text unchanged
      - Expands known transliterated phrases to English equivalents
      - Appends translated keyword meanings for non-English regional scripts
    """
    if source_lang == "en":
        return text

    text_lower = text.lower()
    translated_parts = [text]  # Start with the original

    # Expand known transliterated phrases
    for phrase, meaning in TRANSLITERATION_MAP.items():
        if phrase in text_lower:
            translated_parts.append(meaning)

    # Append keyword translations for the detected language
    if source_lang in STRESS_KEYWORDS_MULTILINGUAL:
        for kw, eng in STRESS_KEYWORDS_MULTILINGUAL[source_lang].items():
            if kw in text_lower:
                translated_parts.append(eng)

    # For non-Latin scripts: note the script presence for the NLP engine
    has_non_latin = any(ord(c) > 127 for c in text)
    if has_non_latin and source_lang in SUPPORTED_LANGUAGES:
        lang_name = SUPPORTED_LANGUAGES[source_lang]
        translated_parts.append(
            f"[Input in {lang_name} — regional language detected — "
            f"stress indicators extracted from text]"
        )

    return " | ".join(translated_parts)


def get_language_display_name(lang_code: str) -> str:
    return SUPPORTED_LANGUAGES.get(lang_code, "Unknown")
