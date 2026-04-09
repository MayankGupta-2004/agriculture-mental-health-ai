"""
emotion_detector.py — Emotion classification for farmer mental health context.

Classifies text into: neutral, stressed, anxious, depressed, hopeful, angry, fearful.
Uses keyword-based emotion lexicons tuned for agricultural and rural contexts.
"""

import re
from app.models import EmotionResult, EmotionType


# ─── Emotion Lexicons ─────────────────────────────────────────────────────────
# Each keyword maps to a score contribution (0–1) for that emotion

EMOTION_LEXICONS: dict = {
    EmotionType.STRESSED: {
        "pressure": 0.7, "overwhelmed": 0.9, "overloaded": 0.8, "too much": 0.8,
        "can't handle": 0.9, "breaking": 0.8, "stressed": 0.95, "stress": 0.9,
        "tension": 0.7, "burden": 0.8, "deadline": 0.6, "demands": 0.6,
        "exhausted": 0.7, "no rest": 0.7, "workload": 0.65, "unable to cope": 0.9,
        "crop schedule": 0.5, "harvest pressure": 0.7, "season pressure": 0.6,
        "debt pressure": 0.8, "loan pressure": 0.8, "market pressure": 0.65,
    },
    EmotionType.ANXIOUS: {
        "anxious": 0.95, "anxiety": 0.9, "nervous": 0.8, "worry": 0.75,
        "worried": 0.8, "panic": 0.9, "panicking": 0.9, "restless": 0.7,
        "uneasy": 0.7, "fear": 0.7, "scared": 0.75, "frightened": 0.8,
        "what if": 0.6, "uncertain": 0.65, "unsure": 0.6, "dread": 0.8,
        "trembling": 0.7, "shaking": 0.65, "can't sleep": 0.8,
        "insomnia": 0.75, "heart racing": 0.8, "racing thoughts": 0.75,
        "monsoon uncertain": 0.7, "price uncertainty": 0.65,
    },
    EmotionType.DEPRESSED: {
        "depressed": 1.0, "depression": 0.95, "hopeless": 0.95, "worthless": 0.9,
        "no point": 0.85, "meaningless": 0.85, "empty": 0.8, "numb": 0.8,
        "can't feel": 0.75, "lost interest": 0.9, "no motivation": 0.85,
        "withdrawn": 0.8, "isolated": 0.75, "no energy": 0.7, "give up": 0.9,
        "no future": 0.9, "dark": 0.65, "nothing matters": 0.9,
        "don't care": 0.75, "suicidal": 1.0, "end my life": 1.0,
        "want to die": 1.0, "no reason to live": 1.0, "tired of living": 1.0,
        "can't go on": 0.95, "rather be dead": 1.0,
    },
    EmotionType.HOPEFUL: {
        "hope": 0.8, "hopeful": 0.9, "optimistic": 0.85, "positive": 0.7,
        "better": 0.6, "improve": 0.7, "recovery": 0.75, "looking forward": 0.8,
        "will be fine": 0.7, "confident": 0.8, "believe": 0.6, "trust": 0.6,
        "support": 0.5, "help": 0.5, "solution": 0.7, "plan": 0.6,
        "new season": 0.65, "next harvest": 0.65, "loan waiver": 0.8,
        "government scheme": 0.7, "insurance claim": 0.7,
    },
    EmotionType.ANGRY: {
        "angry": 0.9, "anger": 0.85, "furious": 0.95, "rage": 0.9,
        "frustrated": 0.8, "frustration": 0.75, "unfair": 0.7, "cheated": 0.85,
        "betrayed": 0.85, "lied": 0.75, "corrupt": 0.8, "injustice": 0.8,
        "exploitation": 0.85, "no justice": 0.8, "fed up": 0.75,
        "blame": 0.65, "hate": 0.7, "disgusted": 0.75,
        "middleman cheating": 0.8, "wrong price": 0.7, "market rigged": 0.8,
    },
    EmotionType.FEARFUL: {
        "fear": 0.8, "fearful": 0.85, "terrified": 0.9, "horrified": 0.9,
        "terror": 0.9, "phobia": 0.8, "nightmare": 0.75, "scared": 0.8,
        "paralyzed": 0.8, "petrified": 0.9, "dreading": 0.8, "danger": 0.7,
        "threat": 0.7, "eviction": 0.85, "losing land": 0.9,
        "losing home": 0.9, "moneylender threat": 0.9, "forced sale": 0.85,
    },
    EmotionType.NEUTRAL: {
        "okay": 0.6, "fine": 0.5, "alright": 0.5, "managing": 0.5,
        "normal": 0.7, "usual": 0.6, "average": 0.5, "regular": 0.5,
    },
}


def _tokenize(text: str) -> list:
    return re.findall(r"\b\w+(?:'\w+)?\b", text.lower())


def detect_emotions(text: str) -> EmotionResult:
    """
    Detect the primary emotion and score all emotions in the text.
    """
    if not text or not text.strip():
        return EmotionResult(
            primary_emotion=EmotionType.NEUTRAL,
            scores={e.value: 0.0 for e in EmotionType},
        )

    text_lower = text.lower()
    tokens = _tokenize(text)

    raw_scores = {emotion: 0.0 for emotion in EmotionType}

    for emotion, lexicon in EMOTION_LEXICONS.items():
        score = 0.0
        for phrase, weight in lexicon.items():
            # Check both phrase and tokenised match
            if phrase in text_lower:
                # Longer phrases count more
                phrase_len = len(phrase.split())
                score += weight * (1 + (phrase_len - 1) * 0.3)
        raw_scores[emotion] = score

    # Normalise to sum = 1 if any score > 0
    total = sum(raw_scores.values())
    if total > 0:
        normalised = {e: round(v / total, 4) for e, v in raw_scores.items()}
    else:
        # Default to neutral
        normalised = {e: 0.0 for e in EmotionType}
        normalised[EmotionType.NEUTRAL] = 1.0

    primary = max(normalised, key=normalised.get)

    return EmotionResult(
        primary_emotion=primary,
        scores={e.value: v for e, v in normalised.items()},
    )
