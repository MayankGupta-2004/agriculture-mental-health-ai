"""
risk_classifier.py — 3-Tier Risk Classification Engine

Classifies farmer mental health risk into:
  LOW    — mild stress, manageable — informational recommendations
  MEDIUM — moderate anxiety/depression — professional guidance recommended
  HIGH   — crisis indicators present — immediate intervention required

The composite risk score combines:
  1. Sentiment polarity       (40% weight)
  2. Emotion scores           (30% weight)
  3. Crisis keyword detection (30% weight — hard override to HIGH)

In production: replace score_from_sentiment/emotions with a trained
Scikit-learn SVM or fine-tuned DistilBERT classifier.
"""

from typing import List, Tuple
from app.models import (
    RiskLevel, RiskAssessment, RiskAssessment,
    SentimentResult, EmotionResult, LanguageInfo,
    InputMode, EmotionType,
)


# ─── Crisis Keywords (trigger HIGH regardless of score) ──────────────────────

CRISIS_KEYWORDS = [
    # Suicidal ideation
    "suicide", "suicidal", "kill myself", "end my life", "take my life",
    "want to die", "wish i was dead", "rather be dead", "no reason to live",
    "can't live anymore", "tired of living", "life is worthless",
    "jaan de dunga", "jeena nahi chahta", "khud ko khatam", "marna chahta",
    "jivan nahi chahiye",
    # Crisis situations
    "losing everything", "lost everything", "last hope",
    "can't take it anymore", "no way out", "nothing left to live for",
    "family will be better without me",
]

# ─── Recommendation Database ──────────────────────────────────────────────────

RECOMMENDATIONS = {
    RiskLevel.LOW: [
        "Practice deep breathing: inhale for 4 seconds, hold for 4, exhale for 4.",
        "Connect with fellow farmers — sharing experiences can reduce stress.",
        "Take short breaks during peak work hours (morning/evening field work).",
        "Stay hydrated and maintain regular meal timings.",
        "Explore government crop insurance schemes — Pradhan Mantri Fasal Bima Yojana (PMFBY).",
        "Contact your local Krishi Vigyan Kendra (KVK) for weather and crop guidance.",
        "Keep a simple daily journal to track your feelings and farm progress.",
    ],
    RiskLevel.MEDIUM: [
        "Speak with a trusted family member, friend, or village elder today.",
        "Contact the iCall helpline: 9152987821 (free, confidential, multilingual).",
        "Visit your nearest Primary Health Centre (PHC) — mental health support is free.",
        "Contact Kisan Call Centre: 1800-180-1551 (toll-free) for agricultural and welfare support.",
        "Apply for PM-KISAN or state relief schemes — financial stress is a key trigger.",
        "Try to get 7–8 hours of sleep and eat regular meals even during difficult times.",
        "Avoid making major financial decisions when feeling overwhelmed — seek advice first.",
        "Engage in a community activity — a temple visit, village meeting, or cooperative.",
    ],
    RiskLevel.HIGH: [
        "⚠️  IMMEDIATE ACTION: Please call iCall now: 9152987821 (free, confidential).",
        "⚠️  Call Vandrevala Foundation 24/7 helpline: 1860-2662-345.",
        "⚠️  Call NIMHANS helpline: 080-46110007.",
        "⚠️  Visit the nearest hospital emergency department if you feel unsafe.",
        "⚠️  Tell a trusted person — family member, friend, or neighbour — how you feel RIGHT NOW.",
        "Government crisis support: PM-KISAN helpline 155261 | Kisan Suvidha App.",
        "Debt relief: Contact your bank's agricultural officer for loan restructuring.",
        "You are not alone — thousands of farmers face these challenges. Help is available.",
    ],
}


# ─── Risk Classifier ──────────────────────────────────────────────────────────

def _score_from_sentiment(sentiment: SentimentResult) -> float:
    """Convert sentiment polarity to a 0–1 risk contribution."""
    # polarity: -1 (very negative) → 1 risk; +1 (positive) → 0 risk
    return round((1.0 - sentiment.polarity) / 2.0, 4)


def _score_from_emotions(emotion: EmotionResult) -> float:
    """Derive risk contribution from emotion profile."""
    scores = emotion.scores
    high_risk_emotions = [
        EmotionType.DEPRESSED.value,
        EmotionType.FEARFUL.value,
    ]
    medium_risk_emotions = [
        EmotionType.ANXIOUS.value,
        EmotionType.STRESSED.value,
        EmotionType.ANGRY.value,
    ]
    low_risk_emotions = [
        EmotionType.NEUTRAL.value,
        EmotionType.HOPEFUL.value,
    ]

    risk = 0.0
    risk += sum(scores.get(e, 0) for e in high_risk_emotions) * 1.0
    risk += sum(scores.get(e, 0) for e in medium_risk_emotions) * 0.6
    risk += sum(scores.get(e, 0) for e in low_risk_emotions) * 0.0
    return round(min(risk, 1.0), 4)


def _detect_crisis_keywords(text: str) -> List[str]:
    """Return any crisis keywords found in the text."""
    text_lower = text.lower()
    return [kw for kw in CRISIS_KEYWORDS if kw in text_lower]


def _build_contributing_factors(
    sentiment: SentimentResult,
    emotion: EmotionResult,
    crisis_keywords: List[str],
    risk_level: RiskLevel,
) -> List[str]:
    """Build human-readable list of factors that contributed to the risk level."""
    factors = []

    if crisis_keywords:
        factors.append(f"Crisis language detected: {', '.join(crisis_keywords[:3])}")

    if sentiment.polarity < -0.5:
        factors.append(f"Strongly negative sentiment (score: {sentiment.polarity:.2f})")
    elif sentiment.polarity < -0.2:
        factors.append(f"Negative sentiment detected (score: {sentiment.polarity:.2f})")

    primary = emotion.primary_emotion.value
    primary_score = emotion.scores.get(primary, 0)
    if primary_score > 0.1:
        factors.append(f"Primary emotion: {primary.capitalize()} ({primary_score:.0%})")

    # Check for co-occurring high-risk emotions
    depression_score = emotion.scores.get(EmotionType.DEPRESSED.value, 0)
    anxiety_score = emotion.scores.get(EmotionType.ANXIOUS.value, 0)
    if depression_score > 0.2:
        factors.append(f"Depression indicators present ({depression_score:.0%})")
    if anxiety_score > 0.2:
        factors.append(f"Anxiety indicators present ({anxiety_score:.0%})")

    if not factors:
        factors.append("No significant distress indicators detected")

    return factors


def classify_risk(
    text: str,
    sentiment: SentimentResult,
    emotion: EmotionResult,
    language_info: LanguageInfo,
    input_mode: InputMode = InputMode.TEXT,
    original_text: str = "",
) -> RiskAssessment:
    """
    Classify the risk level and build the full RiskAssessment.

    Scoring (weights):
      sentiment_score  × 0.40
      emotion_score    × 0.30
      crisis_override  (if any crisis keyword → HIGH immediately)
    """
    # ── Crisis keyword hard-override ─────────────────────────────────────────
    crisis_keywords = _detect_crisis_keywords(text)
    if not crisis_keywords and original_text:
        crisis_keywords = _detect_crisis_keywords(original_text)

    if crisis_keywords:
        risk_level = RiskLevel.HIGH
        risk_score = 1.0
    else:
        # ── Composite score ───────────────────────────────────────────────────
        sentiment_score = _score_from_sentiment(sentiment)
        emotion_score   = _score_from_emotions(emotion)
        composite       = (sentiment_score * 0.40) + (emotion_score * 0.30)

        # Normalise composite: max possible from these weights = 0.70
        # Scale to 0–1 and apply thresholds
        normalised = min(composite / 0.70, 1.0)
        risk_score = round(normalised, 4)

        if normalised >= 0.65:
            risk_level = RiskLevel.HIGH
        elif normalised >= 0.35:
            risk_level = RiskLevel.MEDIUM
        else:
            risk_level = RiskLevel.LOW

    # ── Factors & recommendations ─────────────────────────────────────────────
    factors = _build_contributing_factors(sentiment, emotion, crisis_keywords, risk_level)
    recommendations = RECOMMENDATIONS[risk_level]

    return RiskAssessment(
        risk_level=risk_level,
        risk_score=risk_score,
        contributing_factors=factors,
        sentiment=sentiment,
        emotion=emotion,
        language_info=language_info,
        recommendations=recommendations,
        crisis_keywords_found=crisis_keywords,
        input_mode=input_mode,
        original_text=original_text or text,
        analysis_text=text,
    )
