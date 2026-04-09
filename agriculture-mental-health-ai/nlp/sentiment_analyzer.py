"""
sentiment_analyzer.py — NLP-based sentiment analysis for farmer mental health assessment.

Uses a lexicon-based approach designed specifically for agricultural stress contexts.
Augments standard sentiment analysis with domain-specific vocabulary around:
  - Crop failure, drought, debt
  - Seasonal stress patterns
  - Rural/agricultural terminology

In production: integrates with Scikit-learn TF-IDF + SVM or BERT-based models.
"""

import re
import math
from typing import Tuple
from app.models import SentimentResult


# ─── Sentiment Lexicons ───────────────────────────────────────────────────────

# Agriculture-specific negative terms (weighted)
AGRI_NEGATIVE = {
    # Crop / weather
    "drought":         -0.9, "flood":          -0.8, "pest":            -0.7,
    "blight":          -0.8, "crop failure":   -1.0, "crop loss":       -0.95,
    "ruined crop":     -1.0, "damaged crop":   -0.9, "no harvest":      -0.95,
    "failed harvest":  -1.0, "dry":            -0.4, "no rain":         -0.8,
    "waterlogged":     -0.7, "locust":         -0.9, "infestation":     -0.8,

    # Financial
    "debt":            -0.8, "loan":           -0.5, "unable to repay": -0.95,
    "bankrupt":        -1.0, "moneylender":    -0.7, "interest":        -0.4,
    "foreclosure":     -0.9, "seized":         -0.9, "lost land":       -1.0,
    "no money":        -0.8, "broke":          -0.8, "poverty":         -0.85,

    # Emotional
    "hopeless":        -1.0, "helpless":       -0.9, "worthless":       -0.95,
    "burden":          -0.8, "ashamed":        -0.8, "humiliated":      -0.85,
    "abandoned":       -0.9, "no support":     -0.8, "alone":           -0.7,
    "nobody cares":    -0.9, "no one":         -0.6, "isolated":        -0.8,

    # General negative
    "sad":             -0.6, "depressed":      -0.9, "anxious":         -0.7,
    "worried":         -0.6, "scared":         -0.7, "afraid":          -0.7,
    "crying":          -0.7, "pain":           -0.7, "suffer":          -0.8,
    "miserable":       -0.85, "terrible":      -0.75, "awful":          -0.75,
    "nightmare":       -0.8, "exhausted":      -0.7, "tired":           -0.4,
    "sick":            -0.6, "ill":            -0.5, "dying":           -0.9,
    "no hope":         -1.0, "give up":        -0.85, "can't go on":    -0.95,
}

AGRI_POSITIVE = {
    "good harvest":    0.9,  "rain":            0.5,  "yield":          0.6,
    "bumper crop":     1.0,  "government help": 0.7,  "subsidy":        0.6,
    "support":         0.5,  "family":          0.4,  "better":         0.5,
    "hope":            0.8,  "improve":         0.6,  "recover":        0.7,
    "relief":          0.7,  "help":            0.5,  "assist":         0.5,
    "happy":           0.7,  "good":            0.5,  "well":           0.4,
    "healthy":         0.6,  "strong":          0.5,  "confident":      0.7,
    "solution":        0.6,  "plan":            0.4,  "future":         0.4,
    "thankful":        0.7,  "grateful":        0.7,  "blessed":        0.8,
    "loan waiver":     0.9,  "debt relief":     0.9,  "insurance":      0.6,
}

# Negation words that flip sentiment
NEGATIONS = {"not", "no", "never", "nothing", "neither", "nor", "hardly",
             "barely", "scarcely", "don't", "doesn't", "didn't", "can't",
             "cannot", "won't", "wouldn't", "shouldn't", "isn't", "aren't"}

# Intensifiers that amplify sentiment
INTENSIFIERS = {"very": 1.5, "extremely": 1.8, "absolutely": 1.8,
                "completely": 1.7, "totally": 1.6, "really": 1.3,
                "so": 1.2, "too": 1.2, "quite": 1.1, "deeply": 1.5}


def _tokenize(text: str) -> list:
    return re.findall(r"\b\w+(?:'\w+)?\b", text.lower())


def _window_score(tokens: list, lexicon: dict) -> float:
    """Score text using sliding window with negation and intensifier handling."""
    score = 0.0
    total_weight = 0.0
    n = len(tokens)

    for i, token in enumerate(tokens):
        # Check for multi-word phrases (up to 3 words)
        for phrase_len in (3, 2, 1):
            if i + phrase_len <= n:
                phrase = " ".join(tokens[i: i + phrase_len])
                if phrase in lexicon:
                    phrase_score = lexicon[phrase]

                    # Check for negation in 3-word window before phrase
                    neg_window = tokens[max(0, i - 3): i]
                    if any(w in NEGATIONS for w in neg_window):
                        phrase_score *= -0.7   # flip and dampen

                    # Check for intensifier immediately before
                    if i > 0 and tokens[i - 1] in INTENSIFIERS:
                        phrase_score *= INTENSIFIERS[tokens[i - 1]]

                    weight = phrase_len  # longer phrases weighted more
                    score += phrase_score * weight
                    total_weight += weight
                    break

    return score / max(total_weight, 1)


def analyze_sentiment(text: str) -> SentimentResult:
    """
    Analyze sentiment of text with agricultural domain knowledge.

    Returns polarity (-1 to +1), subjectivity, label, and confidence.
    """
    if not text or not text.strip():
        return SentimentResult(0.0, 0.0, "neutral", 0.5)

    tokens = _tokenize(text)
    if not tokens:
        return SentimentResult(0.0, 0.0, "neutral", 0.5)

    # Score against both lexicons
    neg_score = _window_score(tokens, AGRI_NEGATIVE)
    pos_score = _window_score(tokens, AGRI_POSITIVE)

    # Combined polarity: net score normalised to [-1, +1]
    raw_polarity = pos_score + neg_score   # neg_score is already negative
    polarity = max(-1.0, min(1.0, raw_polarity * 2))  # scale up, clamp

    # Subjectivity: proportion of subjective (opinion) words found
    subjective_words = {"feel", "think", "believe", "seem", "appear",
                        "hope", "wish", "want", "need", "fear", "worry",
                        "sad", "happy", "angry", "hurt", "love", "hate"}
    subj_hits = sum(1 for t in tokens if t in subjective_words)
    subjectivity = min(1.0, subj_hits / max(len(tokens) * 0.1, 1))

    # Label
    if polarity >= 0.1:
        label = "positive"
    elif polarity <= -0.1:
        label = "negative"
    else:
        label = "neutral"

    # Confidence: based on how many lexicon hits we got
    total_hits = sum(1 for t in tokens if t in AGRI_NEGATIVE or t in AGRI_POSITIVE)
    confidence = min(0.95, 0.5 + (total_hits / max(len(tokens), 1)) * 2)

    return SentimentResult(
        polarity=round(polarity, 4),
        subjectivity=round(subjectivity, 4),
        label=label,
        confidence=round(confidence, 4),
    )
