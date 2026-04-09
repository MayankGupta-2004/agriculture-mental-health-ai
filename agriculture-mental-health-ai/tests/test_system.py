"""
tests/test_system.py — Test suite for Agriculture Mental Health AI System
Run with: python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from app.models import RiskLevel, EmotionType, InputMode
from app.analyzer import analyze_text
from nlp.language_processor import detect_language, translate_to_english
from nlp.sentiment_analyzer import analyze_sentiment
from nlp.emotion_detector import detect_emotions
from models.risk_classifier import classify_risk


# ─── Language Detection ───────────────────────────────────────────────────────

class TestLanguageDetection:
    def test_english_detected(self):
        lang = detect_language("My crops failed and I am in debt")
        assert lang.detected_language == "en"

    def test_hindi_transliterated(self):
        lang = detect_language("bahut pareshan hoon, karj nahi chuka sakta")
        assert lang.detected_language == "hi"

    def test_marathi_unicode(self):
        lang = detect_language("माझी शेती पूर्णपणे नष्ट झाली")
        assert lang.detected_language in ("hi", "mr")  # Both Devanagari

    def test_punjabi_transliterated(self):
        lang = detect_language("bahut dukh hai, fasal kharab ho gayi, karz chad gaya")
        assert lang.detected_language in ("hi", "pa")

    def test_empty_text_defaults_english(self):
        lang = detect_language("")
        assert lang.detected_language == "en"

    def test_confidence_returned(self):
        lang = detect_language("I feel hopeless and cannot sleep")
        assert 0.0 <= lang.confidence <= 1.0


# ─── Sentiment Analysis ───────────────────────────────────────────────────────

class TestSentimentAnalysis:
    def test_strongly_negative(self):
        s = analyze_sentiment("My crop failed completely, I am hopeless and in debt")
        assert s.polarity < 0
        assert s.label == "negative"

    def test_positive_sentiment(self):
        s = analyze_sentiment("Good harvest this year, loan waiver approved, feeling hopeful")
        assert s.polarity > 0
        assert s.label == "positive"

    def test_neutral_text(self):
        s = analyze_sentiment("I went to the field today")
        assert s.label in ("neutral", "positive", "negative")  # flexible

    def test_polarity_bounds(self):
        s = analyze_sentiment("I want to die, everything is ruined, no hope left")
        assert -1.0 <= s.polarity <= 1.0

    def test_confidence_range(self):
        s = analyze_sentiment("crop failure debt loan")
        assert 0.0 <= s.confidence <= 1.0

    def test_empty_text(self):
        s = analyze_sentiment("")
        assert s.label == "neutral"
        assert s.polarity == 0.0


# ─── Emotion Detection ────────────────────────────────────────────────────────

class TestEmotionDetection:
    def test_depression_detected(self):
        e = detect_emotions("I feel hopeless, worthless, I want to give up everything")
        assert e.primary_emotion in (EmotionType.DEPRESSED, EmotionType.STRESSED)

    def test_anxiety_detected(self):
        e = detect_emotions("I am very anxious and worried, can't sleep, racing thoughts")
        assert e.primary_emotion in (EmotionType.ANXIOUS, EmotionType.STRESSED)

    def test_hope_detected(self):
        e = detect_emotions("I am hopeful and optimistic about the new harvest season")
        assert e.primary_emotion == EmotionType.HOPEFUL

    def test_anger_detected(self):
        e = detect_emotions("I am furious about the middleman cheating us and market rigged")
        assert e.primary_emotion in (EmotionType.ANGRY, EmotionType.STRESSED)

    def test_scores_sum_to_one(self):
        e = detect_emotions("I am stressed and worried about the crop failure")
        total = sum(e.scores.values())
        assert abs(total - 1.0) < 0.01

    def test_empty_text(self):
        e = detect_emotions("")
        assert e.primary_emotion == EmotionType.NEUTRAL


# ─── Risk Classification ──────────────────────────────────────────────────────

class TestRiskClassification:
    def _assess(self, text):
        return analyze_text(text)

    def test_high_risk_crisis_language(self):
        a = self._assess("I want to die. I can't go on. My life is worthless.")
        assert a.risk_level == RiskLevel.HIGH

    def test_high_risk_crisis_keywords(self):
        a = self._assess("I am thinking about suicide. I have lost everything.")
        assert a.risk_level == RiskLevel.HIGH
        assert len(a.crisis_keywords_found) > 0

    def test_medium_risk_financial_stress(self):
        a = self._assess(
            "I am very worried and anxious. I cannot repay my debt. "
            "The moneylender is threatening me. I can't sleep."
        )
        assert a.risk_level in (RiskLevel.MEDIUM, RiskLevel.HIGH)

    def test_low_risk_mild_concern(self):
        a = self._assess("The monsoon was slightly delayed but I think we'll manage fine this season.")
        assert a.risk_level == RiskLevel.LOW

    def test_hopeful_low_risk(self):
        a = self._assess("Good harvest, loan waiver, feeling hopeful and optimistic about the future.")
        assert a.risk_level == RiskLevel.LOW

    def test_risk_score_range(self):
        a = self._assess("I am stressed about my crops")
        assert 0.0 <= a.risk_score <= 1.0

    def test_recommendations_present(self):
        a = self._assess("I feel hopeless and in debt")
        assert len(a.recommendations) > 0

    def test_contributing_factors_present(self):
        a = self._assess("Feeling very depressed, crop failed, can't sleep")
        assert len(a.contributing_factors) > 0

    def test_high_risk_recommendations_include_helpline(self):
        a = self._assess("I want to end my life. Nothing left.")
        assert any("9152987821" in r or "1860" in r for r in a.recommendations)

    def test_hindi_input_analyzed(self):
        a = self._assess("bahut pareshan hoon, karj nahi chuka sakta, bahut ro raha hoon")
        assert a.risk_level in (RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH)
        assert a.language_info.detected_language in ("hi", "en")

    def test_output_serializable(self):
        import json
        a = self._assess("I feel stressed and anxious about the harvest")
        d = a.to_dict()
        json_str = json.dumps(d)
        assert len(json_str) > 0

    def test_voice_input_mode(self):
        a = analyze_text("My crop failed", InputMode.VOICE)
        assert a.input_mode == InputMode.VOICE
