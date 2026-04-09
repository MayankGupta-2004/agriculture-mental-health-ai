"""
models.py — Data models for the Agriculture Mental Health AI System
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional


class RiskLevel(Enum):
    LOW    = "low"
    MEDIUM = "medium"
    HIGH   = "high"


class EmotionType(Enum):
    NEUTRAL    = "neutral"
    STRESSED   = "stressed"
    ANXIOUS    = "anxious"
    DEPRESSED  = "depressed"
    HOPEFUL    = "hopeful"
    ANGRY      = "angry"
    FEARFUL    = "fearful"


class InputMode(Enum):
    TEXT  = "text"
    VOICE = "voice"


@dataclass
class SentimentResult:
    polarity: float          # -1.0 (very negative) to +1.0 (very positive)
    subjectivity: float      # 0.0 (objective) to 1.0 (subjective)
    label: str               # "positive" | "negative" | "neutral"
    confidence: float        # 0.0 – 1.0

    def to_dict(self) -> dict:
        return {
            "polarity":     round(self.polarity, 4),
            "subjectivity": round(self.subjectivity, 4),
            "label":        self.label,
            "confidence":   round(self.confidence, 4),
        }


@dataclass
class EmotionResult:
    primary_emotion: EmotionType
    scores: dict             # {emotion: score}  e.g. {"stressed": 0.72, ...}

    def to_dict(self) -> dict:
        return {
            "primary_emotion": self.primary_emotion.value,
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
        }


@dataclass
class LanguageInfo:
    detected_language: str   # ISO 639-1 code: "en", "hi", "mr", "pa", ...
    language_name: str       # "English", "Hindi", "Marathi", "Punjabi", ...
    confidence: float
    translated_text: Optional[str] = None   # English translation if not English

    def to_dict(self) -> dict:
        return {
            "detected_language": self.detected_language,
            "language_name":     self.language_name,
            "confidence":        round(self.confidence, 4),
            "translated_text":   self.translated_text,
        }


@dataclass
class RiskAssessment:
    risk_level: RiskLevel
    risk_score: float        # 0.0 – 1.0 composite score
    contributing_factors: List[str]
    sentiment: SentimentResult
    emotion: EmotionResult
    language_info: LanguageInfo
    recommendations: List[str]
    crisis_keywords_found: List[str]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    input_mode: InputMode = InputMode.TEXT
    original_text: str = ""
    analysis_text: str = ""  # English text used for analysis

    def to_dict(self) -> dict:
        return {
            "risk_level":             self.risk_level.value,
            "risk_score":             round(self.risk_score, 4),
            "contributing_factors":   self.contributing_factors,
            "sentiment":              self.sentiment.to_dict(),
            "emotion":                self.emotion.to_dict(),
            "language_info":          self.language_info.to_dict(),
            "recommendations":        self.recommendations,
            "crisis_keywords_found":  self.crisis_keywords_found,
            "timestamp":              self.timestamp,
            "input_mode":             self.input_mode.value,
            "original_text":          self.original_text,
        }
