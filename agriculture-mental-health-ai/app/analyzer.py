"""
analyzer.py — Main Analysis Pipeline

Entry point for the full assessment:
  1. Language detection
  2. Translation to English
  3. Sentiment analysis
  4. Emotion detection
  5. Risk classification
  6. Recommendation generation

Usage:
    from app.analyzer import analyze_text
    result = analyze_text("My crops failed and I can't repay my loan")
    print(result.risk_level)
"""

from app.models import InputMode, RiskAssessment
from nlp.language_processor import detect_language, translate_to_english
from nlp.sentiment_analyzer import analyze_sentiment
from nlp.emotion_detector import detect_emotions
from models.risk_classifier import classify_risk


def analyze_text(text: str, input_mode: InputMode = InputMode.TEXT) -> RiskAssessment:
    """
    Run the complete mental health assessment pipeline on input text.

    Args:
        text:       Raw input text (any supported language)
        input_mode: InputMode.TEXT or InputMode.VOICE

    Returns:
        RiskAssessment with risk level, score, emotions, sentiment,
        contributing factors, and personalised recommendations.
    """
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    original_text = text.strip()

    # Step 1: Detect language
    language_info = detect_language(original_text)

    # Step 2: Translate to English for NLP analysis
    analysis_text = translate_to_english(original_text, language_info.detected_language)
    language_info.translated_text = analysis_text if language_info.detected_language != "en" else None

    # Step 3: Sentiment analysis
    sentiment = analyze_sentiment(analysis_text)

    # Step 4: Emotion detection
    emotion = detect_emotions(analysis_text)

    # Step 5: Risk classification + recommendations
    assessment = classify_risk(
        text=analysis_text,
        sentiment=sentiment,
        emotion=emotion,
        language_info=language_info,
        input_mode=input_mode,
        original_text=original_text,
    )

    return assessment


def format_assessment_report(assessment: RiskAssessment) -> str:
    """Format a RiskAssessment into a human-readable console report."""
    RISK_COLORS = {
        "low":    "\033[92m",   # green
        "medium": "\033[93m",   # yellow
        "high":   "\033[91m",   # red
    }
    RESET = "\033[0m"
    BOLD  = "\033[1m"
    CYAN  = "\033[96m"

    rl = assessment.risk_level.value
    color = RISK_COLORS.get(rl, "")

    lines = [
        "",
        f"{BOLD}{CYAN}{'='*58}{RESET}",
        f"{BOLD}  MENTAL HEALTH RISK ASSESSMENT REPORT{RESET}",
        f"{CYAN}{'='*58}{RESET}",
        "",
        f"  Risk Level   : {BOLD}{color}{rl.upper()}{RESET}  (score: {assessment.risk_score:.2f})",
        f"  Sentiment    : {assessment.sentiment.label.capitalize()} "
        f"(polarity: {assessment.sentiment.polarity:+.2f})",
        f"  Emotion      : {assessment.emotion.primary_emotion.value.capitalize()}",
        f"  Language     : {assessment.language_info.language_name}",
        f"  Input mode   : {assessment.input_mode.value.capitalize()}",
        "",
    ]

    if assessment.crisis_keywords_found:
        lines += [
            f"  {BOLD}\033[91m⚠  CRISIS KEYWORDS DETECTED{RESET}",
            f"     {', '.join(assessment.crisis_keywords_found[:5])}",
            "",
        ]

    lines += [f"  {BOLD}Contributing Factors:{RESET}"]
    for factor in assessment.contributing_factors:
        lines.append(f"    • {factor}")

    lines += ["", f"  {BOLD}Recommendations:{RESET}"]
    for rec in assessment.recommendations:
        lines.append(f"    → {rec}")

    lines += ["", f"{CYAN}{'='*58}{RESET}", ""]
    return "\n".join(lines)
