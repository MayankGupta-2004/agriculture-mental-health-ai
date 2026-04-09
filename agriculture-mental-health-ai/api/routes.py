"""
api/routes.py — REST API for the Agriculture Mental Health AI System

Endpoints:
  POST /api/assess          — Analyze text input
  POST /api/assess/voice    — Analyze transcribed voice input
  GET  /api/health          — Health check
  GET  /api/languages       — Supported languages list
  GET  /api/helplines        — Crisis helpline directory

Run with:
  python api/server.py
  # or
  flask --app api/server run --port 5000
"""

import json
from datetime import datetime
from functools import wraps
from http import HTTPStatus

try:
    from flask import Flask, request, jsonify, Blueprint
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False

from app.analyzer import analyze_text, format_assessment_report
from app.models import InputMode
from nlp.language_processor import SUPPORTED_LANGUAGES


# ─── Helpline Directory ───────────────────────────────────────────────────────

HELPLINES = [
    {"name": "iCall",               "number": "9152987821",    "available": "Mon–Sat 8am–10pm", "languages": ["English", "Hindi"]},
    {"name": "Vandrevala Foundation","number": "1860-2662-345","available": "24/7",              "languages": ["English", "Hindi", "Marathi"]},
    {"name": "NIMHANS",             "number": "080-46110007",  "available": "24/7",              "languages": ["English", "Kannada", "Hindi"]},
    {"name": "Kiran (NIMHANS)",     "number": "1800-599-0019", "available": "24/7 (Toll-free)", "languages": ["13 languages"]},
    {"name": "Kisan Call Centre",   "number": "1800-180-1551", "available": "24/7 (Toll-free)", "languages": ["22 regional languages"]},
    {"name": "PM-KISAN Helpline",   "number": "155261",        "available": "Business hours",   "languages": ["Hindi", "English"]},
]


def _success(data: dict, status: int = 200):
    return jsonify({"status": "success", "data": data, "timestamp": datetime.now().isoformat()}), status


def _error(message: str, status: int = 400):
    return jsonify({"status": "error", "message": message, "timestamp": datetime.now().isoformat()}), status


def create_app() -> "Flask":
    if not FLASK_AVAILABLE:
        raise RuntimeError("Flask is not installed. Run: pip install flask")

    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    # ── Health ────────────────────────────────────────────────────────────────
    @app.route("/api/health", methods=["GET"])
    def health():
        return _success({"service": "Agriculture Mental Health AI", "status": "running"})

    # ── Supported languages ───────────────────────────────────────────────────
    @app.route("/api/languages", methods=["GET"])
    def languages():
        return _success({
            "supported_languages": [
                {"code": code, "name": name}
                for code, name in SUPPORTED_LANGUAGES.items()
            ]
        })

    # ── Helplines ─────────────────────────────────────────────────────────────
    @app.route("/api/helplines", methods=["GET"])
    def helplines():
        return _success({"helplines": HELPLINES})

    # ── Text assessment ───────────────────────────────────────────────────────
    @app.route("/api/assess", methods=["POST"])
    def assess_text():
        body = request.get_json(silent=True)
        if not body:
            return _error("Request body must be JSON.")
        text = body.get("text", "").strip()
        if not text:
            return _error("Field 'text' is required and cannot be empty.")
        if len(text) > 5000:
            return _error("Text too long. Maximum 5000 characters.")
        try:
            assessment = analyze_text(text, InputMode.TEXT)
            return _success(assessment.to_dict())
        except Exception as exc:
            return _error(f"Analysis failed: {str(exc)}", 500)

    # ── Voice assessment ──────────────────────────────────────────────────────
    @app.route("/api/assess/voice", methods=["POST"])
    def assess_voice():
        """
        Accepts transcribed voice text (from speech-to-text pipeline).
        In production: integrates with Google Speech-to-Text or Whisper.
        """
        body = request.get_json(silent=True)
        if not body:
            return _error("Request body must be JSON.")
        text = body.get("transcript", "").strip()
        if not text:
            return _error("Field 'transcript' is required.")
        try:
            assessment = analyze_text(text, InputMode.VOICE)
            return _success(assessment.to_dict())
        except Exception as exc:
            return _error(f"Analysis failed: {str(exc)}", 500)

    return app
