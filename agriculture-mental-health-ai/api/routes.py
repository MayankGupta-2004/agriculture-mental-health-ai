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

    # ── Homepage ──────────────────────────────────────────────────────────────
    @app.route("/", methods=["GET"])
    def homepage():
        html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Agriculture Mental Health AI</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
           background: #0d1117; color: #e6edf3; min-height: 100vh; padding: 40px 20px; }
    .container { max-width: 760px; margin: 0 auto; }
    .badge { display: inline-block; background: #238636; color: #fff;
             padding: 4px 12px; border-radius: 20px; font-size: 13px; margin-bottom: 16px; }
    h1 { font-size: 28px; font-weight: 600; margin-bottom: 8px; color: #f0f6fc; }
    .sub { font-size: 15px; color: #8b949e; margin-bottom: 32px; line-height: 1.6; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 32px; }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; }
    .card h3 { font-size: 14px; color: #58a6ff; margin-bottom: 8px; font-weight: 500; }
    .card p { font-size: 13px; color: #8b949e; line-height: 1.6; }
    .endpoint-table { width: 100%; border-collapse: collapse; margin-bottom: 32px; }
    .endpoint-table th { text-align: left; padding: 10px 14px; font-size: 12px;
                         color: #8b949e; border-bottom: 1px solid #30363d; font-weight: 500; }
    .endpoint-table td { padding: 12px 14px; font-size: 13px; border-bottom: 1px solid #21262d; }
    .method { display: inline-block; padding: 2px 8px; border-radius: 4px;
              font-size: 11px; font-weight: 600; font-family: monospace; }
    .get  { background: #1f4e28; color: #56d364; }
    .post { background: #1c3a5e; color: #79c0ff; }
    .path { font-family: monospace; font-size: 13px; color: #f0f6fc; }
    .try-box { background: #161b22; border: 1px solid #30363d; border-radius: 8px;
               padding: 20px; margin-bottom: 24px; }
    .try-box h3 { font-size: 14px; color: #f0f6fc; margin-bottom: 12px; }
    textarea { width: 100%; background: #0d1117; border: 1px solid #30363d;
               border-radius: 6px; color: #e6edf3; padding: 10px 12px; font-size: 13px;
               font-family: monospace; resize: vertical; min-height: 80px; margin-bottom: 10px; }
    .btn { background: #238636; color: #fff; border: none; border-radius: 6px;
           padding: 8px 18px; font-size: 13px; cursor: pointer; }
    .btn:hover { background: #2ea043; }
    .result { background: #0d1117; border: 1px solid #30363d; border-radius: 6px;
              padding: 12px; font-family: monospace; font-size: 12px; color: #e6edf3;
              white-space: pre-wrap; min-height: 60px; margin-top: 12px;
              line-height: 1.6; display: none; }
    .risk-high   { color: #f85149; font-weight: 600; }
    .risk-medium { color: #d29922; font-weight: 600; }
    .risk-low    { color: #56d364; font-weight: 600; }
    .footer { font-size: 12px; color: #484f58; text-align: center; padding-top: 24px;
              border-top: 1px solid #21262d; }
    @media (max-width: 600px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
<div class="container">
  <div class="badge">&#x2713; Server Running</div>
  <h1>&#127807; Agriculture Mental Health AI</h1>
  <p class="sub">AI-powered farmer stress &amp; anxiety detection using NLP.<br>
  Supports 10 regional Indian languages including Hindi, Marathi, Punjabi, Tamil, Telugu.</p>

  <div class="grid">
    <div class="card">
      <h3>&#x1F9E0; NLP Pipeline</h3>
      <p>Language detection &rarr; Translation &rarr; Sentiment analysis &rarr; Emotion detection &rarr; Risk classification</p>
    </div>
    <div class="card">
      <h3>&#x26A0;&#xFE0F; 3-Tier Risk System</h3>
      <p>LOW (wellness tips) &rarr; MEDIUM (helpline guidance) &rarr; HIGH (immediate crisis intervention)</p>
    </div>
    <div class="card">
      <h3>&#x1F30D; 10 Languages</h3>
      <p>English, Hindi, Marathi, Punjabi, Tamil, Telugu, Bengali, Gujarati, Kannada, Odia</p>
    </div>
    <div class="card">
      <h3>&#x1F4DE; Crisis Helplines</h3>
      <p>iCall: 9152987821 &bull; Vandrevala: 1860-2662-345 &bull; Kiran: 1800-599-0019</p>
    </div>
  </div>

  <h2 style="font-size:16px;font-weight:500;margin-bottom:12px;color:#f0f6fc">API Endpoints</h2>
  <table class="endpoint-table">
    <tr><th>Method</th><th>Endpoint</th><th>Description</th></tr>
    <tr><td><span class="method get">GET</span></td><td><span class="path">/api/health</span></td><td style="color:#8b949e">Service health check</td></tr>
    <tr><td><span class="method get">GET</span></td><td><span class="path">/api/languages</span></td><td style="color:#8b949e">Supported languages</td></tr>
    <tr><td><span class="method get">GET</span></td><td><span class="path">/api/helplines</span></td><td style="color:#8b949e">Crisis helpline directory</td></tr>
    <tr><td><span class="method post">POST</span></td><td><span class="path">/api/assess</span></td><td style="color:#8b949e">Analyze text &rarr; risk assessment</td></tr>
    <tr><td><span class="method post">POST</span></td><td><span class="path">/api/assess/voice</span></td><td style="color:#8b949e">Analyze voice transcript</td></tr>
  </table>

  <div class="try-box">
    <h3>&#x1F9EA; Try it live — type anything below</h3>
    <textarea id="inp" placeholder="Type a message in any language...
Examples:
  English: My crops failed and I cannot repay my loan
  Hindi:   bahut pareshan hoon, karj nahi chuka sakta
  Marathi: माझी शेती पूर्णपणे नष्ट झाली"></textarea>
    <button class="btn" onclick="assess()">Analyze &#x2192;</button>
    <pre class="result" id="res"></pre>
  </div>

  <div class="footer">
    Built by Mayank Gupta &bull; MCA @ Amity University &bull;
    <a href="https://github.com/MayankGupta-2004" style="color:#58a6ff">GitHub</a>
  </div>
</div>
<script>
async function assess() {
  const text = document.getElementById('inp').value.trim();
  if (!text) return;
  const res = document.getElementById('res');
  res.style.display = 'block';
  res.textContent = 'Analyzing...';
  try {
    const r = await fetch('/api/assess', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text})
    });
    const data = await r.json();
    if (data.status === 'success') {
      const d = data.data;
      const rl = d.risk_level.toUpperCase();
      const cls = d.risk_level === 'high' ? 'risk-high' : d.risk_level === 'medium' ? 'risk-medium' : 'risk-low';
      res.innerHTML =
        '<span class="' + cls + '">RISK: ' + rl + '</span>  (score: ' + d.risk_score + ')\\n' +
        'Sentiment : ' + d.sentiment.label + ' (polarity: ' + d.sentiment.polarity + ')\\n' +
        'Emotion   : ' + d.emotion.primary_emotion + '\\n' +
        'Language  : ' + d.language_info.language_name + '\\n\\n' +
        (d.crisis_keywords_found.length ? '⚠ CRISIS KEYWORDS: ' + d.crisis_keywords_found.join(', ') + '\\n\\n' : '') +
        'Recommendations:\\n' + d.recommendations.slice(0,3).map(r => '  → ' + r).join('\\n');
    } else {
      res.textContent = 'Error: ' + data.message;
    }
  } catch(e) {
    res.textContent = 'Error: ' + e.message;
  }
}
document.getElementById('inp').addEventListener('keydown', e => {
  if (e.ctrlKey && e.key === 'Enter') assess();
});
</script>
</body>
</html>"""
        from flask import make_response
        return make_response(html, 200)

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
