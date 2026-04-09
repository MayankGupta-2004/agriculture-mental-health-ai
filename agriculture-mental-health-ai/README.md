# 🌾 Agriculture Mental Health AI System

An AI-powered platform to assess **stress, anxiety, and depression risk in farmers** using NLP-based sentiment analysis, emotion detection, and a 3-tier risk classification engine. Supports **10+ regional Indian languages** including Hindi, Marathi, Punjabi, Tamil, Telugu, Bengali, Gujarati, Kannada, and Odia.

> Built to address the mental health crisis among Indian farmers — providing accessible, multilingual, early-intervention support for rural users with limited digital access.

---

## Features

| Module | Description |
|--------|-------------|
| **Language Detection** | Auto-detects 10 Indian languages via Unicode script analysis + romanised keyword matching |
| **Sentiment Analysis** | Agriculture-domain NLP lexicon (crop failure, debt, drought, seasonal stress) |
| **Emotion Detection** | Classifies 7 emotions: stressed, anxious, depressed, hopeful, angry, fearful, neutral |
| **3-Tier Risk Classifier** | LOW / MEDIUM / HIGH risk with composite scoring (sentiment + emotion + crisis keywords) |
| **Crisis Detection** | Hard-override to HIGH risk on suicidal/crisis keywords — triggers immediate helpline recommendations |
| **Personalised Recommendations** | Context-aware suggestions per risk level — from breathing exercises to crisis helplines |
| **REST API** | Flask API for integration with mobile apps, IVR systems, and chatbots |
| **Voice Ready** | Architecture supports voice input via speech-to-text transcript endpoint |

---

## Project Structure

```
agriculture-mental-health-ai/
│
├── main.py                        # Interactive CLI + demo runner
│
├── app/
│   ├── models.py                  # Data models: RiskAssessment, SentimentResult, etc.
│   └── analyzer.py                # Main pipeline: language → translate → sentiment → emotion → risk
│
├── nlp/
│   ├── language_processor.py      # Language detection + translation layer (10 languages)
│   ├── sentiment_analyzer.py      # Agriculture-domain sentiment analysis
│   └── emotion_detector.py        # Emotion classification (7 emotions)
│
├── models/
│   └── risk_classifier.py         # 3-tier risk engine + recommendations database
│
├── api/
│   ├── routes.py                  # Flask REST API (5 endpoints)
│   └── server.py                  # API server entry point
│
├── tests/
│   └── test_system.py             # 20+ pytest tests
│
└── requirements.txt
```

---

## Getting Started

### Prerequisites
- Python 3.8+
- No external dependencies required for core analysis (standard library only)
- Flask required only for API server

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/MayankGupta-2004/agriculture-mental-health-ai.git
cd agriculture-mental-health-ai

# 2. (Optional) Create virtual environment
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the Interactive CLI

```bash
# Interactive mode — type in any language
python main.py

# Demo mode — runs 7 built-in test cases
python main.py --demo
```

### Start the REST API

```bash
python api/server.py
# API running at http://localhost:5000
```

---

## Usage Examples

### Interactive CLI

```
╔══════════════════════════════════════════════════════╗
║    AGRICULTURE MENTAL HEALTH AI SYSTEM              ║
║    AI-Powered Farmer Stress & Anxiety Assessment    ║
╚══════════════════════════════════════════════════════╝

Enter your message (any language):
> My crops failed completely and I cannot repay my loan. I feel hopeless.

  Risk Level   : HIGH  (score: 0.84)
  Sentiment    : Negative (polarity: -0.76)
  Emotion      : Depressed
  Language     : English

  Contributing Factors:
    • Strongly negative sentiment (score: -0.76)
    • Primary emotion: Depressed (68%)
    • Depression indicators present (68%)

  Recommendations:
    → ⚠️  IMMEDIATE ACTION: Please call iCall now: 9152987821
    → ⚠️  Call Vandrevala Foundation 24/7 helpline: 1860-2662-345
    → Tell a trusted person how you feel RIGHT NOW.
```

### REST API

```bash
# Analyze text
curl -X POST http://localhost:5000/api/assess \
  -H "Content-Type: application/json" \
  -d '{"text": "bahut pareshan hoon, karj nahi chuka sakta"}'

# Response
{
  "status": "success",
  "data": {
    "risk_level": "medium",
    "risk_score": 0.52,
    "sentiment": { "polarity": -0.41, "label": "negative" },
    "emotion": { "primary_emotion": "stressed" },
    "language_info": { "detected_language": "hi", "language_name": "Hindi" },
    "recommendations": [ "Speak with a trusted family member today.", ... ]
  }
}

# Get crisis helplines
curl http://localhost:5000/api/helplines
```

---

## Risk Classification Logic

| Risk Level | Trigger Condition | Action |
|------------|------------------|--------|
| 🟢 **LOW** | Polarity > -0.2, no crisis signals | Wellness tips, KVK contact, breathing exercises |
| 🟡 **MEDIUM** | Polarity -0.2 to -0.65, anxiety/stress emotions | iCall helpline, PHC visit, financial schemes |
| 🔴 **HIGH** | Crisis keywords detected OR composite score ≥ 0.65 | Immediate crisis helplines, hospital direction |

**Crisis keyword detection** is a hard override — any suicidal/self-harm language immediately triggers HIGH regardless of other scores.

---

## Supported Languages

| Code | Language | Detection Method |
|------|----------|-----------------|
| `en` | English | Default + lexicon |
| `hi` | Hindi | Devanagari script + romanised keywords |
| `mr` | Marathi | Devanagari script + Marathi markers |
| `pa` | Punjabi | Gurmukhi script + romanised keywords |
| `ta` | Tamil | Tamil script (Unicode range) |
| `te` | Telugu | Telugu script (Unicode range) |
| `bn` | Bengali | Bengali script (Unicode range) |
| `gu` | Gujarati | Gujarati script (Unicode range) |
| `kn` | Kannada | Kannada script (Unicode range) |
| `or` | Odia | Odia script (Unicode range) |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Service health check |
| `GET` | `/api/languages` | List supported languages |
| `GET` | `/api/helplines` | Crisis helpline directory |
| `POST` | `/api/assess` | Analyze text input |
| `POST` | `/api/assess/voice` | Analyze voice transcript |

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Crisis Helplines Referenced

| Helpline | Number | Availability |
|----------|--------|-------------|
| iCall | 9152987821 | Mon–Sat 8am–10pm |
| Vandrevala Foundation | 1860-2662-345 | 24/7 |
| Kiran (NIMHANS) | 1800-599-0019 | 24/7 Toll-free |
| Kisan Call Centre | 1800-180-1551 | 24/7 Toll-free |

---

## Tech Stack

- **Language:** Python 3.8+
- **NLP:** Custom lexicon-based engine (agriculture-domain)
- **API:** Flask REST API
- **Architecture:** Modular pipeline (language → NLP → classification → recommendations)
- **Testing:** pytest
- **Production Upgrade Path:** Scikit-learn SVM / DistilBERT + Google Translate API + Whisper STT

---

## Author

**Mayank Gupta**
MCA Student @ Amity University, Noida | AI/ML Engineer | NLP Specialist

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/mayank-gupta-917768275)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/MayankGupta-2004)

---

## License

MIT License — see [LICENSE](LICENSE)
