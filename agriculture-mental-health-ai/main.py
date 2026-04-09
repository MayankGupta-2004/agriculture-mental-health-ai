"""
main.py — Interactive CLI demo for the Agriculture Mental Health AI System

Usage:
    python main.py              # Interactive mode
    python main.py --demo       # Run built-in demo cases
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(__file__))

from app.analyzer import analyze_text, format_assessment_report
from app.models import InputMode


RESET = "\033[0m"
BOLD  = "\033[1m"
CYAN  = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"


DEMO_CASES = [
    {
        "label": "English — HIGH risk (crisis language)",
        "text": "I have lost everything. My crops failed, I can't repay my loan, and I want to die.",
    },
    {
        "label": "English — MEDIUM risk (financial + emotional stress)",
        "text": "I am very worried about my debt. The moneylender is threatening us. I can't sleep and feel hopeless about next season.",
    },
    {
        "label": "English — LOW risk (mild concern)",
        "text": "The monsoon was delayed this year. I'm a bit stressed about the irrigation schedule but I think we'll manage with the support scheme.",
    },
    {
        "label": "Hindi (Transliterated) — stress indicators",
        "text": "Bahut pareshan hoon. Fasal barbad ho gayi, karj nahi chuka sakta. Bahut ro raha hoon raat ko.",
    },
    {
        "label": "Marathi (Unicode script)",
        "text": "माझी शेती पूर्णपणे नष्ट झाली. कर्ज खूप आहे आणि मला काही सुचत नाही.",
    },
    {
        "label": "Punjabi (Transliterated) — distress",
        "text": "Bahut dukh hai. Fasal kharab ho gayi, karz chad gaya, parivar nu khaana dena mushkil ho gaya.",
    },
    {
        "label": "English — HOPEFUL (positive signal)",
        "text": "The government announced a loan waiver and the new season looks promising. I feel hopeful and ready to start again.",
    },
]


def run_demo():
    print(f"\n{BOLD}{CYAN}  Agriculture Mental Health AI — Demo Mode{RESET}")
    print(f"{CYAN}  {'='*56}{RESET}\n")
    for i, case in enumerate(DEMO_CASES, 1):
        print(f"{BOLD}  Case {i}: {case['label']}{RESET}")
        print(f"  Input: \"{case['text'][:80]}{'...' if len(case['text']) > 80 else ''}\"")
        assessment = analyze_text(case["text"])
        print(format_assessment_report(assessment))


def run_interactive():
    print(f"\n{BOLD}{CYAN}  ╔══════════════════════════════════════════════════════╗{RESET}")
    print(f"{BOLD}{CYAN}  ║    AGRICULTURE MENTAL HEALTH AI SYSTEM              ║{RESET}")
    print(f"{BOLD}{CYAN}  ║    AI-Powered Farmer Stress & Anxiety Assessment    ║{RESET}")
    print(f"{BOLD}{CYAN}  ╚══════════════════════════════════════════════════════╝{RESET}")
    print(f"\n  {YELLOW}Supported languages: English, Hindi, Marathi, Punjabi,")
    print(f"  Tamil, Telugu, Bengali, Gujarati, Kannada, Odia{RESET}")
    print(f"\n  Type 'demo' to run sample cases | 'quit' to exit\n")

    while True:
        try:
            print(f"{BOLD}  Enter your message (any language):{RESET}")
            text = input("  > ").strip()

            if not text:
                continue
            if text.lower() in ("quit", "exit", "q"):
                print(f"\n{GREEN}  Thank you. If you need help, please call iCall: 9152987821{RESET}\n")
                break
            if text.lower() == "demo":
                run_demo()
                continue

            print(f"\n{CYAN}  Analyzing...{RESET}")
            assessment = analyze_text(text)
            print(format_assessment_report(assessment))

        except KeyboardInterrupt:
            print(f"\n{GREEN}  Goodbye. Helpline: 9152987821 (iCall){RESET}\n")
            break
        except Exception as e:
            print(f"\n  Error: {e}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agriculture Mental Health AI System")
    parser.add_argument("--demo", action="store_true", help="Run built-in demo cases")
    args = parser.parse_args()

    if args.demo:
        run_demo()
    else:
        run_interactive()
